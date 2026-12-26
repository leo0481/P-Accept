"""Testable Antigravity workflow orchestration engine for `p-accept autopipeline` exit-3 waves."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .p_accept_loop import parse_p_accept_report
from .schemas import SchemaValidationError, validate_json_file
from .state import load_state


DISK_ACK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string"},
        "output_path": {"type": "string"},
    },
    "required": ["status", "output_path"],
}


@dataclass(frozen=True)
class WorkflowCallbacks:
    """Host-injected primitives keeping agy_driver.py stdlib-only and unit-testable."""

    agent_fn: Callable[..., Any]
    phase_fn: Callable[[str], Any]
    log_fn: Callable[[str], Any]
    cli_runner: Callable[[list[str], Path], Any] | None = None
    p_accept_delegate: Callable[[dict[str, Any]], Any] | None = None


@dataclass(frozen=True)
class WaveRuntime:
    """Shared concurrency, cancellation, and retry settings for one wave."""

    sem: asyncio.Semaphore
    stop_state: dict[str, Any]
    callbacks: WorkflowCallbacks
    cfg: dict[str, Any]


@dataclass(frozen=True)
class WorkflowContext:
    """Typed context shared across sequential wave iterations."""

    run_dir: Path
    cli_cmd: tuple[str, ...]
    callbacks: WorkflowCallbacks
    raw_args: dict[str, Any]


def _is_quota_error(exc: BaseException | str) -> bool:
    msg = str(exc)
    low = msg.lower()
    return "429" in msg or "resource_exhausted" in low or "rate limit" in low or "quota" in low


def _clamp_concurrency(raw: Any) -> int:
    try:
        val = int(raw) if raw is not None else 3
    except (TypeError, ValueError):
        val = 3
    return max(1, min(4, val))


async def _default_cli_runner(cmd: list[str], cwd: Path) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out_b, err_b = await proc.communicate()
    return (
        int(proc.returncode or 0),
        out_b.decode("utf-8", errors="replace"),
        err_b.decode("utf-8", errors="replace"),
    )


def _discover_p_accept_workflow(cfg: dict[str, Any]) -> Path:
    candidates: list[Path] = []
    if cfg.get("p_accept_workflow_path"):
        candidates.append(Path(str(cfg["p_accept_workflow_path"])))
    if os.environ.get("P_ACCEPT_WORKFLOW"):
        candidates.append(Path(os.environ["P_ACCEPT_WORKFLOW"]))
    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / ".agents" / "skills" / "p-accept" / "scripts" / "host_subagent_workflow.py")
    candidates.append(Path.home() / ".agents" / "skills" / "p-accept" / "scripts" / "host_subagent_workflow.py")
    for cand in candidates:
        if cand.is_file():
            return cand
    raise RuntimeError(f"p-accept host_subagent_workflow.py not found in {[str(c) for c in candidates]}")


def _infer_p_accept_repo_root(wf_path: Path, cfg: dict[str, Any]) -> Path:
    if cfg.get("p_accept_repo_root"):
        return Path(str(cfg["p_accept_repo_root"])).resolve()
    resolved = wf_path.resolve()
    for parent in resolved.parents:
        if (parent / "src" / "p_accept").is_dir():
            return parent
    return resolved.parents[1]


def _load_p_accept_pipeline_fn(workflow_path: Path) -> Callable[..., Any]:
    """Load run_host_subagent_pipeline without executing host_subagent_workflow's top-level await."""
    source = workflow_path.read_text(encoding="utf-8")
    cleaned = "\n".join(
        line for line in source.splitlines() if not line.strip().startswith("await _agi_workflow_main()")
    )
    spec = importlib.util.spec_from_loader("p_accept_host_wf", loader=None)
    if spec is None:
        raise RuntimeError(f"Could not create module spec for {workflow_path}")
    module = importlib.util.module_from_spec(spec)
    exec(compile(cleaned, str(workflow_path), "exec"), module.__dict__)
    return module.run_host_subagent_pipeline


def _resolve_p_accept_eval_config(run_dir: Path, wf_path: Path, cfg: dict[str, Any]) -> tuple[list[str], Path, int]:
    if cfg.get("p_accept_round") is not None:
        round_num = int(cfg["p_accept_round"])
    else:
        history = load_state(run_dir).get("p_accept_history") or []
        round_num = len(history) + 1
    report_path = run_dir / f"p_accept_report_r{round_num}.json"
    if cfg.get("p_accept_evaluate_args"):
        eval_args = [str(a) for a in cfg["p_accept_evaluate_args"]]
    else:
        venue = str(cfg.get("venue") or "").strip() or str(load_state(run_dir).get("venue") or "").strip()
        if not venue:
            raise RuntimeError("Stage 6 p-accept evaluation requires `venue` in Args or state.json.")
        eval_args = [
            "evaluate",
            "--candidate",
            str(run_dir / "paper" / "main.pdf"),
            "--venue",
            venue,
            "--model",
            "host-subagent",
            "--out",
            str(report_path),
        ]
    return eval_args, _infer_p_accept_repo_root(wf_path, cfg), round_num


async def build_p_accept_stage_delegate(
    packet: dict[str, Any],
    callbacks: WorkflowCallbacks,
    cfg: dict[str, Any],
) -> dict[str, str]:
    """Delegate S6_P_ACCEPT_EVAL to p-accept's host_subagent_workflow.py and emit blind defects."""
    wf_path = _discover_p_accept_workflow(cfg)
    run_dir = Path(str(cfg.get("run_dir") or ".")).resolve()
    eval_args, repo_root, round_num = _resolve_p_accept_eval_config(run_dir, wf_path, cfg)
    pipeline_fn = _load_p_accept_pipeline_fn(wf_path)
    await pipeline_fn(
        {"evaluate_args": eval_args, "repo_root": str(repo_root), "concurrency": _clamp_concurrency(cfg.get("concurrency", 3))},
        agent_fn=callbacks.agent_fn,
        phase_fn=callbacks.phase_fn,
        log_fn=callbacks.log_fn,
        workspaces=(str(repo_root),),
    )
    task = packet["tasks"][0]
    out_path = Path(str(task["output_path"]))
    report_path = (
        Path(eval_args[eval_args.index("--out") + 1])
        if "--out" in eval_args
        else (run_dir / f"p_accept_report_r{round_num}.json")
    )
    parse_p_accept_report(report_path, round_num=round_num, output_path=out_path)
    return {str(task["task_id"]): str(out_path)}


def _build_worker_prompt(task: dict[str, Any], retry_error: str | None) -> str:
    allow = ", ".join(task.get("input_allowlist") or [])
    retry_note = (
        f"\nRETRY REPAIR NOTICE: Previous attempt failed ({retry_error}). "
        f"Write valid JSON cleanly to `{task['output_path']}`."
        if retry_error
        else ""
    )
    return (
        f"Execute ONE isolated research-pipeline task ({task['task_id']}, role={task['role']}).\n"
        f"1. Read `{task['prompt_path']}` and ONLY allowlisted paths: {allow}.\n"
        f"2. Write strictly valid JSON directly to `{task['output_path']}`.\n"
        f"3. Call `finish` with `{{\"status\": \"ok\", \"output_path\": \"{task['output_path']}\"}}`."
        f"{retry_note}"
    )


async def _attempt_task_once(task: dict[str, Any], runtime: WaveRuntime, retry_error: str | None) -> str:
    tid = str(task["task_id"])
    output_path = Path(str(task["output_path"]))
    timeout_s = max(1, int(runtime.cfg.get("timeout_s", 480)))
    prompt = _build_worker_prompt(task, retry_error=retry_error)
    await asyncio.wait_for(
        runtime.callbacks.agent_fn(
            prompt,
            schema=DISK_ACK_SCHEMA,
            role=f"{task['role']} {tid}",
            type_name=str(runtime.cfg.get("agent_type", "self")),
            model=str(runtime.cfg.get("model", "inherit")),
        ),
        timeout=timeout_s,
    )
    if not output_path.is_file():
        raise ValueError(f"missing disk output at {output_path}")
    if task.get("schema"):
        validate_json_file(output_path, str(task["schema"]))
    else:
        json.loads(output_path.read_text(encoding="utf-8"))
    return str(output_path)


async def _run_single_task(task: dict[str, Any], runtime: WaveRuntime) -> tuple[str, str]:
    tid = str(task["task_id"])
    output_path = Path(str(task["output_path"]))
    max_retries = max(0, int(runtime.cfg.get("max_retries", 1)))
    last_err: str | None = None
    async with runtime.sem:
        for attempt in range(1, max_retries + 2):
            if runtime.stop_state["halted"]:
                raise RuntimeError(f"Aborted due to quota/rate limit: {runtime.stop_state['reason']}")
            try:
                return tid, await _attempt_task_once(task, runtime, last_err)
            except (OSError, ValueError, RuntimeError, SchemaValidationError, asyncio.TimeoutError) as exc:
                output_path.unlink(missing_ok=True)
                if _is_quota_error(exc):
                    runtime.stop_state["halted"] = True
                    runtime.stop_state["reason"] = str(exc)[:240]
                    raise RuntimeError(f"Quota/rate limit hit on {tid}: {runtime.stop_state['reason']}") from exc
                last_err = str(exc)[:240]
                if attempt > max_retries:
                    raise RuntimeError(f"Task {tid} failed after {attempt} attempt(s): {last_err}") from exc
                runtime.callbacks.log_fn(f"Retry {attempt}/{max_retries} for {tid}: {last_err}")
    raise RuntimeError(f"Unreachable retry loop exit for {tid}")


async def _execute_wave(
    packet: dict[str, Any],
    callbacks: WorkflowCallbacks,
    cfg: dict[str, Any],
) -> dict[str, str]:
    if packet.get("stage") == "S6_P_ACCEPT_EVAL":
        if callbacks.p_accept_delegate is not None:
            return dict(await callbacks.p_accept_delegate(packet))
        return await build_p_accept_stage_delegate(packet, callbacks, cfg)
    runtime = WaveRuntime(
        sem=asyncio.Semaphore(_clamp_concurrency(cfg.get("concurrency", 3))),
        stop_state={"halted": False, "reason": ""},
        callbacks=callbacks,
        cfg=cfg,
    )
    results = await asyncio.gather(*[_run_single_task(task, runtime) for task in (packet.get("tasks") or [])])
    return {tid: path for tid, path in results}


async def _run_wave_iteration(wave_idx: int, tasks_path: Path, ctx: WorkflowContext) -> dict[str, Any]:
    packet = json.loads(tasks_path.read_text(encoding="utf-8"))
    stage = str(packet["stage"])
    ctx.callbacks.phase_fn(f"Wave {wave_idx}: {stage} ({len(packet['tasks'])} tasks)")
    resp_map = await _execute_wave(packet, ctx.callbacks, ctx.raw_args)
    resp_path = tasks_path.parent / f"responses_{stage}_w{wave_idx}.json"
    resp_path.write_text(json.dumps(resp_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    exec_cli = ctx.callbacks.cli_runner or _default_cli_runner
    sub_rc, sub_out, sub_err = await exec_cli(
        [
            *ctx.cli_cmd,
            "submit-subagent-results",
            "--run-dir",
            str(ctx.run_dir),
            "--tasks",
            str(tasks_path),
            "--responses",
            str(resp_path),
        ],
        ctx.run_dir,
    )
    if sub_rc != 0:
        raise RuntimeError(f"submit-subagent-results failed for {stage}: {sub_err or sub_out}")
    return {"wave": wave_idx, "stage": stage, "tasks": len(resp_map), "responses_path": str(resp_path)}


def _build_cli_cmd(raw_args: dict[str, Any]) -> tuple[str, ...]:
    py_exe = str(raw_args.get("python_bin") or sys.executable)
    if raw_args.get("cli_path"):
        return (py_exe, str(raw_args["cli_path"]))
    return (py_exe, "-m", "p_accept.autopipeline.cli")


async def run_research_pipeline_workflow(raw_args: dict[str, Any], callbacks: WorkflowCallbacks) -> dict[str, Any]:
    """Drive autopipeline advance -> isolated exit-3 waves -> submit until exit 0."""
    run_dir = Path(str(raw_args.get("run_dir") or ".")).resolve()
    max_waves = max(1, int(raw_args.get("max_waves", 30)))
    exec_cli = callbacks.cli_runner or _default_cli_runner
    ctx = WorkflowContext(run_dir, _build_cli_cmd(raw_args), callbacks, raw_args)

    waves_done: list[dict[str, Any]] = []
    for wave_idx in range(1, max_waves + 1):
        rc, out_txt, err_txt = await exec_cli([*ctx.cli_cmd, "advance", "--run-dir", str(run_dir)], run_dir)
        if rc == 0:
            callbacks.phase_fn("Completed")
            return {"status": "completed", "waves": waves_done, "stdout": out_txt}
        if rc == 2:
            raise RuntimeError(f"Pipeline gate halted (exit 2): {err_txt or out_txt}")
        if rc != 3:
            raise RuntimeError(f"autopipeline CLI failed (exit {rc}): {err_txt or out_txt}")
        tasks_path = Path(str(json.loads(out_txt)["tasks_path"]))
        waves_done.append(await _run_wave_iteration(wave_idx, tasks_path, ctx))
    raise RuntimeError(f"Exceeded max_waves={max_waves} without completion.")
