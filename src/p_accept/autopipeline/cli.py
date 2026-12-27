"""Unified cross-host CLI control plane for `p-accept autopipeline`."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .codex_chunker import (
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_S,
    CodexChunkConfig,
    CrossFamilyReviewError,
    CrossFamilyWaveContext,
    codex_available,
    execute_cross_family_wave_task,
    review_chunks,
)
from .gates import GateResult, run_gate, run_measured_figure_audit
from .p_accept_loop import parse_p_accept_report
from .schemas import SchemaValidationError, validate_json_file
from .state import (
    CODE_SUFFIXES,
    EXIT_BLOCKED,
    EXIT_INFRA,
    EXIT_OK,
    EXIT_WAVE,
    UNKNOWN_HOST_FAMILY,
    StateError,
    WaveSignature,
    append_ledger,
    atomic_write_json,
    clear_error_strikes,
    enable_provisional_same_family,
    init_state,
    invalidate_downstream_receipts,
    load_state,
    pipeline_dir,
    record_error_strike,
    render_cache_dir,
    render_manifest_path,
    restore_paper_snapshot,
    save_paper_snapshot,
    save_state,
    sha256_directory,
    sha256_file,
    verify_wave_signature,
    wave_task_binding,
)
from .wave_builder import STAGE_SPECS, build_wave_packet


_TRACKED_DIRS: tuple[tuple[str, str, tuple[str, ...] | None], ...] = (
    ("code_bundle", "src", CODE_SUFFIXES),
    ("results", "results", (".json", ".jsonl", ".csv", ".tsv")),
    ("figures", "paper/figures", (".pdf", ".png", ".svg")),
    ("paper", "paper", (".tex", ".bib", ".pdf")),
)
_REPAIRABLE_CODES = frozenset({
    "G1_BLOCKED",
    "G2A_BLOCKED",
    "G2B_BLOCKED",
    "G3_BLOCKED",
    "VETO_NEGATIVE_ABLATION",
    "G4A_BLOCKED",
    "G4B_BLOCKED",
    "G4C_BLOCKED",
    "G5_BLOCKED",
    "G6_REVISE_TEXT",
    "G6_REVISE_EXPERIMENT",
})


def _emit(payload: dict[str, Any], exit_code: int) -> int:
    print(json.dumps(payload, ensure_ascii=False))
    return exit_code


def _refresh_upstream_digests(root: Path, state: dict[str, Any]) -> list[str]:
    removed: list[str] = []
    for key, rel_dir, suffixes in _TRACKED_DIRS:
        target = root / rel_dir
        if target.is_dir():
            removed.extend(invalidate_downstream_receipts(root, state, key, sha256_directory(target, suffixes=suffixes)))
    return removed


def _handle_p_accept_snapshot(root: Path, state: dict[str, Any], entry: dict[str, Any]) -> None:
    best = state.get("best_p_accept_snapshot")
    curr_p = float(entry["p_accept"])
    if best is None or curr_p >= float(best["p_accept"]):
        if (root / "paper" / "main.pdf").is_file():
            snap_dir = save_paper_snapshot(root, int(entry["round"]))
            state["best_p_accept_snapshot"] = {"round": int(entry["round"]), "p_accept": curr_p, "path": str(snap_dir)}
        return
    if int(entry["round"]) > 1 and restore_paper_snapshot(root, Path(str(best["path"]))):
        append_ledger(root, "snapshot_restored", {"reason": "p_accept_regression", "restored_round": best["round"]})


def _apply_gate_updates(root: Path, state: dict[str, Any], gate_res: GateResult) -> None:
    updates = gate_res.state_updates
    if "locks" in updates:
        state.setdefault("locks", {}).update(updates["locks"])
    if "pruned_components" in updates:
        existing = list(state.get("pruned_components") or [])
        state["pruned_components"] = sorted(set(existing) | {str(c) for c in updates["pruned_components"]})
    if "g5_baseline" in updates:
        state["g5_baseline"] = updates["g5_baseline"]
    if "p_accept_entry" in updates:
        entry = updates["p_accept_entry"]
        history = state.setdefault("p_accept_history", [])
        if not history or history[-1].get("round") != entry.get("round"):
            history.append(entry)
        _handle_p_accept_snapshot(root, state, entry)
    if gate_res.code == "SOUNDNESS_REGRESSION" and state.get("best_p_accept_snapshot"):
        best = state["best_p_accept_snapshot"]
        if restore_paper_snapshot(root, Path(str(best["path"]))):
            append_ledger(root, "snapshot_restored", {"reason": "SOUNDNESS_REGRESSION", "restored_round": best["round"]})


def _clear_stage_artifacts(state: dict[str, Any], stage_ids: tuple[str, ...]) -> None:
    artifacts = state.setdefault("stage_artifacts", {})
    for sid in stage_ids:
        artifacts.pop(sid, None)
        if sid == "S5_PARALLEL_AUDITS":
            artifacts.pop("S5_PARALLEL_AUDITS_MAP", None)


def _write_repair_ticket(
    root: Path,
    state: dict[str, Any],
    from_stage: str,
    defect_info: tuple[GateResult, str],
) -> Path:
    gate_res, defect_path = defect_info
    ticket_path = pipeline_dir(root) / "repair_ticket.json"
    ticket = {
        "from_stage": from_stage,
        "target_stage": state["current_stage"],
        "gate_code": gate_res.code,
        "reasons": list(gate_res.reasons),
        "next_action": gate_res.next_action,
        "defect_artifact_path": defect_path,
        "round": int((state.get("loop_counts") or {}).get("p_accept_round", 0)),
    }
    atomic_write_json(ticket_path, ticket)
    return ticket_path


def _clear_matching_repair_ticket(root: Path, completed_stage: str) -> None:
    ticket_path = pipeline_dir(root) / "repair_ticket.json"
    if not ticket_path.is_file():
        return
    try:
        ticket = json.loads(ticket_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if str(ticket.get("target_stage") or "") == completed_stage:
        ticket_path.unlink(missing_ok=True)


def _upstream_digest_signature(state: dict[str, Any]) -> str:
    digests = state.get("artifact_digests") or {}
    canonical = json.dumps(digests, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:12]


def _is_g2b_code_reroute(gate_res: GateResult) -> bool:
    return gate_res.next_action == "fix_S2_CODE_PREP"


def _apply_reroute_target(root: Path, state: dict[str, Any], gate_res: GateResult, stage_id: str) -> bool:
    """Apply stage rewind, loop counter cap, and artifact clearing. Return True if halted."""
    loops = state.setdefault("loop_counts", {"ablation_rerun": 0, "audit_fix": 0, "p_accept_round": 0})
    code = gate_res.code
    if code == "G2A_BLOCKED":
        _clear_stage_artifacts(state, ("S2_CODE_PREP", "S2_PRE_GPU_AUDIT"))
        state.setdefault("locks", {})["pending_pre_audit_src_sha"] = ""
        state["current_stage"] = "S2_CODE_PREP"
        return False
    if code == "G2B_BLOCKED" and _is_g2b_code_reroute(gate_res):
        _clear_stage_artifacts(state, ("S2_CODE_PREP", "S2_PRE_GPU_AUDIT", "S2_GPU_EXEC"))
        state.setdefault("locks", {})["pending_pre_audit_src_sha"] = ""
        state["current_stage"] = "S2_CODE_PREP"
        return False
    if code == "G5_BLOCKED":
        loops["audit_fix"] = int(loops.get("audit_fix", 0)) + 1
        _clear_stage_artifacts(state, ("S4_COHESION_COMPILE", "S5_PARALLEL_AUDITS"))
        state["current_stage"] = "S4_COHESION_COMPILE"
        return loops["audit_fix"] > 2
    if code == "VETO_NEGATIVE_ABLATION":
        loops["ablation_rerun"] = int(loops.get("ablation_rerun", 0)) + 1
        _clear_stage_artifacts(state, ("S2_CODE_PREP", "S2_PRE_GPU_AUDIT", "S2_GPU_EXEC", "S3_AUTO_REVIEW"))
        state["current_stage"] = "S2_CODE_PREP"
        return loops["ablation_rerun"] > 2
    if code == "G6_REVISE_EXPERIMENT":
        loops["p_accept_round"] = int(loops.get("p_accept_round", 0)) + 1
        _clear_stage_artifacts(
            state,
            ("S2_CODE_PREP", "S2_PRE_GPU_AUDIT", "S2_GPU_EXEC", "S3_AUTO_REVIEW", "S4_COHESION_COMPILE", "S5_PARALLEL_AUDITS", "S6_P_ACCEPT_EVAL"),
        )
        state["current_stage"] = "S2_CODE_PREP"
        return False
    if code == "G6_REVISE_TEXT":
        loops["p_accept_round"] = int(loops.get("p_accept_round", 0)) + 1
        _clear_stage_artifacts(state, ("S4_COHESION_COMPILE", "S5_PARALLEL_AUDITS", "S6_P_ACCEPT_EVAL"))
        state["current_stage"] = "S4_COHESION_COMPILE"
        return False
    _clear_stage_artifacts(state, (stage_id,))
    return False


def _reroute_on_failed_gate(root: Path, state: dict[str, Any], stage_id: str, gate_res: GateResult) -> tuple[bool, bool]:
    """Return (halted_for_human, repairable_export_now)."""
    defect_paths = list((state.get("stage_artifacts") or {}).get(stage_id) or [])
    defect_path = defect_paths[-1] if defect_paths else ""
    code = gate_res.code
    if code not in _REPAIRABLE_CODES:
        return record_error_strike(root, state, f"{stage_id}:{code}"), False
    loop_capped = _apply_reroute_target(root, state, gate_res, stage_id)
    if loop_capped:
        state["status"] = "HALT_FOR_HUMAN"
        _write_repair_ticket(root, state, stage_id, (gate_res, defect_path))
        save_state(root, state)
        append_ledger(root, "halt_for_human", {"gate_code": code, "reason": "loop_cap_exceeded"})
        return True, False
    _write_repair_ticket(root, state, stage_id, (gate_res, defect_path))
    if code in ("G6_REVISE_EXPERIMENT", "G6_REVISE_TEXT"):
        save_state(root, state)
        return False, True
    halted = record_error_strike(root, state, f"{stage_id}:{code}:{_upstream_digest_signature(state)}")
    return halted, (not halted)


def _ensure_s5_rendered_pages(root: Path) -> None:
    pdf_path = root / "paper" / "main.pdf"
    if not pdf_path.is_file():
        return
    out_dir = render_cache_dir(root)
    manifest_path = render_manifest_path(root)
    pdf_sha = sha256_file(pdf_path)
    if manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("pdf_sha256") == pdf_sha and existing.get("rendered_pages"):
                return
        except (OSError, json.JSONDecodeError):
            pass
    pages = _render_pdf_pages_any(pdf_path, out_dir, 300)
    if pages is None:
        return
    measured = run_measured_figure_audit(pdf_path)
    atomic_write_json(
        manifest_path,
        {"pdf": str(pdf_path), "pdf_sha256": pdf_sha, "dpi": 300, "rendered_pages": pages, "figure_audit": measured},
    )


def _render_pdf_pages_any(pdf_path: Path, out_dir: Path, dpi: int) -> list[dict[str, Any]] | None:
    # Stale pages from a longer previous PDF would otherwise leak into the manifest's coverage set.
    for stale_png in out_dir.glob("page-*.png") if out_dir.is_dir() else ():
        stale_png.unlink()
    if shutil.which("pdftoppm"):
        return _render_with_pdftoppm(pdf_path, out_dir, dpi)
    try:
        return _render_with_pymupdf(pdf_path, out_dir, dpi)
    except ImportError:
        return None


def _run_headless_task(cli_bin: str, task: dict[str, Any], root: Path, wave_ctx: CrossFamilyWaveContext) -> bool:
    """Run one task headlessly; cross-family tasks go straight to the signed Codex path."""
    if (task.get("capabilities") or {}).get("cross_family") is True:
        execute_cross_family_wave_task(root, task, wave_ctx)
        return True
    prompt = Path(str(task["prompt_path"])).read_text(encoding="utf-8")
    if cli_bin == "codex":
        cmd = [cli_bin, "exec", "--sandbox", "workspace-write", "--skip-git-repo-check", "--ephemeral", "-"]
        proc = subprocess.run(cmd, input=prompt, text=True, cwd=str(root), check=False)
    else:
        proc = subprocess.run([cli_bin, "-p", prompt], text=True, cwd=str(root), check=False)
    return proc.returncode == 0


def _run_headless_executor(executor: str, tasks_path: Path, root: Path) -> int:
    cli_bin = "codex" if executor == "codex-cli" else "claude"
    if not shutil.which(cli_bin):
        return _emit({"status": "error", "error": f"Executor CLI {cli_bin!r} not found on PATH."}, EXIT_INFRA)
    packet = json.loads(tasks_path.read_text(encoding="utf-8"))
    wave_ctx = CrossFamilyWaveContext(str(packet["stage"]), str(packet["wave_nonce"]), CodexChunkConfig(cwd=root))
    responses: dict[str, str] = {}
    for task in packet["tasks"]:
        if not _run_headless_task(cli_bin, task, root, wave_ctx):
            return _emit({"status": "error", "error": f"{cli_bin} failed on task {task['task_id']}"}, EXIT_INFRA)
        responses[str(task["task_id"])] = str(task["output_path"])
    resp_path = pipeline_dir(root) / f"responses_{packet['stage']}_headless.json"
    atomic_write_json(resp_path, responses)
    submit_args = argparse.Namespace(run_dir=str(root), tasks=str(tasks_path), responses=str(resp_path))
    return _cmd_submit(submit_args)


def _cmd_init(args: argparse.Namespace) -> int:
    root = Path(args.run_dir).resolve()
    state = init_state(root, topic=args.topic, venue=args.venue or "", run_id=args.run_id or "")
    host_family = str(args.host_family).strip().lower() or UNKNOWN_HOST_FAMILY
    allow_prov = bool(args.allow_provisional_same_family)
    state["host_family"] = host_family
    if allow_prov:
        enable_provisional_same_family(root, state, "enabled_at_init")
    else:
        save_state(root, state)
    return _emit(
        {
            "status": "initialized",
            "run_id": state["run_id"],
            "stage": state["current_stage"],
            "host_family": host_family,
            "allow_provisional_same_family": allow_prov,
            "codex_available": codex_available(),
        },
        EXIT_OK,
    )


def _cmd_allow_provisional(args: argparse.Namespace) -> int:
    root = Path(args.run_dir).resolve()
    reason = str(args.reason).strip()
    if not reason:
        return _emit({"status": "error", "error": "--reason must be non-empty"}, EXIT_BLOCKED)
    state = load_state(root)
    enable_provisional_same_family(root, state, reason)
    return _emit({"status": "enabled", "allow_provisional_same_family": True, "reason": reason}, EXIT_OK)


def _cmd_status(args: argparse.Namespace) -> int:
    root = Path(args.run_dir).resolve()
    state = load_state(root)
    return _emit(
        {
            "run_id": state["run_id"],
            "status": state["status"],
            "stage": state["current_stage"],
            "completed": state["completed_stages"],
            "strikes": state["error_strikes"],
            "locks": state["locks"],
            "host_family": state.get("host_family", UNKNOWN_HOST_FAMILY),
            "pruned_components": state["pruned_components"],
            "p_accept_history": state["p_accept_history"],
        },
        EXIT_OK,
    )


def _cmd_prune_component(args: argparse.Namespace) -> int:
    root = Path(args.run_dir).resolve()
    state = load_state(root)
    if state["current_stage"] != "S2_CODE_PREP":
        return _emit({"status": "BLOCKED", "error": "prune-component is only allowed at S2_CODE_PREP"}, EXIT_BLOCKED)
    name = args.name.strip()
    pruned = list(state.get("pruned_components") or [])
    if name not in pruned:
        pruned.append(name)
        state["pruned_components"] = pruned
        save_state(root, state)
        append_ledger(root, "component_pruned", {"component": name, "reason": args.reason})
    return _emit({"status": "PRUNED", "component": name, "pruned_components": pruned}, EXIT_OK)


def apply_stage_gate_transition(root: Path, state: dict[str, Any], stage_id: str) -> dict[str, Any]:
    """Evaluate stage's gate and commit updates, snapshots, reroutes, or completion atomically."""
    spec = STAGE_SPECS[stage_id]
    gate_id = str(spec.gate_after)
    gate_res = run_gate(gate_id, root, state)
    _apply_gate_updates(root, state, gate_res)
    state.setdefault("gate_receipts", {})[gate_id.upper()] = {
        "passed": gate_res.passed,
        "code": gate_res.code,
        "next_action": gate_res.next_action,
    }
    if not gate_res.passed:
        halted, repairable = _reroute_on_failed_gate(root, state, stage_id, gate_res)
        return {"gate_res": gate_res, "passed": False, "halted": halted, "repairable": repairable, "completed": False}
    clear_error_strikes(state)
    if stage_id not in (state.get("completed_stages") or []):
        state.setdefault("completed_stages", []).append(stage_id)
    if spec.next_stage is None:
        (pipeline_dir(root) / "repair_ticket.json").unlink(missing_ok=True)
        state["status"] = "COMPLETED"
        save_state(root, state)
        append_ledger(root, "completed", {"run_id": state["run_id"]})
        return {"gate_res": gate_res, "passed": True, "halted": False, "repairable": False, "completed": True}
    state["current_stage"] = spec.next_stage
    save_state(root, state)
    return {"gate_res": gate_res, "passed": True, "halted": False, "repairable": False, "completed": False}


def _advance_past_gate(root: Path, state: dict[str, Any], stage_id: str) -> tuple[bool, int | None]:
    outcome = apply_stage_gate_transition(root, state, stage_id)
    gate_res: GateResult = outcome["gate_res"]
    if not outcome["passed"]:
        if outcome["repairable"]:
            return True, None
        status = "HALT_FOR_HUMAN" if outcome["halted"] else gate_res.code
        return False, _emit(
            {"status": status, "stage": state["current_stage"], "reasons": list(gate_res.reasons), "next_action": gate_res.next_action},
            EXIT_BLOCKED,
        )
    if outcome["completed"]:
        return False, _emit({"status": "COMPLETED", "gate": gate_res.code}, EXIT_OK)
    return True, None


def _cmd_advance(args: argparse.Namespace) -> int:
    root = Path(args.run_dir).resolve()
    state = load_state(root)
    if state["status"] == "HALT_FOR_HUMAN":
        return _emit({"status": "HALT_FOR_HUMAN", "stage": state["current_stage"]}, EXIT_BLOCKED)
    if state["status"] == "COMPLETED":
        return _emit({"status": "COMPLETED", "stage": state["current_stage"]}, EXIT_OK)
    _refresh_upstream_digests(root, state)
    stage_id = state["current_stage"]
    spec = STAGE_SPECS[stage_id]
    if spec.gate_after and (state.get("stage_artifacts") or {}).get(stage_id):
        keep_going, terminal_rc = _advance_past_gate(root, state, stage_id)
        if not keep_going:
            return int(EXIT_BLOCKED if terminal_rc is None else terminal_rc)
        stage_id = state["current_stage"]
    if stage_id == "S5_PARALLEL_AUDITS":
        _ensure_s5_rendered_pages(root)
    tasks_path, packet = build_wave_packet(root, state, stage_id)
    active: dict[str, Any] = {"stage": stage_id, "wave_nonce": packet["wave_nonce"], "tasks_path": str(tasks_path)}
    if stage_id == "S2_PRE_GPU_AUDIT" and (root / "src").is_dir():
        src_sha = sha256_directory(root / "src", suffixes=CODE_SUFFIXES)
        active["pre_audit_src_sha"] = src_sha
        state.setdefault("locks", {})["pending_pre_audit_src_sha"] = src_sha
    state["active_wave"] = active
    save_state(root, state)
    append_ledger(root, "wave_exported", {"stage": stage_id, "tasks": len(packet["tasks"])})
    executor = getattr(args, "executor", "none") or "none"
    if executor != "none":
        return _run_headless_executor(executor, tasks_path, root)
    return _emit(
        {"status": "WAVE_REQUIRED", "stage": stage_id, "tasks_path": str(tasks_path), "task_count": len(packet["tasks"])},
        EXIT_WAVE,
    )


def _verify_submission_hmac(root: Path, state: dict[str, Any], tasks_packet: dict[str, Any]) -> bool:
    stage = str(tasks_packet.get("stage") or "")
    task_bindings = [wave_task_binding(t) for t in (tasks_packet.get("tasks") or [])]
    sig = WaveSignature(str(tasks_packet.get("wave_nonce") or ""), str(tasks_packet.get("signature_hex") or ""))
    active = state.get("active_wave") or {}
    return active.get("wave_nonce") == sig.wave_nonce and verify_wave_signature(root, stage, task_bindings, sig)


def _validate_submitted_outputs(tasks_packet: dict[str, Any], responses: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    artifact_paths: list[str] = []
    audit_map: dict[str, str] = {}
    for task in tasks_packet["tasks"]:
        tid = str(task["task_id"])
        if tid not in responses:
            raise SchemaValidationError(f"missing response for task_id {tid!r}")
        out_path = Path(str(responses[tid])).resolve()
        expected_path = Path(str(task["output_path"])).resolve()
        if out_path != expected_path:
            raise SchemaValidationError(f"task {tid!r} path mismatch: expected {expected_path}, got {out_path}")
        if task.get("schema"):
            validate_json_file(out_path, str(task["schema"]))
        elif not out_path.is_file():
            raise SchemaValidationError(f"output file missing for task_id {tid!r}: {out_path}")
        artifact_paths.append(str(out_path))
        if tasks_packet["stage"] == "S5_PARALLEL_AUDITS":
            audit_map[tid] = str(out_path)
    return artifact_paths, audit_map


def _cmd_submit(args: argparse.Namespace) -> int:
    root = Path(args.run_dir).resolve()
    state = load_state(root)
    tasks_packet = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    responses = json.loads(Path(args.responses).read_text(encoding="utf-8"))
    stage = str(tasks_packet.get("stage") or "")
    if not _verify_submission_hmac(root, state, tasks_packet):
        return _emit({"status": "TAMPER_REJECTED", "stage": stage}, EXIT_BLOCKED)
    try:
        artifact_paths, audit_map = _validate_submitted_outputs(tasks_packet, responses)
    except SchemaValidationError as exc:
        halted = record_error_strike(root, state, f"submit:{stage}:{type(exc).__name__}")
        return _emit({"status": "HALT_FOR_HUMAN" if halted else "INVALID_SUBMISSION", "error": str(exc)}, EXIT_BLOCKED)
    stage_artifacts = state.setdefault("stage_artifacts", {})
    stage_artifacts[stage] = artifact_paths
    if audit_map:
        stage_artifacts["S5_PARALLEL_AUDITS_MAP"] = audit_map
    spec = STAGE_SPECS[stage]
    clear_error_strikes(state)
    state["active_wave"] = None
    _clear_matching_repair_ticket(root, stage)
    if spec.gate_after is None and spec.next_stage is not None:
        state.setdefault("completed_stages", []).append(stage)
        state["current_stage"] = spec.next_stage
    save_state(root, state)
    append_ledger(root, "wave_submitted", {"stage": stage, "artifacts": len(artifact_paths)})
    return _emit({"status": "ACCEPTED", "stage": stage, "artifact_count": len(artifact_paths)}, EXIT_OK)


def _cmd_gate(args: argparse.Namespace) -> int:
    root = Path(args.run_dir).resolve()
    state = load_state(root)
    _refresh_upstream_digests(root, state)
    res = run_gate(args.gate_id, root, state)
    _apply_gate_updates(root, state, res)
    state.setdefault("gate_receipts", {})[args.gate_id.upper()] = {
        "passed": res.passed,
        "code": res.code,
        "next_action": res.next_action,
    }
    save_state(root, state)
    return _emit(
        {"gate": args.gate_id.lower(), "passed": res.passed, "code": res.code, "reasons": list(res.reasons), "next_action": res.next_action},
        EXIT_OK if res.passed else EXIT_BLOCKED,
    )


def _run_codex_wave_tasks(root: Path, args: argparse.Namespace) -> int:
    packet = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    state = load_state(root)
    if not _verify_submission_hmac(root, state, packet):
        return _emit({"status": "TAMPER_REJECTED", "stage": str(packet.get("stage") or "")}, EXIT_BLOCKED)
    cf_tasks = [t for t in (packet.get("tasks") or []) if (t.get("capabilities") or {}).get("cross_family") is True]
    if not cf_tasks:
        return _emit({"status": "error", "error": "no cross_family tasks in tasks.json"}, EXIT_BLOCKED)
    cfg = CodexChunkConfig(model=args.model, timeout_s=args.timeout_s, cwd=root)
    wave_ctx = CrossFamilyWaveContext(stage=str(packet["stage"]), wave_nonce=str(packet["wave_nonce"]), config=cfg)
    outputs = {str(task["task_id"]): execute_cross_family_wave_task(root, task, wave_ctx) for task in cf_tasks}
    if args.out:
        atomic_write_json(Path(args.out), outputs)
    return _emit({"status": "ok", "count": len(outputs), "outputs": outputs}, EXIT_OK)


def _cmd_codex_review(args: argparse.Namespace) -> int:
    root = Path(args.run_dir).resolve()
    if args.tasks:
        return _run_codex_wave_tasks(root, args)
    if not args.items:
        return _emit({"status": "error", "error": "provide either --tasks or --items"}, EXIT_BLOCKED)
    items = json.loads(Path(args.items).read_text(encoding="utf-8"))
    cfg = CodexChunkConfig(model=args.model, timeout_s=args.timeout_s, cwd=root)
    results = review_chunks(items, config=cfg)
    if args.out:
        atomic_write_json(Path(args.out), {"chunks": results})
    all_ok = all(r["status"] == "ok" for r in results)
    return _emit({"status": "ok" if all_ok else "incomplete", "count": len(results)}, EXIT_OK if all_ok else EXIT_BLOCKED)


def _cmd_parse_p_accept(args: argparse.Namespace) -> int:
    out_path = Path(args.out).resolve() if args.out else None
    payload = parse_p_accept_report(Path(args.report).resolve(), round_num=args.round, output_path=out_path)
    return _emit(
        {
            "round": payload["round"],
            "tier_key": payload["tier_key"],
            "defects_count": len(payload["defects"]),
            "dropped_class_c_count": payload["dropped_class_c_count"],
            "out": str(out_path) if out_path else "",
        },
        EXIT_OK,
    )


def _render_with_pdftoppm(pdf_path: Path, out_dir: Path, dpi: int) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pdftoppm", "-png", "-r", str(dpi), str(pdf_path), str(out_dir / "page")], check=True)
    return [{"png_path": str(p), "sha256": sha256_file(p)} for p in sorted(out_dir.glob("page-*.png"))]


def _render_with_pymupdf(pdf_path: Path, out_dir: Path, dpi: int) -> list[dict[str, Any]]:
    import pymupdf

    out_dir.mkdir(parents=True, exist_ok=True)
    pages: list[dict[str, Any]] = []
    with pymupdf.open(str(pdf_path)) as doc:
        mat = pymupdf.Matrix(dpi / 72.0, dpi / 72.0)
        for idx, page in enumerate(doc, start=1):
            target = out_dir / f"page-{idx:03d}.png"
            page.get_pixmap(matrix=mat).save(str(target))
            pages.append({"png_path": str(target), "sha256": sha256_file(target)})
    return pages


def _cmd_render_pdf(args: argparse.Namespace) -> int:
    if args.dpi < 300:
        return _emit({"status": "error", "error": "dpi must be >= 300"}, EXIT_BLOCKED)
    pdf_path = Path(args.pdf).resolve()
    if not pdf_path.is_file():
        return _emit({"status": "error", "error": f"PDF missing: {pdf_path}"}, EXIT_INFRA)
    run_root = Path(args.run_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else render_cache_dir(run_root)
    pages = _render_pdf_pages_any(pdf_path, out_dir, args.dpi)
    if pages is None:
        return _emit({"status": "error", "error": "Neither pdftoppm nor pymupdf is installed."}, EXIT_INFRA)
    measured = run_measured_figure_audit(pdf_path)
    manifest = {"pdf": str(pdf_path), "pdf_sha256": sha256_file(pdf_path), "dpi": args.dpi, "rendered_pages": pages, "figure_audit": measured}
    manifest_target = (out_dir.parent / "render_manifest.json") if args.out_dir else render_manifest_path(run_root)
    atomic_write_json(manifest_target, manifest)
    return _emit({"status": "ok", "pages": len(pages), "out_dir": str(out_dir), "manifest_path": str(manifest_target)}, EXIT_OK)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="p-accept autopipeline", description="Code-enforced ARIS research pipeline control plane.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_init = sub.add_parser("init")
    p_init.add_argument("--run-dir", default=".")
    p_init.add_argument("--topic", required=True)
    p_init.add_argument("--venue", default="")
    p_init.add_argument("--run-id", default="")
    p_init.add_argument("--host-family", default=UNKNOWN_HOST_FAMILY)
    p_init.add_argument("--allow-provisional-same-family", action="store_true")
    p_prov = sub.add_parser("allow-provisional")
    p_prov.add_argument("--run-dir", default=".")
    p_prov.add_argument("--reason", required=True)
    sub.add_parser("status").add_argument("--run-dir", default=".")
    p_adv = sub.add_parser("advance")
    p_adv.add_argument("--run-dir", default=".")
    p_adv.add_argument("--executor", choices=("none", "codex-cli", "claude-cli"), default="none")
    p_prune = sub.add_parser("prune-component")
    p_prune.add_argument("--run-dir", default=".")
    p_prune.add_argument("--name", required=True)
    p_prune.add_argument("--reason", default="")
    p_sub = sub.add_parser("submit-subagent-results")
    p_sub.add_argument("--run-dir", default=".")
    p_sub.add_argument("--tasks", required=True)
    p_sub.add_argument("--responses", required=True)
    p_gate = sub.add_parser("gate")
    p_gate.add_argument("--run-dir", default=".")
    p_gate.add_argument("gate_id")
    p_codex = sub.add_parser("codex-review")
    p_codex.add_argument("--run-dir", default=".")
    p_codex.add_argument("--items", default="")
    p_codex.add_argument("--tasks", default="")
    p_codex.add_argument("--out", default="")
    p_codex.add_argument("--model", default=DEFAULT_MODEL)
    p_codex.add_argument("--timeout-s", type=int, default=DEFAULT_TIMEOUT_S)
    p_pa = sub.add_parser("parse-p-accept")
    p_pa.add_argument("--report", required=True)
    p_pa.add_argument("--round", type=int, default=1)
    p_pa.add_argument("--out", default="")
    p_pdf = sub.add_parser("render-pdf-pages")
    p_pdf.add_argument("--run-dir", default=".")
    p_pdf.add_argument("--pdf", required=True)
    p_pdf.add_argument("--out-dir", default="")
    p_pdf.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    dispatch = {
        "init": _cmd_init,
        "allow-provisional": _cmd_allow_provisional,
        "status": _cmd_status,
        "advance": _cmd_advance,
        "prune-component": _cmd_prune_component,
        "submit-subagent-results": _cmd_submit,
        "gate": _cmd_gate,
        "codex-review": _cmd_codex_review,
        "parse-p-accept": _cmd_parse_p_accept,
        "render-pdf-pages": _cmd_render_pdf,
    }
    try:
        return dispatch[args.command](args)
    except (CrossFamilyReviewError, StateError, OSError, json.JSONDecodeError, ValueError, subprocess.CalledProcessError) as exc:
        return _emit({"status": "error", "error": str(exc)}, EXIT_INFRA)


if __name__ == "__main__":
    raise SystemExit(main())
