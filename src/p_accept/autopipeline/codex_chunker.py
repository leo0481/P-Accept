"""Timeout-proof chunked cross-family reviewer wrapper over `codex exec`."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .schemas import validate_payload
from .state import ReceiptContext, atomic_write_json, sign_reviewer_receipt


DEFAULT_MODEL = "gpt-6.3-astra"
DEFAULT_TIMEOUT_S = 90
_BANNER_MODEL_RE = re.compile(r"^model:\s*(\S+)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class CodexChunkConfig:
    """Execution parameters for a single chunked cross-family review call."""

    model: str = DEFAULT_MODEL
    timeout_s: int = DEFAULT_TIMEOUT_S
    cwd: Path | None = None
    max_words: int = 250


@dataclass(frozen=True)
class CrossFamilyWaveContext:
    """Signed wave coordinates plus Codex settings for executing cross-family tasks."""

    stage: str
    wave_nonce: str
    config: CodexChunkConfig = field(default_factory=CodexChunkConfig)


class CrossFamilyReviewError(RuntimeError):
    """Raised when a cross-family review produced no usable JSON (timeout, unavailable, or error)."""


@dataclass(frozen=True)
class AttemptRecord:
    """Outcome metadata captured for a single `codex exec` invocation."""

    model: str
    effort: str
    status: str
    elapsed_s: float
    stdout: str
    stderr: str
    cmd: list[str]


def codex_available() -> bool:
    """Return True when the `codex` CLI binary is on PATH."""
    return shutil.which("codex") is not None


def build_codex_command(model: str, effort: str) -> list[str]:
    """Return the verified non-interactive read-only `codex exec` command."""
    return [
        "codex",
        "exec",
        "-m",
        model,
        "-c",
        f'model_reasoning_effort="{effort}"',
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "--ephemeral",
        "-",
    ]


def _extract_json_from_output(stdout_text: str) -> dict[str, Any] | None:
    text = stdout_text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _build_receipt(attempt: AttemptRecord, final_status: str) -> dict[str, Any]:
    banner = _BANNER_MODEL_RE.search(attempt.stderr) or _BANNER_MODEL_RE.search(attempt.stdout)
    reported_model = banner.group(1) if banner else attempt.model
    cmd_sha = hashlib.sha256(" ".join(attempt.cmd).encode("utf-8")).hexdigest()[:16]
    out_sha = hashlib.sha256(attempt.stdout.encode("utf-8")).hexdigest()[:16]
    return {
        "model": reported_model,
        "provider": "openai",
        "effort": attempt.effort,
        "status": final_status,
        "elapsed_s": round(attempt.elapsed_s, 3),
        "receipt_id": f"codex_{uuid.uuid4().hex[:12]}",
        "command_sha256": cmd_sha,
        "output_sha256": out_sha,
    }


def _invoke_once(
    prompt: str,
    effort: str,
    config: CodexChunkConfig,
    runner: Callable[..., subprocess.CompletedProcess[str]],
) -> AttemptRecord:
    cmd = build_codex_command(config.model, effort)
    t0 = time.monotonic()
    try:
        proc = runner(
            cmd,
            input=prompt,
            text=True,
            capture_output=True,
            timeout=config.timeout_s,
            cwd=str(config.cwd) if config.cwd else None,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return AttemptRecord(config.model, effort, "timeout", time.monotonic() - t0, "", "", cmd)
    except FileNotFoundError:
        return AttemptRecord(config.model, effort, "unavailable", time.monotonic() - t0, "", "", cmd)
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    status = "ok" if proc.returncode == 0 and stdout else "error"
    return AttemptRecord(config.model, effort, status, time.monotonic() - t0, stdout, stderr, cmd)


def _wrap_chunk_prompt(item_prompt: str, max_words: int) -> str:
    return (
        f"Return a single strict JSON object (<= {max_words} words, no extra prose or fences).\n\n"
        f"{item_prompt.strip()}\n"
    )


def review_single_chunk(
    item_prompt: str,
    config: CodexChunkConfig | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Review exactly one item via `codex exec`: high effort first, one medium retry on timeout."""
    cfg = config or CodexChunkConfig()
    exec_fn = runner or subprocess.run
    wrapped = _wrap_chunk_prompt(item_prompt, cfg.max_words)

    attempts: list[dict[str, Any]] = []
    for effort in ("high", "medium"):
        record = _invoke_once(wrapped, effort, cfg, exec_fn)
        parsed = _extract_json_from_output(record.stdout) if record.status == "ok" else None
        effective_status = "error" if (record.status == "ok" and parsed is None) else record.status
        receipt = _build_receipt(record, effective_status)
        attempts.append(receipt)
        if effective_status == "ok":
            return {
                "status": "ok",
                "parsed": parsed,
                "raw_output": record.stdout,
                "reviewer_receipt": receipt,
                "attempts": attempts,
            }
        # Only TimeoutExpired justifies a reduced-effort retry; parse/CLI errors fail immediately.
        if effective_status != "timeout":
            break

    final_receipt = attempts[-1]
    return {
        "status": final_receipt["status"],
        "parsed": None,
        "raw_output": "",
        "reviewer_receipt": final_receipt,
        "attempts": attempts,
    }


def review_chunks(
    items: list[dict[str, str]],
    config: CodexChunkConfig | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> list[dict[str, Any]]:
    """Run isolated 1-item chunk reviews without fabricating PASS on failures."""
    return [
        {"item_id": entry["item_id"], **review_single_chunk(entry["prompt"], config=config, runner=runner)}
        for entry in items
    ]


def write_signed_review(run_dir: Path, task: dict[str, Any], review: dict[str, Any], context: ReceiptContext) -> str:
    """Bind the review payload into an HMAC-signed receipt, validate the schema, and write output atomically."""
    payload = {k: v for k, v in review.items() if k != "reviewer_receipt"}
    receipt = sign_reviewer_receipt(run_dir, dict(review["reviewer_receipt"]), payload=payload, context=context)
    merged = validate_payload(str(task["schema"]), {**payload, "reviewer_receipt": receipt})
    output_path = Path(str(task["output_path"]))
    atomic_write_json(output_path, merged)
    return str(output_path)


def execute_cross_family_wave_task(
    run_dir: Path,
    task: dict[str, Any],
    wave_ctx: CrossFamilyWaveContext,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> str:
    """Run one cross-family task's staged prompt through `codex exec` and write the signed artifact."""
    prompt = Path(str(task["prompt_path"])).read_text(encoding="utf-8")
    outcome = review_single_chunk(prompt, config=wave_ctx.config, runner=runner)
    if outcome["status"] != "ok":
        raise CrossFamilyReviewError(f"cross-family review for {task['task_id']} returned status {outcome['status']!r}")
    review = {**outcome["parsed"], "reviewer_receipt": outcome["reviewer_receipt"]}
    context = ReceiptContext(wave_ctx.stage, wave_ctx.wave_nonce, str(task["task_id"]))
    return write_signed_review(run_dir, task, review, context)
