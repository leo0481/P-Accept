"""Atomic JSON state store, HMAC wave/receipt signing, SHA-256 digests, snapshots, and loop breaker."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXIT_OK = 0
EXIT_INFRA = 1
EXIT_BLOCKED = 2
EXIT_WAVE = 3

PIPELINE_REL_DIR = Path(".aris") / "pipeline"
STATE_FILENAME = "state.json"
LEDGER_FILENAME = "state_ledger.jsonl"
HMAC_KEY_FILENAME = "state_hmac.key"
RENDER_MANIFEST_FILENAME = "render_manifest.json"
RENDER_CACHE_DIRNAME = "render_cache"
UNKNOWN_HOST_FAMILY = "unknown"
DEFAULT_STRIKE_LIMIT = 3
CODE_SUFFIXES: tuple[str, ...] = (".py", ".sh", ".yaml", ".yml", ".json")
_IGNORED_PARTS = frozenset({"__pycache__"})
_IGNORED_NAMES = frozenset({".DS_Store"})
_IGNORED_TEX_SUFFIXES = frozenset({".log", ".aux", ".out", ".toc", ".fls", ".fdb_latexmk", ".bbl", ".blg"})


class StateError(RuntimeError):
    """Raised when persisted pipeline state is missing, corrupt, or tampered."""


@dataclass(frozen=True)
class WaveSignature:
    """Cryptographic binding between a wave packet and the current pipeline state."""

    wave_nonce: str
    signature_hex: str


@dataclass(frozen=True)
class ReceiptContext:
    """Wave coordinates a reviewer receipt is cryptographically bound to."""

    stage: str
    wave_nonce: str
    task_id: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def pipeline_dir(project_root: Path) -> Path:
    return project_root / PIPELINE_REL_DIR


def state_path(project_root: Path) -> Path:
    return pipeline_dir(project_root) / STATE_FILENAME


def ledger_path(project_root: Path) -> Path:
    return pipeline_dir(project_root) / LEDGER_FILENAME


def _hmac_key_path(project_root: Path) -> Path:
    return pipeline_dir(project_root) / HMAC_KEY_FILENAME


def render_cache_dir(project_root: Path) -> Path:
    return pipeline_dir(project_root) / RENDER_CACHE_DIRNAME


def render_manifest_path(project_root: Path) -> Path:
    """Manifest lives outside render_cache/ so the visual auditor cannot copy its precomputed digests."""
    return pipeline_dir(project_root) / RENDER_MANIFEST_FILENAME


def atomic_write_json(target: Path, payload: Any) -> None:
    """Write JSON atomically via temp file in the destination directory plus os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        raise


def _ensure_hmac_key(project_root: Path) -> bytes:
    """Create the per-run HMAC secret once using O_CREAT|O_EXCL so concurrent writes cannot clobber it."""
    key_file = _hmac_key_path(project_root)
    key_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(key_file), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        secret_hex = secrets.token_hex(32)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(secret_hex)
            handle.flush()
            os.fsync(handle.fileno())
        return secret_hex.encode("ascii")
    except FileExistsError:
        return key_file.read_text(encoding="utf-8").strip().encode("ascii")


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a single file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _should_skip_hash_entry(entry: Path, rel: Path, suffixes: tuple[str, ...] | None) -> bool:
    if entry.is_symlink() or not entry.is_file():
        return True
    if any(part in _IGNORED_PARTS for part in rel.parts):
        return True
    if entry.name in _IGNORED_NAMES or entry.name.endswith(".synctex.gz"):
        return True
    if entry.suffix in _IGNORED_TEX_SUFFIXES:
        return True
    return suffixes is not None and entry.suffix not in suffixes


def sha256_directory(directory: Path, suffixes: tuple[str, ...] | None = None) -> str:
    """Return deterministic SHA-256 over sorted relative non-symlink source files and contents."""
    if not directory.is_dir():
        return hashlib.sha256(b"MISSING_DIR").hexdigest()
    digest = hashlib.sha256()
    for entry in sorted(directory.rglob("*")):
        rel = entry.relative_to(directory)
        if _should_skip_hash_entry(entry, rel, suffixes):
            continue
        digest.update(rel.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(entry).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def wave_task_binding(task: dict[str, Any]) -> dict[str, Any]:
    """Return the signed subset of a tasks.json entry (routing, tier, and capabilities cannot be flipped)."""
    return {
        "task_id": str(task["task_id"]),
        "schema": str(task.get("schema") or ""),
        "output_path": str(task["output_path"]),
        "role": str(task.get("role") or ""),
        "model_tier": str(task.get("model_tier") or ""),
        "capabilities": dict(task.get("capabilities") or {}),
    }


def _canonical_wave_bytes(stage: str, wave_nonce: str, task_bindings: list[dict[str, Any]]) -> bytes:
    ordered = sorted((wave_task_binding(b) for b in task_bindings), key=lambda entry: entry["task_id"])
    body = {"stage": stage, "wave_nonce": wave_nonce, "tasks": ordered}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_wave(project_root: Path, stage: str, task_bindings: list[dict[str, Any]]) -> WaveSignature:
    """Generate a fresh nonce and HMAC-SHA256 signature binding full task specs."""
    key = _ensure_hmac_key(project_root)
    nonce = secrets.token_hex(16)
    mac = hmac.new(key, _canonical_wave_bytes(stage, nonce, task_bindings), hashlib.sha256).hexdigest()
    return WaveSignature(wave_nonce=nonce, signature_hex=mac)


def verify_wave_signature(
    project_root: Path,
    stage: str,
    task_bindings: list[dict[str, Any]],
    signature: WaveSignature,
) -> bool:
    """Verify a submitted wave's nonce and HMAC-SHA256 task-spec signature in constant time."""
    key_file = _hmac_key_path(project_root)
    if not key_file.is_file():
        return False
    key = key_file.read_text(encoding="utf-8").strip().encode("ascii")
    expected = hmac.new(key, _canonical_wave_bytes(stage, signature.wave_nonce, task_bindings), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature.signature_hex)


def payload_sha256(payload: dict[str, Any]) -> str:
    """Return canonical JSON SHA-256 of a review artifact excluding its `reviewer_receipt`."""
    body = {k: v for k, v in payload.items() if k != "reviewer_receipt"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _canonical_receipt_bytes(receipt: dict[str, Any]) -> bytes:
    unsigned = {k: v for k, v in receipt.items() if k != "receipt_hmac"}
    return json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_reviewer_receipt(
    project_root: Path,
    receipt: dict[str, Any],
    *,
    payload: dict[str, Any],
    context: ReceiptContext,
) -> dict[str, Any]:
    """Stamp wave coordinates + payload digest onto a receipt and HMAC every receipt field."""
    bound = {
        **{k: v for k, v in receipt.items() if k != "receipt_hmac"},
        "stage": context.stage,
        "wave_nonce": context.wave_nonce,
        "task_id": context.task_id,
        "payload_sha256": payload_sha256(payload),
    }
    key = _ensure_hmac_key(project_root)
    mac = hmac.new(key, _canonical_receipt_bytes(bound), hashlib.sha256).hexdigest()
    return {**bound, "receipt_hmac": mac}


def verify_reviewer_receipt(project_root: Path, receipt: dict[str, Any], *, payload: dict[str, Any]) -> bool:
    """Verify the receipt HMAC and that it binds exactly this payload (rejects payload swaps/replays)."""
    provided = receipt.get("receipt_hmac")
    key_file = _hmac_key_path(project_root)
    if not isinstance(provided, str) or not provided or not key_file.is_file():
        return False
    if any(not isinstance(receipt.get(name), str) for name in ("stage", "wave_nonce", "task_id")):
        return False
    if receipt.get("payload_sha256") != payload_sha256(payload):
        return False
    key = key_file.read_text(encoding="utf-8").strip().encode("ascii")
    expected = hmac.new(key, _canonical_receipt_bytes(receipt), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, provided)


def save_paper_snapshot(project_root: Path, round_num: int) -> Path:
    """Snapshot paper/main.pdf and paper/sections/*.tex for rollback on regression."""
    snap_dir = pipeline_dir(project_root) / "snapshots" / f"p_accept_r{round_num}"
    if snap_dir.exists():
        shutil.rmtree(snap_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)
    paper_dir = project_root / "paper"
    pdf = paper_dir / "main.pdf"
    if pdf.is_file():
        shutil.copy2(pdf, snap_dir / "main.pdf")
    sec_dir = paper_dir / "sections"
    if sec_dir.is_dir():
        dst_sec = snap_dir / "sections"
        dst_sec.mkdir(parents=True, exist_ok=True)
        for tex in sec_dir.glob("*.tex"):
            shutil.copy2(tex, dst_sec / tex.name)
    return snap_dir


def restore_paper_snapshot(project_root: Path, snapshot_dir: Path) -> bool:
    """Restore paper/main.pdf and paper/sections/*.tex from a saved peak snapshot."""
    if not snapshot_dir.is_dir():
        return False
    paper_dir = project_root / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    snap_pdf = snapshot_dir / "main.pdf"
    if snap_pdf.is_file():
        shutil.copy2(snap_pdf, paper_dir / "main.pdf")
    snap_sec = snapshot_dir / "sections"
    if snap_sec.is_dir():
        dst_sec = paper_dir / "sections"
        dst_sec.mkdir(parents=True, exist_ok=True)
        for tex in snap_sec.glob("*.tex"):
            shutil.copy2(tex, dst_sec / tex.name)
    return True


def append_ledger(project_root: Path, event: str, details: dict[str, Any]) -> None:
    """Append an immutable JSONL audit record to state_ledger.jsonl."""
    path = ledger_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": utc_now_iso(), "event": event, **details}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def init_state(project_root: Path, topic: str, venue: str = "", run_id: str = "") -> dict[str, Any]:
    """Initialize a fresh pipeline state store and HMAC key under .aris/pipeline/."""
    pipeline_dir(project_root).mkdir(parents=True, exist_ok=True)
    _ensure_hmac_key(project_root)
    effective_run_id = run_id.strip() or f"run_{datetime.now(timezone.utc).strftime('%Y%m%d')}_{secrets.token_hex(4)}"
    initial_state: dict[str, Any] = {
        "run_id": effective_run_id,
        "topic": topic,
        "venue": venue,
        "current_stage": "S1_LIT_SCOUT",
        "status": "active",
        "created_at": utc_now_iso(),
        "updated_at": utc_now_iso(),
        "completed_stages": [],
        "active_wave": None,
        "artifact_digests": {},
        "stage_artifacts": {},
        "gate_receipts": {},
        "locks": {"require_signed_receipts": True, "allow_provisional_same_family": False},
        "host_family": UNKNOWN_HOST_FAMILY,
        "pruned_components": [],
        "loop_counts": {"ablation_rerun": 0, "audit_fix": 0, "p_accept_round": 0},
        "error_strikes": {"last_signature": "", "count": 0, "recent_signatures": []},
        "p_accept_history": [],
        "best_p_accept_snapshot": None,
        "g5_baseline": None,
    }
    atomic_write_json(state_path(project_root), initial_state)
    append_ledger(project_root, "init", {"run_id": effective_run_id, "topic": topic, "venue": venue})
    return initial_state


def load_state(project_root: Path) -> dict[str, Any]:
    """Read and validate presence of .aris/pipeline/state.json."""
    target = state_path(project_root)
    if not target.is_file():
        raise StateError(f"Pipeline state not initialized at {target}. Run `p-accept autopipeline init` first.")
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StateError(f"Corrupt pipeline state at {target}: {exc}") from exc
    if not isinstance(loaded, dict) or "current_stage" not in loaded:
        raise StateError(f"Invalid pipeline state schema at {target}")
    return loaded


def save_state(project_root: Path, state: dict[str, Any]) -> None:
    """Persist updated state atomically with an updated UTC timestamp."""
    state["updated_at"] = utc_now_iso()
    atomic_write_json(state_path(project_root), state)


def enable_provisional_same_family(project_root: Path, state: dict[str, Any], reason: str) -> None:
    """Explicitly allow same-family provisional review receipts and record the audited reason."""
    state.setdefault("locks", {})["allow_provisional_same_family"] = True
    save_state(project_root, state)
    append_ledger(
        project_root,
        "provisional_same_family_enabled",
        {"reason": reason, "host_family": state.get("host_family", UNKNOWN_HOST_FAMILY)},
    )


def _is_two_cycle(recent: list[str]) -> bool:
    return len(recent) >= 4 and recent[-1] == recent[-3] and recent[-2] == recent[-4] and recent[-1] != recent[-2]


def record_error_strike(
    project_root: Path,
    state: dict[str, Any],
    error_signature: str,
    limit: int = DEFAULT_STRIKE_LIMIT,
) -> bool:
    """Halt on consecutive identical errors or 2-cycle oscillation (A, B, A, B)."""
    strikes = state.setdefault("error_strikes", {"last_signature": "", "count": 0, "recent_signatures": []})
    recent = list(strikes.get("recent_signatures") or [])
    recent.append(error_signature)
    strikes["recent_signatures"] = recent[-8:]
    strikes["count"] = int(strikes.get("count", 0)) + 1 if strikes.get("last_signature") == error_signature else 1
    strikes["last_signature"] = error_signature
    halted = strikes["count"] >= limit or _is_two_cycle(strikes["recent_signatures"])
    if halted:
        state["status"] = "HALT_FOR_HUMAN"
        reason = "two_cycle_oscillation" if _is_two_cycle(strikes["recent_signatures"]) else "consecutive_strikes"
        append_ledger(project_root, "halt_for_human", {"error_signature": error_signature, "reason": reason})
    save_state(project_root, state)
    return halted


def clear_error_strikes(state: dict[str, Any]) -> None:
    state["error_strikes"] = {"last_signature": "", "count": 0, "recent_signatures": []}


def invalidate_downstream_receipts(
    project_root: Path,
    state: dict[str, Any],
    upstream_key: str,
    new_digest: str,
) -> list[str]:
    """Invalidate downstream gate receipts if a tracked upstream artifact digest changed."""
    digests = state.setdefault("artifact_digests", {})
    previous = digests.get(upstream_key)
    digests[upstream_key] = new_digest
    if previous is None or previous == new_digest:
        return []
    # Match case-insensitively because CLI receipts use uppercase ("G2A") while callers may pass "G2a".
    invalidated_targets = {gate_id.upper() for gate_id in _downstream_gates_for(upstream_key)}
    receipts = state.setdefault("gate_receipts", {})
    removed: list[str] = []
    for gate_id in list(receipts.keys()):
        if gate_id.upper() in invalidated_targets:
            del receipts[gate_id]
            removed.append(gate_id)
    if removed:
        append_ledger(project_root, "receipts_invalidated", {"upstream_key": upstream_key, "removed_gates": removed})
    save_state(project_root, state)
    return removed


def _downstream_gates_for(upstream_key: str) -> tuple[str, ...]:
    if upstream_key.startswith("code") or upstream_key.startswith("eval_harness"):
        return ("G2a", "G2b", "G3", "G4c", "G5", "G6")
    if upstream_key.startswith("results"):
        return ("G2b", "G3", "G4b", "G5", "G6")
    if upstream_key.startswith("paper") or upstream_key.startswith("sections"):
        return ("G4c", "G5", "G6")
    if upstream_key.startswith("figures"):
        return ("G4b", "G4c", "G5", "G6")
    return ("G5", "G6")
