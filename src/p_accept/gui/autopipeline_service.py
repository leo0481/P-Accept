"""Thread-safe GUI service exposing authorized AutoPipeline runs without leaking secrets."""

from __future__ import annotations

from dataclasses import dataclass
import json
import secrets
import threading
from pathlib import Path
from typing import Any

from p_accept.autopipeline.cli import apply_stage_gate_transition, main as autopipeline_cli_main
from p_accept.autopipeline.p_accept_loop import parse_p_accept_report
from p_accept.autopipeline.state import (
    LEDGER_FILENAME,
    PIPELINE_REL_DIR,
    STATE_FILENAME,
    StateError,
    append_ledger,
    atomic_write_json,
    init_state,
    load_state,
    pipeline_dir,
    save_state,
)
from p_accept.autopipeline.wave_builder import STAGE_ORDER
from p_accept.gui.contracts import GuiError
from p_accept.gui.files import FileRegistry
from p_accept.gui.reports import ReportService
from p_accept.gui.security import SecurityPolicy

_SKIP_SCAN_DIRS = frozenset({
    ".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", ".mypy_cache",
})
_SECRET_WAVE_KEYS = frozenset({"wave_nonce", "signature_hex"})
_SECRET_LOCK_KEYS = frozenset({"pending_pre_audit_src_sha"})


def _read_ledger_tail(run_dir: Path, limit: int = 50) -> list[dict[str, Any]]:
    path = pipeline_dir(run_dir) / LEDGER_FILENAME
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    return records[-limit:]


def _read_repair_ticket(run_dir: Path) -> dict[str, Any] | None:
    path = pipeline_dir(run_dir) / "repair_ticket.json"
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _sanitize_active_wave(raw_wave: Any) -> dict[str, Any] | None:
    if not isinstance(raw_wave, dict):
        return None
    tasks_path = str(raw_wave.get("tasks_path") or "")
    task_count = 0
    if tasks_path:
        tpath = Path(tasks_path)
        if tpath.is_file():
            try:
                pkt = json.loads(tpath.read_text(encoding="utf-8"))
                task_count = len(pkt.get("tasks") or []) if isinstance(pkt, dict) else 0
            except (OSError, json.JSONDecodeError):
                task_count = 0
    sanitized = {
        "stage": str(raw_wave.get("stage") or ""),
        "task_count": task_count,
        "tasks_path": tasks_path,
    }
    return {k: v for k, v in sanitized.items() if k not in _SECRET_WAVE_KEYS}


def _public_locks(raw_locks: Any) -> dict[str, Any]:
    if not isinstance(raw_locks, dict):
        return {}
    return {
        str(k): v
        for k, v in raw_locks.items()
        if k not in _SECRET_LOCK_KEYS and not str(k).lower().endswith("_key")
    }


def _build_public_snapshot(run_dir: Path, state: dict[str, Any]) -> dict[str, Any]:
    pdf_path = run_dir / "paper" / "main.pdf"
    return {
        "run_id": str(state.get("run_id") or ""),
        "run_dir": str(run_dir),
        "topic": str(state.get("topic") or ""),
        "venue": str(state.get("venue") or ""),
        "status": str(state.get("status") or "active"),
        "current_stage": str(state.get("current_stage") or ""),
        "stage_order": list(STAGE_ORDER),
        "completed_stages": list(state.get("completed_stages") or []),
        "gate_receipts": dict(state.get("gate_receipts") or {}),
        "locks": _public_locks(state.get("locks")),
        "pruned_components": list(state.get("pruned_components") or []),
        "loop_counts": dict(state.get("loop_counts") or {}),
        "error_strikes": dict(state.get("error_strikes") or {}),
        "active_wave": _sanitize_active_wave(state.get("active_wave")),
        "repair_ticket": _read_repair_ticket(run_dir),
        "p_accept_history": list(state.get("p_accept_history") or []),
        "ledger_tail": _read_ledger_tail(run_dir, limit=50),
        "candidate_pdf_ready": pdf_path.is_file() and pdf_path.stat().st_size > 0,
    }


def _compact_summary(run_dir: Path, state: dict[str, Any]) -> dict[str, Any]:
    pdf_path = run_dir / "paper" / "main.pdf"
    return {
        "run_id": str(state.get("run_id") or ""),
        "run_dir": str(run_dir),
        "topic": str(state.get("topic") or ""),
        "venue": str(state.get("venue") or ""),
        "status": str(state.get("status") or "active"),
        "current_stage": str(state.get("current_stage") or ""),
        "completed_count": len(state.get("completed_stages") or []),
        "total_stages": len(STAGE_ORDER),
        "p_accept_rounds": len(state.get("p_accept_history") or []),
        "candidate_pdf_ready": pdf_path.is_file() and pdf_path.stat().st_size > 0,
        "updated_at": str(state.get("updated_at") or ""),
    }


def _run_cli_captured(args: list[str]) -> tuple[int, dict[str, Any]]:
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = int(autopipeline_cli_main(args))
    text = buf.getvalue().strip()
    if not text:
        return code, {}
    last_line = text.splitlines()[-1]
    try:
        parsed = json.loads(last_line)
    except json.JSONDecodeError:
        return code, {"raw": text}
    return code, parsed if isinstance(parsed, dict) else {"value": parsed}


def _discover_state_dirs(base: Path) -> list[Path]:
    found: list[Path] = []
    if not base.is_dir():
        return found
    if (base / PIPELINE_REL_DIR / STATE_FILENAME).is_file():
        found.append(base.resolve())
    try:
        children = sorted(base.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return found
    for child in children:
        if child.name.startswith(".") or child.name in _SKIP_SCAN_DIRS or not child.is_dir() or child.is_symlink():
            continue
        if (child / PIPELINE_REL_DIR / STATE_FILENAME).is_file():
            found.append(child.resolve())
    return found


@dataclass(frozen=True)
class AutoPipelineDeps:
    """Dependencies and authorized roots for AutoPipelineService."""

    security: SecurityPolicy
    files: FileRegistry
    reports: ReportService
    workspace: Path
    cwd: Path


class AutoPipelineService:
    """Authorizes, inspects, advances, and bridges AutoPipeline runs inside the GUI."""

    def __init__(self, deps: AutoPipelineDeps) -> None:
        self._security = deps.security
        self._files = deps.files
        self._reports = deps.reports
        self._workspace = Path(deps.workspace).resolve()
        self._cwd = Path(deps.cwd).resolve()
        self._lock = threading.Lock()
        self._runs_by_id: dict[str, Path] = {}

    def _authorize_run_dir(self, raw_dir: str | Path, *, allow_create: bool = False) -> Path:
        text = str(raw_dir or "").strip()
        if not text or "\x00" in text:
            raise GuiError(400, "INVALID_PATH", "run_dir must be a non-empty valid path", field="run_dir")
        candidate = Path(text).expanduser()
        if not candidate.is_absolute():
            candidate = self._cwd / candidate
        resolved = candidate.resolve(strict=False)
        if allow_create:
            if not resolved.exists():
                parent = self._security.resolve_authorized_path(resolved.parent, expect_dir=True)
                resolved = (parent / resolved.name).resolve(strict=False)
                resolved.mkdir(parents=True, exist_ok=True)
        return self._security.resolve_authorized_path(resolved, expect_dir=True)

    def _register_dir(self, run_dir: Path) -> str | None:
        try:
            state = load_state(run_dir)
        except StateError:
            return None
        run_id = str(state.get("run_id") or "")
        if not run_id:
            return None
        with self._lock:
            self._runs_by_id[run_id] = run_dir
        return run_id

    def _resolve_run_dir(self, run_id: str) -> Path:
        self._scan_known_roots()
        with self._lock:
            run_dir = self._runs_by_id.get(run_id)
        if run_dir is None:
            raise GuiError(404, "RUN_NOT_FOUND", f"AutoPipeline run not found: {run_id}")
        return self._security.resolve_authorized_path(run_dir, expect_dir=True)

    def _scan_known_roots(self) -> list[Path]:
        candidates: list[Path] = []
        seen: set[Path] = set()
        for root in (self._cwd, self._workspace, self._workspace / "autopipeline_runs"):
            for hit in _discover_state_dirs(root):
                if hit not in seen:
                    seen.add(hit)
                    candidates.append(hit)
        with self._lock:
            for existing in list(self._runs_by_id.values()):
                if existing not in seen and (existing / PIPELINE_REL_DIR / STATE_FILENAME).is_file():
                    seen.add(existing)
                    candidates.append(existing)
        authorized: list[Path] = []
        for hit in candidates:
            try:
                checked = self._security.resolve_authorized_path(hit, expect_dir=True)
            except GuiError:
                continue
            self._register_dir(checked)
            authorized.append(checked)
        return authorized

    def list_runs(self) -> list[dict[str, Any]]:
        """Scan authorized workspace roots and return compact run summaries."""
        summaries: list[dict[str, Any]] = []
        for run_dir in self._scan_known_roots():
            try:
                state = load_state(run_dir)
            except StateError:
                continue
            summaries.append(_compact_summary(run_dir, state))
        summaries.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
        return summaries

    def get_run(self, run_id: str) -> dict[str, Any]:
        """Return safe, secret-stripped JSON snapshot for a single run."""
        run_dir = self._resolve_run_dir(run_id)
        try:
            state = load_state(run_dir)
        except StateError as exc:
            raise GuiError(404, "RUN_NOT_FOUND", str(exc)) from exc
        return _build_public_snapshot(run_dir, state)

    def init_run(
        self,
        *,
        run_dir: str,
        topic: str,
        venue: str = "",
        run_id: str = "",
    ) -> dict[str, Any]:
        """Validate run_dir under authorized roots, initialize state, and return snapshot."""
        clean_topic = str(topic or "").strip()
        if not clean_topic:
            raise GuiError(400, "MISSING_FIELD", "topic is required", field="topic")
        resolved = self._authorize_run_dir(run_dir, allow_create=True)
        if (resolved / PIPELINE_REL_DIR / STATE_FILENAME).is_file():
            existing = load_state(resolved)
            eff_id = str(existing.get("run_id") or "")
            if eff_id:
                with self._lock:
                    self._runs_by_id[eff_id] = resolved
            raise GuiError(409, "RUN_EXISTS", f"Run already initialized in {resolved.name} ({eff_id})")
        state = init_state(resolved, topic=clean_topic, venue=str(venue or "").strip(), run_id=str(run_id or "").strip())
        eff_id = str(state["run_id"])
        with self._lock:
            self._runs_by_id[eff_id] = resolved
        return _build_public_snapshot(resolved, state)

    def advance_run(self, run_id: str) -> dict[str, Any]:
        """Run non-blocking autopipeline advance (wave export / gate check only)."""
        run_dir = self._resolve_run_dir(run_id)
        exit_code, result = _run_cli_captured(["advance", "--run-dir", str(run_dir)])
        return {"exit_code": exit_code, "result": result, "run": self.get_run(run_id)}

    def prune_component(self, run_id: str, *, name: str, reason: str = "") -> dict[str, Any]:
        """Run legal S2_CODE_PREP negative-ablation component pruning."""
        clean_name = str(name or "").strip()
        if not clean_name:
            raise GuiError(400, "MISSING_FIELD", "name is required", field="name")
        run_dir = self._resolve_run_dir(run_id)
        exit_code, result = _run_cli_captured(
            ["prune-component", "--run-dir", str(run_dir), "--name", clean_name, "--reason", str(reason or "")]
        )
        return {"exit_code": exit_code, "result": result, "run": self.get_run(run_id)}

    def handoff_to_evaluate(self, run_id: str) -> dict[str, Any]:
        """Register <run_dir>/paper/main.pdf as a candidate so GUI opens Stage 6 Evaluate prefilled."""
        run_dir = self._resolve_run_dir(run_id)
        state = load_state(run_dir)
        pdf_path = run_dir / "paper" / "main.pdf"
        if not pdf_path.exists() and not pdf_path.is_symlink():
            raise GuiError(404, "CANDIDATE_PDF_MISSING", "paper/main.pdf is missing or empty for this run.")
        resolved_pdf = self._security.resolve_authorized_path(pdf_path, expect_dir=False)
        if not resolved_pdf.is_relative_to(run_dir):
            raise GuiError(403, "PATH_NOT_AUTHORIZED", "paper/main.pdf resolves outside its authorized run directory.")
        if not resolved_pdf.is_file() or resolved_pdf.stat().st_size == 0:
            raise GuiError(404, "CANDIDATE_PDF_MISSING", "paper/main.pdf is missing or empty for this run.")
        rec = self._files.register_path(resolved_pdf, role="candidate")
        round_num = len(state.get("p_accept_history") or []) + 1
        return {
            "run_id": run_id,
            "candidate_id": rec["id"],
            "venue": str(state.get("venue") or "ICLR"),
            "round_num": round_num,
            "suggested_report_path": str(run_dir / f"p_accept_report_r{round_num}.json"),
        }

    def ingest_report(self, run_id: str, *, report_id: str) -> dict[str, Any]:
        """Convert a loaded GUI report into blind defects and run the shared G6 transition."""
        run_dir = self._resolve_run_dir(run_id)
        report_entry = self._reports.get_report(str(report_id or "").strip())
        state = load_state(run_dir)
        round_num = len(state.get("p_accept_history") or []) + 1
        pdir = pipeline_dir(run_dir)
        tmp_report_path = pdir / f"_gui_report_r{round_num}_{secrets.token_hex(3)}.json"
        defects_path = pdir / f"P_ACCEPT_DEFECTS_r{round_num}.json"
        atomic_write_json(tmp_report_path, report_entry["payload"])
        try:
            defects = parse_p_accept_report(tmp_report_path, round_num=round_num, output_path=defects_path)
        finally:
            tmp_report_path.unlink(missing_ok=True)
        state.setdefault("stage_artifacts", {})["S6_P_ACCEPT_EVAL"] = [str(defects_path)]
        state["active_wave"] = None
        save_state(run_dir, state)
        append_ledger(run_dir, "gui_report_ingested", {"report_id": report_id, "round": round_num})
        outcome = apply_stage_gate_transition(run_dir, state, "S6_P_ACCEPT_EVAL")
        gate_res = outcome["gate_res"]
        return {
            "round": defects["round"],
            "defects_count": len(defects["defects"]),
            "dropped_class_c_count": defects["dropped_class_c_count"],
            "gate": {
                "gate": "g6",
                "passed": gate_res.passed,
                "code": gate_res.code,
                "reasons": list(gate_res.reasons),
                "next_action": gate_res.next_action,
            },
            "run": self.get_run(run_id),
        }


__all__ = ["AutoPipelineDeps", "AutoPipelineService"]
