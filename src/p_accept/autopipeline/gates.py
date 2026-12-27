"""Fail-closed deterministic pipeline gates G1..G6 and measured figure audit adapter."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .p_accept_loop import check_soundness_monotonicity, evaluate_p_accept_round
from .schemas import SchemaValidationError, validate_json_file
from .state import (
    CODE_SUFFIXES,
    UNKNOWN_HOST_FAMILY,
    render_cache_dir,
    render_manifest_path,
    sha256_directory,
    sha256_file,
    verify_reviewer_receipt,
)


_LOCAL_MACRO_RE = re.compile(r"\\(?:re)?newcommand\b|\\providecommand\b|\\(?:e|g|x)?def\b|\\let\b")
_MARKER_RE = re.compile(r"\b(?:TODO|FIXME|XXX)\b")
_UNDEF_REF_RE = re.compile(r"LaTeX Warning: Reference `[^']+' on page \d+ undefined|There were undefined references")
_UNDEF_CITE_RE = re.compile(r"LaTeX Warning: Citation `[^']+' on page \d+ undefined|There were undefined citations")
_PAGE_COUNT_RE = re.compile(r"Output written on .+ \((\d+) pages?", re.IGNORECASE)
_GENUINE_CROSS_FAMILY_PROVIDERS = frozenset({"openai", "anthropic", "google", "deepseek", "xai"})


@dataclass(frozen=True)
class GateResult:
    """Structured pure gate verdict plus optional state updates for CLI commit."""

    passed: bool
    code: str
    reasons: tuple[str, ...]
    next_action: str
    state_updates: dict[str, Any] = field(default_factory=dict)


def _fail(code: str, reasons: list[str], next_action: str, updates: dict[str, Any] | None = None) -> GateResult:
    return GateResult(False, code, tuple(reasons), next_action, dict(updates or {}))


def _ok(code: str, next_action: str = "advance", updates: dict[str, Any] | None = None) -> GateResult:
    return GateResult(True, code, (), next_action, dict(updates or {}))


def run_measured_figure_audit(pdf_path: Path) -> dict[str, Any]:
    """Run P-Accept's 0-token measured figure layer (`p_accept.figures.check_figures`) on a PDF."""
    target = Path(pdf_path)
    if not target.is_file():
        return {"available": False, "reason": f"PDF missing: {target}"}
    try:
        from p_accept.figures import check_figures
    except ImportError as exc:
        return {"available": False, "reason": f"p_accept.figures unavailable: {exc}"}
    measured = check_figures(target)
    return {
        "available": True,
        "candidate": measured.get("candidate"),
        "pages": measured.get("pages"),
        "summary": measured.get("summary", {}),
        "model_calls": measured.get("model_calls", 0),
    }


def _strip_tex_comment(line: str) -> str:
    """Strip unescaped LaTeX '%' comments while preserving literal '\\%'."""
    idx = 0
    while idx < len(line):
        if line[idx] == "%":
            backslashes = 0
            pos = idx - 1
            while pos >= 0 and line[pos] == "\\":
                backslashes += 1
                pos -= 1
            if backslashes % 2 == 0:
                return line[:idx]
        idx += 1
    return line


def _load_artifact(project_root: Path, rel_or_abs: str, schema_name: str) -> dict[str, Any]:
    path = Path(rel_or_abs)
    resolved = path if path.is_absolute() else (project_root / path)
    return validate_json_file(resolved, schema_name)


def _is_allowed_provisional(state: dict[str, Any], receipt: dict[str, Any]) -> bool:
    allowed = (state.get("locks") or {}).get("allow_provisional_same_family") is True
    return allowed and receipt.get("provisional_same_family") is True


def _receipt_is_ok(project_root: Path, state: dict[str, Any], payload: dict[str, Any]) -> tuple[bool, str]:
    receipt = payload.get("reviewer_receipt") or {}
    if receipt.get("status") != "ok":
        return False, f"reviewer receipt status is {receipt.get('status')!r}, not 'ok'"
    provider = str(receipt.get("provider") or "").lower()
    if provider not in _GENUINE_CROSS_FAMILY_PROVIDERS:
        return False, f"unrecognized cross-family provider {provider!r}"
    if not verify_reviewer_receipt(project_root, receipt, payload=payload):
        return False, "invalid or missing payload-bound reviewer receipt_hmac"
    host_family = str(state.get("host_family") or UNKNOWN_HOST_FAMILY).lower()
    if provider == host_family and not _is_allowed_provisional(state, receipt):
        return False, f"same-family review: provider {provider!r} equals host_family (run `allow-provisional` to accept)"
    return True, ""


def _check_lit_artifacts(project_root: Path, lit_paths: list[str]) -> list[str]:
    if not lit_paths:
        return ["missing S1_LIT_SCOUT LitCardBatchV1 artifact(s)"]
    issues: list[str] = []
    for path in lit_paths:
        try:
            _load_artifact(project_root, path, "LitCardBatchV1")
        except SchemaValidationError as exc:
            issues.append(f"invalid LitCardBatchV1 ({path}): {exc}")
    return issues


def _check_idea_reviews(project_root: Path, state: dict[str, Any], review_paths: list[str]) -> list[str]:
    if not review_paths:
        return ["missing S1_IDEA_REVIEW IdeaCritiqueV1 artifact(s)"]
    issues: list[str] = []
    has_proceed = False
    for path in review_paths:
        try:
            critique = _load_artifact(project_root, path, "IdeaCritiqueV1")
        except SchemaValidationError as exc:
            issues.append(f"invalid IdeaCritiqueV1 ({path}): {exc}")
            continue
        ok_receipt, receipt_err = _receipt_is_ok(project_root, state, critique)
        if not ok_receipt:
            issues.append(f"{path}: {receipt_err}")
        elif critique["verdict"] in ("proceed", "proceed_with_caution"):
            has_proceed = True
    if not has_proceed:
        issues.append("no idea received a genuine cross-family proceed/proceed_with_caution verdict")
    return issues


def evaluate_g1_idea(project_root: Path, state: dict[str, Any]) -> GateResult:
    """G1: Require valid web-scout lit cards and genuine cross-family proceed critiques."""
    artifacts = state.get("stage_artifacts") or {}
    reasons = _check_lit_artifacts(project_root, list(artifacts.get("S1_LIT_SCOUT") or []))
    reasons.extend(_check_idea_reviews(project_root, state, list(artifacts.get("S1_IDEA_REVIEW") or [])))
    return _fail("G1_BLOCKED", reasons, "re_run_S1_IDEA_REVIEW") if reasons else _ok("G1_PASS", "enter_S2_CODE_PREP")


def evaluate_g2a_pre_gpu(project_root: Path, state: dict[str, Any]) -> GateResult:
    """G2a: Require static pre-GPU audit PASS and bind disk-computed src/ SHA-256 locks."""
    paths = list((state.get("stage_artifacts") or {}).get("S2_PRE_GPU_AUDIT") or [])
    if not paths:
        return _fail("G2A_BLOCKED", ["missing S2_PRE_GPU_AUDIT PreGpuAuditV1 artifact"], "run_S2_PRE_GPU_AUDIT")
    try:
        audit = _load_artifact(project_root, paths[-1], "PreGpuAuditV1")
    except SchemaValidationError as exc:
        return _fail("G2A_BLOCKED", [str(exc)], "re_run_S2_PRE_GPU_AUDIT")

    reasons: list[str] = []
    if audit["verdict"] != "PASS":
        reasons.append(f"pre-GPU audit verdict is {audit['verdict']}")
    if audit["critical_issues"]:
        reasons.append(f"{len(audit['critical_issues'])} critical issue(s) remain")
    if not audit["resume_verified"]:
        reasons.append("checkpoint --resume restore path not verified")
    if not audit["ground_truth_eval_ok"]:
        reasons.append("evaluation harness ground-truth check failed")

    locks = {"code_bundle_sha256": audit["code_bundle_sha256"], "eval_harness_sha256": audit["eval_harness_sha256"]}
    src_dir = project_root / "src"
    if src_dir.is_dir():
        disk_sha = sha256_directory(src_dir, suffixes=CODE_SUFFIXES)
        pre_sha = (state.get("locks") or {}).get("pending_pre_audit_src_sha") or (state.get("active_wave") or {}).get("pre_audit_src_sha")
        if pre_sha and disk_sha != pre_sha:
            reasons.append("src/ drifted during pre-GPU audit (re-run audit)")
        locks["disk_code_bundle_sha256"] = disk_sha
    if reasons:
        return _fail("G2A_BLOCKED", reasons, "fix_S2_CODE_PREP")
    locks["pending_pre_audit_src_sha"] = ""
    updates: dict[str, Any] = {"locks": locks}
    if audit.get("pruned_components"):
        updates["pruned_components"] = list(audit["pruned_components"])
    return _ok("G2A_PASS", "enter_S2_GPU_EXEC", updates=updates)


def _check_disk_code_lock(project_root: Path, state: dict[str, Any]) -> list[str]:
    expected_disk = (state.get("locks") or {}).get("disk_code_bundle_sha256")
    if not expected_disk:
        return []
    actual_disk = sha256_directory(project_root / "src", suffixes=CODE_SUFFIXES)
    return [] if actual_disk == expected_disk else ["on-disk src/ SHA-256 drifted from G2a disk_code_bundle_sha256 lock"]


def _summary_code_issues(path: str, summary: dict[str, Any], locks: dict[str, Any]) -> list[str]:
    issues = [f"{path}: chunk aborted on a code error (code_error_abort)"] if summary["status"] == "code_error_abort" else []
    for lock_key in ("code_bundle_sha256", "eval_harness_sha256"):
        if locks.get(lock_key) and summary[lock_key] != locks[lock_key]:
            issues.append(f"{path}: {lock_key} drift vs G2a lock")
    return issues


def evaluate_g2b_exp_complete(project_root: Path, state: dict[str, Any]) -> GateResult:
    """G2b: Require finite metrics, matched seeds, intact digests; code errors/drift reroute to S2_CODE_PREP."""
    paths = list((state.get("stage_artifacts") or {}).get("S2_GPU_EXEC") or [])
    if not paths:
        return _fail("G2B_BLOCKED", ["missing S2_GPU_EXEC ExpRunSummaryV1 artifact(s)"], "run_S2_GPU_EXEC")
    locks = state.get("locks") or {}
    code_issues = _check_disk_code_lock(project_root, state)
    run_issues: list[str] = []
    seed_sets: list[tuple[int, ...]] = []
    for path in paths:
        try:
            summary = _load_artifact(project_root, path, "ExpRunSummaryV1")
        except SchemaValidationError as exc:
            run_issues.append(f"invalid ExpRunSummaryV1 ({path}): {exc}")
            continue
        code_issues.extend(_summary_code_issues(path, summary, locks))
        if summary["status"] in ("partial", "failed"):
            run_issues.append(f"{path}: chunk status is {summary['status']}")
        seed_sets.append(tuple(sorted(summary["seeds"])))
    if len(set(seed_sets)) > 1:
        run_issues.append(f"mismatched seeds across experiment chunks: {seed_sets}")
    if code_issues:
        return _fail("G2B_BLOCKED", [*code_issues, *run_issues], "fix_S2_CODE_PREP")
    return _fail("G2B_BLOCKED", run_issues, "re_run_S2_GPU_EXEC") if run_issues else _ok("G2B_PASS", "enter_S3_AUTO_REVIEW")


def _evaluate_ablation_metric(metric: dict[str, Any]) -> tuple[bool, str | None]:
    full_val = float(metric["full_mean"])
    abl_val = float(metric["ablated_mean"])
    delta = int(metric["polarity"]) * (full_val - abl_val)
    eps = max(float(metric.get("abs_tol", 1e-5)), float(metric.get("rel_tol", 1e-4)) * max(abs(full_val), abs(abl_val)))
    degraded = delta < -eps
    primary_fail = (
        f"{metric['name']} delta={delta:.6g} <= eps={eps:.6g}"
        if (metric["is_primary"] and delta <= eps and not bool(metric.get("efficiency_tradeoff_ok", False)))
        else None
    )
    return degraded, primary_fail


def _check_single_ablation(entry: dict[str, Any], pruned: set[str]) -> list[str]:
    component = str(entry["component"])
    if entry["disposition"] == "removed_and_rerun":
        return [] if component in pruned else [f"{component}: marked removed_and_rerun but missing from state.pruned_components"]
    metrics = list(entry["metrics"])
    outcomes = [_evaluate_ablation_metric(m) for m in metrics]
    n_degraded = sum(1 for degraded, _ in outcomes if degraded)
    primary_failures = [f"{component}.{msg}" for _, msg in outcomes if msg is not None]
    reasons: list[str] = []
    if n_degraded >= math.ceil(len(metrics) / 2):
        reasons.append(f"{component}: {n_degraded}/{len(metrics)} metrics degraded when kept")
    if primary_failures:
        reasons.append(f"{component}: primary metric non-improving ({', '.join(primary_failures)})")
    return reasons


def evaluate_g3_review_veto(project_root: Path, state: dict[str, Any]) -> GateResult:
    """G3: Enforce score/verdict threshold, genuine cross-family receipt, disk lock, and negative-ablation veto."""
    paths = list((state.get("stage_artifacts") or {}).get("S3_AUTO_REVIEW") or [])
    if not paths:
        return _fail("G3_BLOCKED", ["missing S3_AUTO_REVIEW AutoReviewV1 artifact"], "run_S3_AUTO_REVIEW")
    try:
        review = _load_artifact(project_root, paths[-1], "AutoReviewV1")
    except SchemaValidationError as exc:
        return _fail("G3_BLOCKED", [str(exc)], "re_run_S3_AUTO_REVIEW")

    reasons = _check_disk_code_lock(project_root, state)
    ok_receipt, receipt_err = _receipt_is_ok(project_root, state, review)
    if not ok_receipt:
        reasons.append(receipt_err)
    if float(review["score"]) < 6.0 or review["verdict"] not in ("ready", "almost"):
        reasons.append(f"review below threshold: score={review['score']}, verdict={review['verdict']}")
    pruned = {str(name) for name in (state.get("pruned_components") or [])}
    veto_reasons = [r for ab in review["ablation_audit"] for r in _check_single_ablation(ab, pruned)]
    if veto_reasons:
        return _fail("VETO_NEGATIVE_ABLATION", veto_reasons, "prune_component_and_reenter_S2_CODE_PREP")
    return _fail("G3_BLOCKED", reasons, "address_review_and_reenter_S2_CODE_PREP") if reasons else _ok("G3_PASS", "enter_S3_NARRATIVE")


def _check_pruned_quarantine(lock: dict[str, Any], pruned: list[str]) -> list[str]:
    issues: list[str] = []
    claim_texts = [str(lock.get("core_thesis") or ""), *[str(c) for c in (lock.get("contributions") or [])]]
    combined = "\n".join(claim_texts)
    for comp in pruned:
        if re.search(rf"\b{re.escape(comp)}\b", combined, flags=re.IGNORECASE):
            issues.append(f"pruned component {comp!r} appears in core_thesis/contributions (quarantine to disproven_or_negative_findings)")
    return issues


def evaluate_g4a_thesis_lock(project_root: Path, state: dict[str, Any]) -> GateResult:
    """G4a: Require valid THESIS_LOCK.json, macros/contract files, evidence refs, and pruned quarantine."""
    paths = list((state.get("stage_artifacts") or {}).get("S4_THESIS_LOCK") or [])
    if not paths:
        return _fail("G4A_BLOCKED", ["missing S4_THESIS_LOCK ThesisLockV1 artifact"], "run_S4_THESIS_LOCK")
    try:
        lock = _load_artifact(project_root, paths[-1], "ThesisLockV1")
    except SchemaValidationError as exc:
        return _fail("G4A_BLOCKED", [str(exc)], "re_run_S4_THESIS_LOCK")
    required_paths = [lock["macros_path"], lock["contract_path"], *list(lock.get("evidence_refs") or [])]
    reasons = [
        f"missing or empty locked/referenced file {raw}"
        for raw in required_paths
        if not (resolved := (Path(raw) if Path(raw).is_absolute() else (project_root / raw))).is_file()
        or not resolved.read_text(encoding="utf-8", errors="replace").strip()
    ]
    reasons.extend(_check_pruned_quarantine(lock, [str(c) for c in (state.get("pruned_components") or [])]))
    return _fail("G4A_BLOCKED", reasons, "re_run_S4_THESIS_LOCK") if reasons else _ok("G4A_PASS", "enter_S4_FIGURES")


def evaluate_g4b_figures(project_root: Path, state: dict[str, Any]) -> GateResult:
    """G4b: Verify every figure PDF, generator script, and SHA-256 digest in FigureManifestV1."""
    paths = list((state.get("stage_artifacts") or {}).get("S4_FIGURES") or [])
    if not paths:
        return _fail("G4B_BLOCKED", ["missing S4_FIGURES FigureManifestV1 artifact"], "run_S4_FIGURES")
    try:
        manifest = _load_artifact(project_root, paths[-1], "FigureManifestV1")
    except SchemaValidationError as exc:
        return _fail("G4B_BLOCKED", [str(exc)], "re_run_S4_FIGURES")
    reasons: list[str] = []
    for fig in manifest["figures"]:
        pdf = Path(fig["pdf_path"]) if Path(fig["pdf_path"]).is_absolute() else (project_root / fig["pdf_path"])
        script = Path(fig["script_path"]) if Path(fig["script_path"]).is_absolute() else (project_root / fig["script_path"])
        if not pdf.is_file():
            reasons.append(f"{fig['figure_id']}: missing PDF {fig['pdf_path']}")
        elif sha256_file(pdf) != fig["sha256"]:
            reasons.append(f"{fig['figure_id']}: PDF sha256 mismatch")
        if not script.is_file():
            reasons.append(f"{fig['figure_id']}: missing generator script {fig['script_path']}")
    return _fail("G4B_BLOCKED", reasons, "re_run_S4_FIGURES") if reasons else _ok("G4B_PASS", "enter_S4_SECTIONS_CORE")


def _scan_section_tex_hygiene(sections_dir: Path) -> list[str]:
    if not sections_dir.is_dir():
        return [f"missing sections directory: {sections_dir}"]
    issues: list[str] = []
    for tex_file in sorted(sections_dir.glob("*.tex")):
        for line_no, raw_line in enumerate(tex_file.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            code = _strip_tex_comment(raw_line)
            if _LOCAL_MACRO_RE.search(code):
                issues.append(f"{tex_file.name}:{line_no}: forbidden local macro definition (move to paper/macros.tex)")
            if _MARKER_RE.search(code):
                issues.append(f"{tex_file.name}:{line_no}: unresolved TODO/FIXME/XXX marker")
    return issues


def _check_pdf_freshness(pdf_path: Path, sections_dir: Path) -> list[str]:
    if not pdf_path.is_file() or not sections_dir.is_dir():
        return []
    tex_files = list(sections_dir.glob("*.tex"))
    if not tex_files:
        return []
    newest_tex = max(t.stat().st_mtime for t in tex_files)
    return ["paper/main.pdf is stale relative to paper/sections/*.tex (recompile required)"] if pdf_path.stat().st_mtime < newest_tex else []


def _scan_compile_log(log_path: Path, max_pages: int | None) -> list[str]:
    if not log_path.is_file():
        return []
    text = log_path.read_text(encoding="utf-8", errors="replace")
    issues: list[str] = []
    if _UNDEF_REF_RE.search(text):
        issues.append("main.log reports undefined references")
    if _UNDEF_CITE_RE.search(text):
        issues.append("main.log reports undefined citations")
    if max_pages is not None and (match := _PAGE_COUNT_RE.search(text)) and int(match.group(1)) > max_pages:
        issues.append(f"compiled page count {match.group(1)} exceeds max_pages={max_pages}")
    return issues


def evaluate_g4c_compile(project_root: Path, state: dict[str, Any]) -> GateResult:
    """G4c: Check compiled PDF freshness, local macro ban in sections/*.tex, markers, and log."""
    paper_dir = project_root / "paper"
    pdf_path = paper_dir / "main.pdf"
    sections_dir = paper_dir / "sections"
    reasons = ["missing or empty paper/main.pdf"] if (not pdf_path.is_file() or pdf_path.stat().st_size == 0) else []
    reasons.extend(_check_pdf_freshness(pdf_path, sections_dir))
    reasons.extend(_scan_section_tex_hygiene(sections_dir))
    max_pages = (state.get("locks") or {}).get("max_pages")
    reasons.extend(_scan_compile_log(paper_dir / "main.log", int(max_pages) if max_pages else None))
    return _fail("G4C_BLOCKED", reasons, "fix_tex_and_recompile_S4_COHESION_COMPILE") if reasons else _ok("G4C_PASS", "enter_S5_PARALLEL_AUDITS")


def _resolve_png_path(project_root: Path, raw_path: str) -> Path:
    """Anchor relative paths at project_root (bare filenames fall back to render_cache/), then resolve symlinks."""
    raw = Path(raw_path)
    if raw.is_absolute():
        return raw.resolve()
    candidate = project_root / raw
    if not candidate.is_file() and len(raw.parts) == 1:
        candidate = render_cache_dir(project_root) / raw
    return candidate.resolve()


def _load_manifest_pairs(project_root: Path, current_pdf_sha: str) -> tuple[set[tuple[Path, str]], list[str]]:
    manifest_file = render_manifest_path(project_root)
    if not manifest_file.is_file():
        return set(), [f"missing render manifest {manifest_file.name} (re-run S5 rendering)"]
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return set(), [f"invalid render manifest: {exc}"]
    if not isinstance(manifest, dict) or manifest.get("pdf_sha256") != current_pdf_sha:
        return set(), ["stale render manifest: pdf_sha256 does not match current paper/main.pdf"]
    pages = manifest.get("rendered_pages")
    if not isinstance(pages, list) or len(pages) < 1:
        return set(), ["render manifest lists no rendered pages"]
    if not all(isinstance(p, dict) and isinstance(p.get("png_path"), str) and isinstance(p.get("sha256"), str) for p in pages):
        return set(), ["render manifest has malformed rendered_pages entries"]
    return {(_resolve_png_path(project_root, p["png_path"]), p["sha256"]) for p in pages}, []


def _audited_page_issue(project_root: Path, page: dict[str, Any], resolved: Path) -> str | None:
    if not resolved.is_relative_to(project_root.resolve()):
        return f"rendered PNG outside project root: {page['png_path']}"
    if not resolved.is_file():
        return f"missing rendered PNG {page['png_path']}"
    if sha256_file(resolved) != page["sha256"]:
        return f"rendered PNG sha256 mismatch for {page['png_path']}"
    return None


def _verify_visual_png_digests(project_root: Path, payload: dict[str, Any], current_pdf_sha: str) -> list[str]:
    expected_pairs, issues = _load_manifest_pairs(project_root, current_pdf_sha)
    audited_pairs: set[tuple[Path, str]] = set()
    seen: set[Path] = set()
    for page in payload["rendered_pages"]:
        resolved = _resolve_png_path(project_root, page["png_path"])
        if resolved in seen:
            issues.append(f"duplicate rendered PNG entry: {page['png_path']}")
            continue
        seen.add(resolved)
        issue = _audited_page_issue(project_root, page, resolved)
        if issue is not None:
            issues.append(issue)
        else:
            audited_pairs.add((resolved, page["sha256"]))
    missing = sorted(path.name for path, _ in expected_pairs - audited_pairs)
    if missing:
        issues.append(f"visual audit skipped {len(missing)} rendered page(s): {', '.join(missing)}")
    if payload["blocking_issues"]:
        issues.append(f"visual audit reported {len(payload['blocking_issues'])} blocking issue(s)")
    return issues


def _audit_one_artifact(
    project_root: Path,
    state: dict[str, Any],
    audit_spec: tuple[str, str, str | None],
    current_pdf_sha: str,
) -> tuple[str | None, list[str]]:
    key, schema_name, raw_path = audit_spec
    if not raw_path:
        return None, [f"missing {key} ({schema_name}) artifact"]
    try:
        payload = _load_artifact(project_root, raw_path, schema_name)
    except SchemaValidationError as exc:
        return None, [f"{key}: {exc}"]
    issues: list[str] = []
    if payload["target_sha256"] != current_pdf_sha:
        issues.append(f"{key}: stale target_sha256 (paper/main.pdf changed since audit)")
    if payload["verdict"] in ("FAIL", "BLOCKED", "ERROR"):
        issues.append(f"{key}: blocking verdict {payload['verdict']}")
    if schema_name == "VisualAuditV1":
        issues.extend(_verify_visual_png_digests(project_root, payload, current_pdf_sha))
    if schema_name == "ClaimAuditV1":
        tracked_results = (state.get("artifact_digests") or {}).get("results")
        if (project_root / "results").is_dir() and tracked_results and payload.get("results_sha256") != tracked_results:
            issues.append("claim_audit: stale or missing results_sha256 binding vs results/ digest")
    return payload["verdict"], issues


def evaluate_g5_submission_audits(project_root: Path, state: dict[str, Any]) -> GateResult:
    """G5: Verify fresh SHA-256-matched claim, citation, proof, and 300-DPI vision audits."""
    pdf_path = project_root / "paper" / "main.pdf"
    if not pdf_path.is_file():
        return _fail("G5_BLOCKED", ["missing paper/main.pdf"], "run_S4_COHESION_COMPILE")
    current_pdf_sha = sha256_file(pdf_path)
    required = (
        ("claim_audit", "ClaimAuditV1"),
        ("citation_audit", "CitationAuditV1"),
        ("proof_audit", "ProofAuditV1"),
        ("visual_audit", "VisualAuditV1"),
    )
    audit_paths = dict((state.get("stage_artifacts") or {}).get("S5_PARALLEL_AUDITS_MAP") or {})
    reasons: list[str] = []
    verdicts: dict[str, str] = {}
    for key, schema_name in required:
        verdict, issues = _audit_one_artifact(project_root, state, (key, schema_name, audit_paths.get(key)), current_pdf_sha)
        if verdict is not None:
            verdicts[key] = verdict
        reasons.extend(issues)
    if reasons:
        return _fail("G5_BLOCKED", reasons, "run_S5_AUDIT_FIX")
    monotonic_ok, regressions = check_soundness_monotonicity(state.get("g5_baseline"), verdicts)
    if not monotonic_ok:
        return _fail("SOUNDNESS_REGRESSION", regressions, "rollback_patch_and_restore_previous_round")
    updates = {"g5_baseline": verdicts} if state.get("g5_baseline") is None else {}
    return _ok("G5_PASS", "enter_S6_P_ACCEPT_EVAL", updates=updates)


def evaluate_g6_p_accept(project_root: Path, state: dict[str, Any]) -> GateResult:
    """G6: Evaluate blind-sanitized P_ACCEPT_DEFECTS_r{N}.json and emit history entry update."""
    paths = list((state.get("stage_artifacts") or {}).get("S6_P_ACCEPT_EVAL") or [])
    if not paths:
        return _fail("G6_BLOCKED", ["missing S6_P_ACCEPT_EVAL PAcceptDefectsV1 artifact"], "run_S6_P_ACCEPT_EVAL")
    try:
        defects = _load_artifact(project_root, paths[-1], "PAcceptDefectsV1")
    except SchemaValidationError as exc:
        return _fail("G6_BLOCKED", [str(exc)], "re_run_S6_P_ACCEPT_EVAL")

    max_rounds = int((state.get("locks") or {}).get("p_accept_max_rounds", 2))
    decision = evaluate_p_accept_round(defects, list(state.get("p_accept_history") or []), max_rounds=max_rounds)
    history_entry = {
        "p_accept_entry": {
            "round": decision.round_num,
            "p_accept": decision.p_accept,
            "tier_key": decision.tier_key,
            "decision": decision.decision,
        }
    }
    if decision.decision == "PASS":
        return _ok("G6_PASS", "COMPLETE", updates=history_entry)
    if decision.decision in ("STOP_MAX_ROUNDS", "STOP_STALLED"):
        return GateResult(True, f"G6_{decision.decision}", decision.reasons, "COMPLETE", history_entry)
    if any("class_a_experiment" in reason for reason in decision.reasons):
        return _fail("G6_REVISE_EXPERIMENT", list(decision.reasons), "reenter_S2_CODE_PREP", updates=history_entry)
    return _fail("G6_REVISE_TEXT", list(decision.reasons), "enter_S4_COHESION_COMPILE", updates=history_entry)


GATE_REGISTRY = {
    "g1": evaluate_g1_idea,
    "g2a": evaluate_g2a_pre_gpu,
    "g2b": evaluate_g2b_exp_complete,
    "g3": evaluate_g3_review_veto,
    "g4a": evaluate_g4a_thesis_lock,
    "g4b": evaluate_g4b_figures,
    "g4c": evaluate_g4c_compile,
    "g5": evaluate_g5_submission_audits,
    "g6": evaluate_g6_p_accept,
}


def run_gate(gate_id: str, project_root: Path, state: dict[str, Any]) -> GateResult:
    """Dispatch a deterministic gate check by normalized ID (g1..g6)."""
    handler = GATE_REGISTRY.get(gate_id.strip().lower())
    if handler is None:
        valid = ", ".join(sorted(GATE_REGISTRY.keys()))
        return _fail("UNKNOWN_GATE", [f"unknown gate {gate_id!r}; expected one of {{{valid}}}"], "fix_invocation")
    return handler(project_root, state)
