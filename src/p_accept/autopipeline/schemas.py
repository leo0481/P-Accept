"""Strict JSON schemas and deterministic validators for pipeline wave artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable


class SchemaValidationError(ValueError):
    """Raised when a serialized wave artifact violates its declared schema."""


MIN_PAGE_SUMMARY_CHARS = 15

_RECEIPT_NOTE = "Do NOT emit `reviewer_receipt`; the runtime attaches a payload-bound HMAC-signed receipt."

CROSS_FAMILY_JSON_TEMPLATES: dict[str, str] = {
    "IdeaCritiqueV1": (
        'Return EXACTLY this IdeaCritiqueV1 JSON shape: {"idea_id": "<string>", '
        '"verdict": "proceed|proceed_with_caution|abandon", "score": <number 1-10>, '
        f'"rationale": "<non-empty string>"}}. {_RECEIPT_NOTE}'
    ),
    "AutoReviewV1": (
        'Return EXACTLY this AutoReviewV1 JSON shape: {"score": <number 1-10>, '
        '"verdict": "ready|almost|not ready", "weaknesses": ["<string>"], '
        '"ablation_audit": [{"component": "<string>", "disposition": "kept|removed_and_rerun|pending_removal", '
        '"metrics": [{"name": "<string>", "polarity": 1|-1, "is_primary": true|false, '
        f'"full_mean": <number>, "ablated_mean": <number>}}]}}]}}. {_RECEIPT_NOTE}'
    ),
}


def _require_dict(payload: Any, context: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise SchemaValidationError(f"{context}: expected JSON object")
    return payload


def _require_str(mapping: dict[str, Any], key: str, context: str, allow_empty: bool = False) -> str:
    if key not in mapping or not isinstance(mapping[key], str):
        raise SchemaValidationError(f"{context}.{key}: expected string")
    text = mapping[key]
    if not allow_empty and not text.strip():
        raise SchemaValidationError(f"{context}.{key}: must be non-empty")
    return text


def _require_list(mapping: dict[str, Any], key: str, context: str, min_items: int = 0) -> list[Any]:
    if key not in mapping or not isinstance(mapping[key], list):
        raise SchemaValidationError(f"{context}.{key}: expected list")
    items = mapping[key]
    if len(items) < min_items:
        raise SchemaValidationError(f"{context}.{key}: expected >= {min_items} item(s)")
    return items


def _require_bool(mapping: dict[str, Any], key: str, context: str) -> bool:
    if key not in mapping or not isinstance(mapping[key], bool):
        raise SchemaValidationError(f"{context}.{key}: expected boolean")
    return mapping[key]


def _require_finite_num(mapping: dict[str, Any], key: str, context: str) -> float:
    raw = mapping.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        raise SchemaValidationError(f"{context}.{key}: expected finite number")
    return float(raw)


def _require_enum(mapping: dict[str, Any], key: str, allowed: frozenset[str], context: str) -> str:
    val = _require_str(mapping, key, context)
    if val not in allowed:
        choices = ", ".join(sorted(allowed))
        raise SchemaValidationError(f"{context}.{key}: {val!r} not in {{{choices}}}")
    return val


def _require_receipt(mapping: dict[str, Any], context: str) -> None:
    receipt = _require_dict(mapping.get("reviewer_receipt"), f"{context}.reviewer_receipt")
    _require_str(receipt, "model", f"{context}.reviewer_receipt")
    _require_str(receipt, "provider", f"{context}.reviewer_receipt")
    _require_enum(receipt, "status", frozenset({"ok", "timeout", "unavailable", "error"}), f"{context}.reviewer_receipt")
    _require_str(receipt, "receipt_id", f"{context}.reviewer_receipt")


def _validate_lit_card_batch(payload: dict[str, Any]) -> None:
    _require_str(payload, "lens", "LitCardBatchV1")
    cards = _require_list(payload, "cards", "LitCardBatchV1", min_items=1)
    for idx, card in enumerate(cards):
        ctx = f"LitCardBatchV1.cards[{idx}]"
        entry = _require_dict(card, ctx)
        _require_str(entry, "title", ctx)
        _require_str(entry, "source_url", ctx)
        _require_str(entry, "year", ctx)
        _require_str(entry, "key_finding", ctx)


def _validate_idea_critique(payload: dict[str, Any]) -> None:
    _require_str(payload, "idea_id", "IdeaCritiqueV1")
    _require_enum(
        payload,
        "verdict",
        frozenset({"proceed", "proceed_with_caution", "abandon", "unavailable"}),
        "IdeaCritiqueV1",
    )
    _require_finite_num(payload, "score", "IdeaCritiqueV1")
    _require_str(payload, "rationale", "IdeaCritiqueV1")
    _require_receipt(payload, "IdeaCritiqueV1")


def _validate_pre_gpu_audit(payload: dict[str, Any]) -> None:
    _require_enum(payload, "verdict", frozenset({"PASS", "FAIL", "BLOCKED"}), "PreGpuAuditV1")
    _require_list(payload, "critical_issues", "PreGpuAuditV1")
    _require_bool(payload, "resume_verified", "PreGpuAuditV1")
    _require_bool(payload, "ground_truth_eval_ok", "PreGpuAuditV1")
    _require_str(payload, "code_bundle_sha256", "PreGpuAuditV1")
    _require_str(payload, "eval_harness_sha256", "PreGpuAuditV1")
    if "pruned_components" in payload:
        comps = _require_list(payload, "pruned_components", "PreGpuAuditV1")
        for idx, comp in enumerate(comps):
            if not isinstance(comp, str) or not comp.strip():
                raise SchemaValidationError(f"PreGpuAuditV1.pruned_components[{idx}]: expected non-empty string")


def _validate_exp_run_summary(payload: dict[str, Any]) -> None:
    _require_str(payload, "chunk_id", "ExpRunSummaryV1")
    status = _require_enum(
        payload, "status", frozenset({"completed", "partial", "failed", "code_error_abort"}), "ExpRunSummaryV1"
    )
    seeds = _require_list(payload, "seeds", "ExpRunSummaryV1", min_items=1)
    for idx, seed in enumerate(seeds):
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise SchemaValidationError(f"ExpRunSummaryV1.seeds[{idx}]: expected int")
    metrics = _require_dict(payload.get("metrics"), "ExpRunSummaryV1.metrics")
    # A run that crashed on a code traceback has no metrics; demanding them would force fabricated numbers.
    if not metrics and status != "code_error_abort":
        raise SchemaValidationError("ExpRunSummaryV1.metrics: must not be empty")
    for metric_name, val in metrics.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise SchemaValidationError(f"ExpRunSummaryV1.metrics.{metric_name}: expected finite number")
    _require_list(payload, "checkpoint_paths", "ExpRunSummaryV1")
    _require_str(payload, "code_bundle_sha256", "ExpRunSummaryV1")
    _require_str(payload, "eval_harness_sha256", "ExpRunSummaryV1")


def _validate_ablation_entry(entry: Any, idx: int) -> None:
    ctx = f"AutoReviewV1.ablation_audit[{idx}]"
    item_map = _require_dict(entry, ctx)
    _require_str(item_map, "component", ctx)
    _require_enum(item_map, "disposition", frozenset({"kept", "removed_and_rerun", "pending_removal"}), ctx)
    metrics = _require_list(item_map, "metrics", ctx, min_items=1)
    primary_count = 0
    for m_idx, metric_raw in enumerate(metrics):
        m_ctx = f"{ctx}.metrics[{m_idx}]"
        metric = _require_dict(metric_raw, m_ctx)
        _require_str(metric, "name", m_ctx)
        polarity = metric.get("polarity")
        if isinstance(polarity, bool) or not isinstance(polarity, int) or polarity not in (1, -1):
            raise SchemaValidationError(f"{m_ctx}.polarity: must be int 1 or -1")
        if _require_bool(metric, "is_primary", m_ctx):
            primary_count += 1
        _require_finite_num(metric, "full_mean", m_ctx)
        _require_finite_num(metric, "ablated_mean", m_ctx)
    if primary_count == 0:
        raise SchemaValidationError(f"{ctx}.metrics: at least one metric must set is_primary=true")


def _validate_auto_review(payload: dict[str, Any]) -> None:
    score = _require_finite_num(payload, "score", "AutoReviewV1")
    if not (1.0 <= score <= 10.0):
        raise SchemaValidationError("AutoReviewV1.score: must be within [1, 10]")
    _require_enum(payload, "verdict", frozenset({"ready", "almost", "not ready", "unavailable"}), "AutoReviewV1")
    ablations = _require_list(payload, "ablation_audit", "AutoReviewV1")
    for idx, entry in enumerate(ablations):
        _validate_ablation_entry(entry, idx)
    _require_list(payload, "weaknesses", "AutoReviewV1")
    _require_receipt(payload, "AutoReviewV1")


def _validate_thesis_lock(payload: dict[str, Any]) -> None:
    _require_str(payload, "title", "ThesisLockV1")
    _require_str(payload, "core_thesis", "ThesisLockV1")
    _require_list(payload, "contributions", "ThesisLockV1", min_items=1)
    _require_list(payload, "section_order", "ThesisLockV1", min_items=1)
    _require_str(payload, "macros_path", "ThesisLockV1")
    _require_str(payload, "contract_path", "ThesisLockV1")
    if "evidence_refs" in payload:
        refs = _require_list(payload, "evidence_refs", "ThesisLockV1")
        for idx, ref in enumerate(refs):
            if not isinstance(ref, str) or not ref.strip():
                raise SchemaValidationError(f"ThesisLockV1.evidence_refs[{idx}]: expected non-empty string")


def _validate_figure_manifest(payload: dict[str, Any]) -> None:
    figs = _require_list(payload, "figures", "FigureManifestV1", min_items=1)
    for idx, fig_raw in enumerate(figs):
        ctx = f"FigureManifestV1.figures[{idx}]"
        fig = _require_dict(fig_raw, ctx)
        _require_str(fig, "figure_id", ctx)
        _require_str(fig, "pdf_path", ctx)
        _require_str(fig, "script_path", ctx)
        _require_str(fig, "sha256", ctx)
        _require_str(fig, "caption", ctx)


def _validate_section_interface(payload: dict[str, Any]) -> None:
    _require_str(payload, "section_id", "SectionInterfaceV1")
    _require_str(payload, "tex_path", "SectionInterfaceV1")
    _require_list(payload, "labels_defined", "SectionInterfaceV1")
    _require_list(payload, "citations_used", "SectionInterfaceV1")
    _require_list(payload, "key_claims", "SectionInterfaceV1")


def _validate_base_audit(payload: dict[str, Any], schema_name: str) -> None:
    _require_enum(
        payload,
        "verdict",
        frozenset({"PASS", "WARN", "FAIL", "BLOCKED", "NOT_APPLICABLE", "ERROR"}),
        schema_name,
    )
    _require_list(payload, "issues", schema_name)
    _require_str(payload, "target_sha256", schema_name)


def _validate_claim_audit(payload: dict[str, Any]) -> None:
    _validate_base_audit(payload, "ClaimAuditV1")
    if "results_sha256" in payload:
        _require_str(payload, "results_sha256", "ClaimAuditV1")


def _validate_visual_audit(payload: dict[str, Any]) -> None:
    _validate_base_audit(payload, "VisualAuditV1")
    dpi = _require_finite_num(payload, "dpi", "VisualAuditV1")
    if dpi < 300:
        raise SchemaValidationError("VisualAuditV1.dpi: must be >= 300")
    pages = _require_list(payload, "rendered_pages", "VisualAuditV1", min_items=1)
    for idx, page_raw in enumerate(pages):
        ctx = f"VisualAuditV1.rendered_pages[{idx}]"
        page = _require_dict(page_raw, ctx)
        _require_str(page, "png_path", ctx)
        _require_str(page, "sha256", ctx)
        if len(_require_str(page, "page_summary", ctx).strip()) < MIN_PAGE_SUMMARY_CHARS:
            raise SchemaValidationError(f"{ctx}.page_summary: expected >= {MIN_PAGE_SUMMARY_CHARS} chars of per-page observation")
    _require_list(payload, "blocking_issues", "VisualAuditV1")


def _validate_p_accept_defects(payload: dict[str, Any]) -> None:
    round_num = payload.get("round")
    if isinstance(round_num, bool) or not isinstance(round_num, int) or round_num < 1:
        raise SchemaValidationError("PAcceptDefectsV1.round: expected positive int")
    _require_finite_num(payload, "p_accept", "PAcceptDefectsV1")
    _require_str(payload, "tier_key", "PAcceptDefectsV1")
    _require_str(payload, "fatal_flaw_severity", "PAcceptDefectsV1")
    tickets = _require_list(payload, "defects", "PAcceptDefectsV1")
    allowed_classes = frozenset({"class_a_experiment", "class_a_soundness", "class_b_clarity"})
    for idx, raw_ticket in enumerate(tickets):
        ctx = f"PAcceptDefectsV1.defects[{idx}]"
        ticket = _require_dict(raw_ticket, ctx)
        _require_str(ticket, "ticket_id", ctx)
        _require_enum(ticket, "classification", allowed_classes, ctx)
        _require_str(ticket, "description", ctx)
    dropped = payload.get("dropped_class_c_count")
    if isinstance(dropped, bool) or not isinstance(dropped, int) or dropped < 0:
        raise SchemaValidationError("PAcceptDefectsV1.dropped_class_c_count: expected non-negative int")


_VALIDATORS: dict[str, Callable[[dict[str, Any]], None]] = {
    "LitCardBatchV1": _validate_lit_card_batch,
    "IdeaCritiqueV1": _validate_idea_critique,
    "PreGpuAuditV1": _validate_pre_gpu_audit,
    "ExpRunSummaryV1": _validate_exp_run_summary,
    "AutoReviewV1": _validate_auto_review,
    "ThesisLockV1": _validate_thesis_lock,
    "FigureManifestV1": _validate_figure_manifest,
    "SectionInterfaceV1": _validate_section_interface,
    "ClaimAuditV1": _validate_claim_audit,
    "CitationAuditV1": lambda p: _validate_base_audit(p, "CitationAuditV1"),
    "ProofAuditV1": lambda p: _validate_base_audit(p, "ProofAuditV1"),
    "VisualAuditV1": _validate_visual_audit,
    "PAcceptDefectsV1": _validate_p_accept_defects,
}

SCHEMA_NAMES: frozenset[str] = frozenset(_VALIDATORS.keys())


def validate_payload(schema_name: str, payload: Any) -> dict[str, Any]:
    """Validate an already-parsed JSON object against a named pipeline schema."""
    validator = _VALIDATORS.get(schema_name)
    if validator is None:
        raise SchemaValidationError(f"Unknown schema name: {schema_name!r}")
    mapping = _require_dict(payload, schema_name)
    validator(mapping)
    return mapping


def validate_json_file(path: Path, schema_name: str) -> dict[str, Any]:
    """Load a JSON file from disk and validate it strictly against schema_name."""
    if not path.is_file():
        raise SchemaValidationError(f"Artifact file missing: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SchemaValidationError(f"Cannot read artifact {path}: {exc}") from exc
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Malformed JSON in {path}: {exc}") from exc
    return validate_payload(schema_name, parsed)
