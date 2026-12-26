"""Blind-sanitized P-Accept report parser, Class A/B/C triage, and stop/monotonicity checks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .schemas import validate_payload
from .state import atomic_write_json


_PEER_ID_RE = re.compile(r"\b(?:ICLR|NeurIPS|ICML|CVPR|ACL|AAAI|OSDI|SOSP|ISCA)\d{4}_[A-Za-z0-9_-]+\b")
_ARXIV_PATH_RE = re.compile(r"https?://\S+|/[^\s\"']*refs_[^\s\"']+")
_PAPER_B_RE = re.compile(r"\bPaper_B\b", re.IGNORECASE)

_EXPERIMENT_KEYWORDS = (
    "missing baseline",
    "missing ablation",
    "single seed",
    "single-seed",
    "multi-seed",
    "error bar",
    "statistical",
    "under-tuned",
    "inactive",
    "identical values",
    "not ablated",
    "not reported",
    "omits real-world",
    "latency",
    "seed count",
)
_SOUNDNESS_KEYWORDS = (
    "contradict",
    "proof",
    "theorem",
    "overstat",
    "overclaim",
    "scope",
    "mismatch",
    "unsupported",
    "suboptimal",
    "drift",
    "leakage",
    "table",
    "caption",
    "formula",
    "eq.",
)
_CLARITY_KEYWORDS = (
    "notation",
    "clarity",
    "readability",
    "typo",
    "figure",
    "formatting",
    "consistency",
    "inconsistenc",
    "omitting loop count",
    "specification",
)
_SUBJECTIVE_NOISE_KEYWORDS = (
    "prefer",
    "taste",
    "stylistic",
    "could be nicer",
    "personal preference",
    "would be prettier",
)
_ACTIONABLE_STATUSES = frozenset({"contradicted", "unsupported", "scope_limited", "verified", "loss"})
_FATAL_IMPACT_LABELS = frozenset({"thesis_fatal", "core_claim_broken"})
_PASSING_TIERS = frozenset({"accept", "strong_accept"})
_PASSING_FATAL_LEVELS = frozenset({"none", "minor"})


@dataclass(frozen=True)
class PAcceptStopDecision:
    """Result of evaluating a P-Accept round against bounded stop rules."""

    decision: str
    reasons: tuple[str, ...]
    p_accept: float
    tier_key: str
    round_num: int


def _collect_peer_strings(report: dict[str, Any]) -> list[str]:
    """Gather peer IDs and titles strictly for redaction before emitting blind defect tickets."""
    forbidden: set[str] = set()
    for pool in (report.get("reference_pool") or [], (report.get("protocol_audit") or {}).get("references") or []):
        if not isinstance(pool, list):
            continue
        for ref in pool:
            if not isinstance(ref, dict):
                continue
            for key in ("paper_id", "title"):
                raw = ref.get(key)
                if isinstance(raw, str) and len(raw.strip()) >= 6:
                    forbidden.add(raw.strip())
    pairwise = report.get("pairwise") or {}
    for key in pairwise.get("anchor_keys") or []:
        if isinstance(key, str) and key.strip():
            forbidden.add(key.strip())
    for detail in pairwise.get("anchor_details") or []:
        if isinstance(detail, dict) and isinstance(detail.get("ref_key"), str) and detail["ref_key"].strip():
            forbidden.add(detail["ref_key"].strip())
    return sorted(forbidden, key=len, reverse=True)


def _sanitize_text(raw: str, forbidden: list[str]) -> str:
    cleaned = _PEER_ID_RE.sub("[PEER_REDACTED]", raw)
    cleaned = _ARXIV_PATH_RE.sub("[PATH_REDACTED]", cleaned)
    cleaned = _PAPER_B_RE.sub("[PEER_PAPER]", cleaned)
    for token in forbidden:
        cleaned = re.sub(re.escape(token), "[PEER_REDACTED]", cleaned, flags=re.IGNORECASE)
    return " ".join(cleaned.split())


def _classify_defect(text: str, status: str = "", impact: str = "") -> str:
    low = text.lower()
    st_low = status.lower()
    if any(kw in low for kw in _EXPERIMENT_KEYWORDS):
        return "class_a_experiment"
    if impact.lower() in _FATAL_IMPACT_LABELS or st_low in _ACTIONABLE_STATUSES or any(kw in low for kw in _SOUNDNESS_KEYWORDS):
        return "class_a_soundness"
    if any(kw in low for kw in _CLARITY_KEYWORDS):
        return "class_b_clarity"
    if any(kw in low for kw in _SUBJECTIVE_NOISE_KEYWORDS):
        return "class_c_dropped"
    return "class_b_clarity"


def _add_ticket(
    tickets: list[dict[str, Any]],
    dropped: list[str],
    raw_ticket: dict[str, Any],
    forbidden: list[str],
) -> None:
    sanitized_desc = _sanitize_text(str(raw_ticket["description"]), forbidden)
    impact = str(raw_ticket.get("impact") or "localized_caveat")
    classification = _classify_defect(sanitized_desc, str(raw_ticket.get("status") or ""), impact)
    if classification == "class_c_dropped":
        dropped.append(str(raw_ticket["ticket_id"]))
        return
    entry: dict[str, Any] = {
        "ticket_id": str(raw_ticket["ticket_id"]),
        "source": str(raw_ticket["source"]),
        "classification": classification,
        "impact": impact,
        "status": str(raw_ticket.get("status") or ""),
        "description": sanitized_desc,
        "evidence_span": _sanitize_text(str(raw_ticket.get("evidence_span") or ""), forbidden),
    }
    if raw_ticket.get("affected_claims"):
        entry["affected_claims"] = [_sanitize_text(str(c), forbidden) for c in raw_ticket["affected_claims"]]
    tickets.append(entry)


def _extract_dossier_defects(
    dossier: dict[str, Any],
    forbidden: list[str],
    tickets: list[dict[str, Any]],
    dropped: list[str],
) -> None:
    for idx, weakness in enumerate(dossier.get("key_weaknesses_and_gaps") or [], start=1):
        if not isinstance(weakness, str) or not weakness.strip():
            continue
        _add_ticket(
            tickets,
            dropped,
            {"ticket_id": f"D_W{idx}", "source": "dossier.key_weaknesses_and_gaps", "description": weakness},
            forbidden,
        )


def _extract_defender_charges(
    pairwise: dict[str, Any],
    forbidden: list[str],
    tickets: list[dict[str, Any]],
    dropped: list[str],
) -> list[str]:
    unresolved_fatal: list[str] = []
    charges = (pairwise.get("defender_by_paper") or {}).get("CAND_main") or []
    for charge in charges:
        if not isinstance(charge, dict):
            continue
        status = str(charge.get("verification_status") or "").strip().lower()
        # Unobservable truncated-appendix notes are not actionable defects.
        if status in {"unobservable", "refuted", "resolved", "dismissed"}:
            continue
        charge_id = str(charge.get("charge_id") or "Q")
        impact = str(charge.get("impact") or "localized_caveat").strip().lower()
        if impact in _FATAL_IMPACT_LABELS:
            unresolved_fatal.append(charge_id)
        _add_ticket(
            tickets,
            dropped,
            {
                "ticket_id": f"PW_{charge_id}",
                "source": "pairwise.defender_by_paper.CAND_main",
                "status": status,
                "impact": impact,
                "description": str(charge.get("resolution_note") or ""),
                "evidence_span": str(charge.get("evidence_span") or ""),
                "affected_claims": list(charge.get("affected_claims") or []),
            },
            forbidden,
        )
    return unresolved_fatal


def _extract_pairwise_losses(
    pairwise: dict[str, Any],
    forbidden: list[str],
    tickets: list[dict[str, Any]],
    dropped: list[str],
) -> None:
    for idx, detail in enumerate(pairwise.get("anchor_details") or [], start=1):
        if not isinstance(detail, dict) or str(detail.get("outcome") or "").strip().lower() != "loss":
            continue
        _add_ticket(
            tickets,
            dropped,
            {
                "ticket_id": f"PW_LOSS_{idx}",
                "source": "pairwise.anchor_details",
                "status": "loss",
                "impact": "localized_caveat",
                "description": str(detail.get("verdict_reason") or ""),
            },
            forbidden,
        )


def _assemble_defects_payload(report: dict[str, Any], round_num: int) -> dict[str, Any]:
    calibration = report.get("calibration") or {}
    positioning = calibration.get("positioning") or {}
    dossier = report.get("dossier") or {}
    pairwise = report.get("pairwise") or {}
    forbidden = _collect_peer_strings(report)
    tickets: list[dict[str, Any]] = []
    dropped: list[str] = []
    _extract_dossier_defects(dossier, forbidden, tickets, dropped)
    unresolved_fatal = _extract_defender_charges(pairwise, forbidden, tickets, dropped)
    _extract_pairwise_losses(pairwise, forbidden, tickets, dropped)
    return {
        "schema": "PAcceptDefectsV1",
        "round": int(round_num),
        "p_accept": float(calibration.get("p_accept", 0.0)),
        "tier_key": str(positioning.get("tier_key") or "unknown"),
        "tier_label": str(positioning.get("label") or ""),
        "fatal_flaw_severity": str(dossier.get("fatal_flaw_severity") or "unknown").lower(),
        "fatal_flaw_reason": _sanitize_text(str(dossier.get("fatal_flaw_reason") or ""), forbidden),
        "unresolved_fatal_charges": unresolved_fatal,
        "defects": tickets,
        "dropped_class_c_count": len(dropped),
        "blind_sanitized": True,
    }


def parse_p_accept_report(
    report_path: Path,
    round_num: int,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Parse p_accept_report.json into blind-sanitized P_ACCEPT_DEFECTS_r{N}.json."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    defects_payload = _assemble_defects_payload(report, round_num)
    validate_payload("PAcceptDefectsV1", defects_payload)
    if output_path is not None:
        atomic_write_json(output_path, defects_payload)
    return defects_payload


def _classify_revise_reasons(tickets: list[dict[str, Any]], unresolved_fatal: list[str]) -> tuple[str, ...]:
    reasons: list[str] = []
    if any(t.get("classification") == "class_a_experiment" for t in tickets):
        reasons.append("class_a_experiment_requires_s2_s3")
    if unresolved_fatal:
        reasons.append(f"unresolved_fatal_charges:{','.join(unresolved_fatal)}")
    return tuple(reasons) if reasons else ("actionable_class_a_or_b_defects",)


def evaluate_p_accept_round(
    defects_payload: dict[str, Any],
    history: list[dict[str, Any]],
    max_rounds: int = 2,
) -> PAcceptStopDecision:
    """Apply bounded stop rules without exposing raw scores as optimization targets."""
    round_num = int(defects_payload["round"])
    p_accept = float(defects_payload["p_accept"])
    tier_key = str(defects_payload["tier_key"])
    fatal_sev = str(defects_payload["fatal_flaw_severity"]).lower()
    unresolved_fatal = list(defects_payload.get("unresolved_fatal_charges") or [])
    tickets = list(defects_payload.get("defects") or [])

    if tier_key in _PASSING_TIERS and fatal_sev in _PASSING_FATAL_LEVELS and not unresolved_fatal:
        return PAcceptStopDecision("PASS", ("accept_tier_and_clean_soundness",), p_accept, tier_key, round_num)
    if round_num >= max_rounds:
        return PAcceptStopDecision("STOP_MAX_ROUNDS", (f"reached max_rounds={max_rounds}",), p_accept, tier_key, round_num)
    if history and not unresolved_fatal and (p_accept - float(history[-1].get("p_accept", 0.0))) <= 0.02:
        delta = p_accept - float(history[-1].get("p_accept", 0.0))
        return PAcceptStopDecision(
            "STOP_STALLED",
            (f"delta_p_accept={delta:.4f} <= 0.02 with zero unresolved fatal charges",),
            p_accept,
            tier_key,
            round_num,
        )
    if not tickets and not unresolved_fatal:
        return PAcceptStopDecision("STOP_STALLED", ("no actionable Class A/B defects remaining",), p_accept, tier_key, round_num)
    return PAcceptStopDecision("REVISE", _classify_revise_reasons(tickets, unresolved_fatal), p_accept, tier_key, round_num)


def check_soundness_monotonicity(
    previous_g5: dict[str, Any] | None,
    current_g5: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Reject round r > 1 if any G5 audit verdict regressed vs. the baseline round."""
    if not previous_g5:
        return True, []
    severity_rank = {"PASS": 0, "NOT_APPLICABLE": 0, "WARN": 1, "FAIL": 2, "BLOCKED": 2, "ERROR": 2}
    regressions: list[str] = []
    for audit_name, prev_verdict in previous_g5.items():
        curr_verdict = str(current_g5.get(audit_name, "MISSING"))
        if curr_verdict == "MISSING":
            regressions.append(f"{audit_name}: MISSING (was {prev_verdict})")
            continue
        if severity_rank.get(curr_verdict, 2) > severity_rank.get(str(prev_verdict), 2):
            regressions.append(f"{audit_name}: regressed {prev_verdict} -> {curr_verdict}")
    return (len(regressions) == 0), regressions
