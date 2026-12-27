"""Table-driven stage DAG, read-only Role-to-Skill resolver, and signed wave packet builder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .schemas import CROSS_FAMILY_JSON_TEMPLATES
from .state import (
    RENDER_CACHE_DIRNAME,
    atomic_write_json,
    pipeline_dir,
    sha256_file,
    sign_wave,
    wave_task_binding,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
REPO_SKILLS_ROOT = REPO_ROOT / ".agents" / "skills"
GLOBAL_SKILLS_ROOT = Path.home() / ".agents" / "skills"
ARIS_SUBSKILLS_ROOT = GLOBAL_SKILLS_ROOT / "research-pipeline" / "sub-skills"


@dataclass(frozen=True)
class StageSpec:
    """Declarative configuration for one stage in the research pipeline DAG."""

    stage_id: str
    role: str
    schema: str | None
    gate_after: str | None
    next_stage: str | None
    default_task_ids: tuple[str, ...]
    input_allowlist: tuple[str, ...]


@dataclass(frozen=True)
class TaskPromptSpec:
    """Per-task prompt context ensuring narrowed allowlists and schemas stay accurate."""

    stage_id: str
    task_id: str
    role: str
    schema: str | None
    skill_paths: tuple[str, ...]
    reference_skill_paths: tuple[str, ...]
    allowlist: tuple[str, ...]
    metadata_lines: tuple[str, ...]


STAGE_ORDER: tuple[str, ...] = (
    "S1_LIT_SCOUT",
    "S1_IDEA_SYNTH",
    "S1_IDEA_REVIEW",
    "S2_CODE_PREP",
    "S2_PRE_GPU_AUDIT",
    "S2_GPU_EXEC",
    "S3_AUTO_REVIEW",
    "S3_NARRATIVE",
    "S4_THESIS_LOCK",
    "S4_FIGURES",
    "S4_SECTIONS_CORE",
    "S4_SECTIONS_FRAMING",
    "S4_COHESION_COMPILE",
    "S5_PARALLEL_AUDITS",
    "S6_P_ACCEPT_EVAL",
)

STAGE_SPECS: dict[str, StageSpec] = {
    "S1_LIT_SCOUT": StageSpec(
        "S1_LIT_SCOUT",
        "lit-scout",
        "LitCardBatchV1",
        None,
        "S1_IDEA_SYNTH",
        ("scout_foundations", "scout_sota", "scout_failures", "scout_benchmarks"),
        ("RESEARCH_BRIEF.md",),
    ),
    "S1_IDEA_SYNTH": StageSpec(
        "S1_IDEA_SYNTH",
        "idea-architect",
        None,
        None,
        "S1_IDEA_REVIEW",
        ("idea_synth",),
        ("idea-stage/", "RESEARCH_BRIEF.md"),
    ),
    "S1_IDEA_REVIEW": StageSpec(
        "S1_IDEA_REVIEW",
        "idea-reviewer",
        "IdeaCritiqueV1",
        "g1",
        "S2_CODE_PREP",
        ("idea_review_1",),
        ("idea-stage/IDEA_REPORT.md", "refine-logs/FINAL_PROPOSAL.md"),
    ),
    "S2_CODE_PREP": StageSpec(
        "S2_CODE_PREP",
        "code-implementer",
        None,
        None,
        "S2_PRE_GPU_AUDIT",
        ("code_prep",),
        ("refine-logs/EXPERIMENT_PLAN.md", "refine-logs/FINAL_PROPOSAL.md", "src/"),
    ),
    "S2_PRE_GPU_AUDIT": StageSpec(
        "S2_PRE_GPU_AUDIT",
        "pre-gpu-auditor",
        "PreGpuAuditV1",
        "g2a",
        "S2_GPU_EXEC",
        ("pre_gpu_audit",),
        ("src/", "refine-logs/EXPERIMENT_PLAN.md"),
    ),
    "S2_GPU_EXEC": StageSpec(
        "S2_GPU_EXEC",
        "gpu-runner",
        "ExpRunSummaryV1",
        "g2b",
        "S3_AUTO_REVIEW",
        ("gpu_chunk_1",),
        ("src/", "refine-logs/EXPERIMENT_PLAN.md", "results/"),
    ),
    "S3_AUTO_REVIEW": StageSpec(
        "S3_AUTO_REVIEW",
        "post-exp-reviewer",
        "AutoReviewV1",
        "g3",
        "S3_NARRATIVE",
        ("post_exp_review",),
        ("src/", "results/"),
    ),
    "S3_NARRATIVE": StageSpec(
        "S3_NARRATIVE",
        "thesis-architect",
        None,
        None,
        "S4_THESIS_LOCK",
        ("narrative_synth",),
        ("results/", "review-stage/AUTO_REVIEW.md", "idea-stage/IDEA_REPORT.md"),
    ),
    "S4_THESIS_LOCK": StageSpec(
        "S4_THESIS_LOCK",
        "thesis-architect",
        "ThesisLockV1",
        "g4a",
        "S4_FIGURES",
        ("thesis_lock",),
        ("NARRATIVE_REPORT.md", "results/"),
    ),
    "S4_FIGURES": StageSpec(
        "S4_FIGURES",
        "figure-designer",
        "FigureManifestV1",
        "g4b",
        "S4_SECTIONS_CORE",
        ("figures_main",),
        ("THESIS_LOCK.json", "results/"),
    ),
    "S4_SECTIONS_CORE": StageSpec(
        "S4_SECTIONS_CORE",
        "section-writer-core",
        "SectionInterfaceV1",
        None,
        "S4_SECTIONS_FRAMING",
        ("sec_method", "sec_experiments", "sec_related_work", "sec_appendix"),
        ("THESIS_LOCK.json", "paper/macros.tex", "figure_manifest.json", "results/"),
    ),
    "S4_SECTIONS_FRAMING": StageSpec(
        "S4_SECTIONS_FRAMING",
        "section-writer-framing",
        "SectionInterfaceV1",
        None,
        "S4_COHESION_COMPILE",
        ("sec_intro", "sec_abstract_conclusion"),
        ("THESIS_LOCK.json", "paper/macros.tex", "paper/sections/*.interface.json"),
    ),
    "S4_COHESION_COMPILE": StageSpec(
        "S4_COHESION_COMPILE",
        "cohesion-compiler",
        None,
        "g4c",
        "S5_PARALLEL_AUDITS",
        ("cohesion_compile",),
        ("THESIS_LOCK.json", "paper/"),
    ),
    "S5_PARALLEL_AUDITS": StageSpec(
        "S5_PARALLEL_AUDITS",
        "claim-auditor",
        None,
        "g5",
        "S6_P_ACCEPT_EVAL",
        ("claim_audit", "citation_audit", "proof_audit", "visual_audit"),
        ("paper/main.pdf", "paper/", "results/"),
    ),
    "S6_P_ACCEPT_EVAL": StageSpec(
        "S6_P_ACCEPT_EVAL",
        "p-accept-reviser",
        "PAcceptDefectsV1",
        "g6",
        None,
        ("p_accept_eval",),
        ("paper/main.pdf",),
    ),
}

_AUDIT_TASK_META: dict[str, tuple[str, str]] = {
    "claim_audit": ("claim-auditor", "ClaimAuditV1"),
    "citation_audit": ("citation-auditor", "CitationAuditV1"),
    "proof_audit": ("proof-checker", "ProofAuditV1"),
    "visual_audit": ("visual-pdf-auditor", "VisualAuditV1"),
}

_HARD_MACRO_BAN = (
    "Hard Macro Ban (G4c): NEVER define local "
    "\\newcommand/\\renewcommand/\\providecommand/\\def/\\edef/\\gdef/\\xdef/\\let "
    "in paper/sections/*.tex; put shared macros in paper/macros.tex."
)

STAGE_CONTRACTS: dict[str, tuple[str, ...]] = {
    "S1_LIT_SCOUT": (
        "Dispatch 4 parallel web-capable `self` subagents (`web_search=true`).",
        "NEVER fall back to offline `research` agents when literature search requires the web.",
    ),
    "S1_IDEA_REVIEW": (
        "1-idea-per-chunk cross-family Codex CLI: "
        "`codex exec -m gpt-6.3-astra -c model_reasoning_effort=\"high\" "
        "--sandbox read-only --skip-git-repo-check --ephemeral -`.",
        "Require <=250-word JSON, 90s timeout, max 1 `medium` retry, signed `reviewer_receipt`; timeout != PASS.",
        CROSS_FAMILY_JSON_TEMPLATES["IdeaCritiqueV1"],
    ),
    "S2_PRE_GPU_AUDIT": (
        "Zero-context pre-GPU audit: lock on-disk `disk_code_bundle_sha256`, "
        "`resume_verified=true`, and `ground_truth_eval_ok=true` before GPU spend.",
    ),
    "S2_GPU_EXEC": (
        "Colab/remote GPU preemption contract: run <= 8-10 min chunks with `--resume` "
        "restoring model/optimizer/scheduler/RNG state.",
        "Atomically flush per-model JSON after each run and download immediately to `results/`.",
        "NEVER edit `src/` (read-only for gpu-runner). On a code traceback or runtime crash, stop and emit "
        "ExpRunSummaryV1 with `\"status\": \"code_error_abort\"` so G2b reroutes the fix to `S2_CODE_PREP`.",
    ),
    "S3_AUTO_REVIEW": (
        "Prose-blind fresh cross-family reviewer: read ONLY raw `results/` and `src/`.",
        "G3 Quantitative Negative-Ablation Veto: `n_degraded >= ceil(M/2)` or primary non-improving -> "
        "`VETO_NEGATIVE_ABLATION` (prose CANNOT override -> `p-accept autopipeline prune-component` + rerun matched seeds).",
        CROSS_FAMILY_JSON_TEMPLATES["AutoReviewV1"],
    ),
    "S4_THESIS_LOCK": (
        "Freeze `THESIS_LOCK.json` (pruned components quarantined out of `core_thesis`/`contributions`, "
        "`evidence_refs` verified) + `paper/macros.tex` + `PAPER_ACCEPTANCE_CONTRACT.md` BEFORE figures/writing.",
    ),
    "S4_SECTIONS_CORE": (
        "Chunked section contract (core): read ONLY `THESIS_LOCK.json`, `paper/macros.tex`, "
        "`figure_manifest.json`, and `results/`.",
        _HARD_MACRO_BAN,
    ),
    "S4_SECTIONS_FRAMING": (
        "Chunked section contract (framing): read ONLY `THESIS_LOCK.json`, `paper/macros.tex`, "
        "and `paper/sections/*.interface.json`.",
        _HARD_MACRO_BAN,
    ),
    "S4_COHESION_COMPILE": (
        _HARD_MACRO_BAN,
        "Ensure `paper/main.pdf` is recompiled fresh after every section edit with zero undefined refs/citations.",
    ),
    "S6_P_ACCEPT_EVAL": (
        "Run blind P-Accept v4.2 evaluation and sanitize via `parse-p-accept` (zero peer IDs/titles/URLs leaked).",
        "Apply Class A/B/C triage, bounded <=2 revision rounds, G5 soundness monotonicity, and peak snapshot rollback.",
    ),
}

TASK_CONTRACTS: dict[str, tuple[str, ...]] = {
    "visual_audit": (
        "Read ONLY 300-DPI PNGs in `.aris/pipeline/render_cache/`; open and inspect EVERY page PNG.",
        "For each page emit `png_path`, the `sha256` you compute from the PNG bytes, and a concrete "
        "`page_summary` (>= 15 chars) of what that page visually shows; skipped or duplicated pages fail G5.",
        "Copy the provided `target_sha256` verbatim; send 0 raw images to the orchestrator; NO raw `paper/main.pdf` shortcut.",
    ),
    "claim_audit": (
        "Bind BOTH `target_sha256` (matching `paper/main.pdf`) and `results_sha256` (matching `results/`).",
    ),
}

_LOCAL = {"web_search": False, "vision": False, "bash": False, "cross_family": False}

# Only mechanical high-volume roles run on "flash"; coding, synthesis, writing, and every G5 auditor inherit.
ROLE_BINDINGS: dict[str, dict[str, Any]] = {
    "lit-scout": {
        "skills": ("deep-research",),
        "reference_skills": ("arxiv", "semantic-scholar", "openalex"),
        "model_tier": "flash",
        "capabilities": {**_LOCAL, "web_search": True},
    },
    "idea-architect": {
        "skills": ("idea-creator", "experiment-plan"),
        "reference_skills": ("research-refine",),
        "model_tier": "inherit",
        "capabilities": dict(_LOCAL),
    },
    "idea-reviewer": {
        "skills": ("novelty-check",),
        "reference_skills": (),
        "model_tier": "inherit",
        "capabilities": {**_LOCAL, "cross_family": True},
    },
    "code-implementer": {
        "skills": ("experiment-bridge", "clean-code-guard"),
        "reference_skills": (),
        "model_tier": "inherit",
        "capabilities": {**_LOCAL, "bash": True},
    },
    "pre-gpu-auditor": {
        "skills": ("experiment-audit", "clean-code-guard"),
        "reference_skills": (),
        "model_tier": "inherit",
        "capabilities": dict(_LOCAL),
    },
    "gpu-runner": {
        "skills": ("colab-operator", "ssh-win-lab"),
        "reference_skills": ("experiment-bridge",),
        "model_tier": "flash",
        "capabilities": {**_LOCAL, "bash": True},
    },
    "post-exp-reviewer": {
        "skills": ("result-to-claim",),
        "reference_skills": ("auto-review-loop",),
        "model_tier": "inherit",
        "capabilities": {**_LOCAL, "cross_family": True},
    },
    "thesis-architect": {
        "skills": ("tech-paper-template", "anti-defensive-writing"),
        "reference_skills": ("paper-plan", "bestpaper-writing"),
        "model_tier": "inherit",
        "capabilities": dict(_LOCAL),
    },
    "figure-designer": {
        "skills": ("figure-designer", "scientific-visualization"),
        "reference_skills": ("paper-figure", "figgenie-paper-diagram"),
        "model_tier": "inherit",
        "capabilities": {**_LOCAL, "bash": True},
    },
    "section-writer-core": {
        "skills": ("paper-writer",),
        "reference_skills": ("proof-writer",),
        "model_tier": "inherit",
        "capabilities": dict(_LOCAL),
    },
    "section-writer-framing": {
        "skills": ("intro-drafter", "anti-defensive-writing"),
        "reference_skills": (),
        "model_tier": "inherit",
        "capabilities": dict(_LOCAL),
    },
    "cohesion-compiler": {
        "skills": ("paper-polish", "latex-local-build"),
        "reference_skills": ("avoid-ai-writing",),
        "model_tier": "inherit",
        "capabilities": {**_LOCAL, "bash": True},
    },
    "claim-auditor": {
        "skills": ("paper-claim-audit",),
        "reference_skills": (),
        "model_tier": "inherit",
        "capabilities": dict(_LOCAL),
    },
    "citation-auditor": {
        "skills": ("citation-audit",),
        "reference_skills": (),
        "model_tier": "inherit",
        "capabilities": {**_LOCAL, "web_search": True},
    },
    "proof-checker": {
        "skills": ("proof-checker",),
        "reference_skills": (),
        "model_tier": "inherit",
        "capabilities": dict(_LOCAL),
    },
    "visual-pdf-auditor": {
        "skills": ("scientific-visualization", "pre-submission-reviewer"),
        "reference_skills": (),
        "model_tier": "inherit",
        "capabilities": {**_LOCAL, "vision": True},
    },
    "p-accept-reviser": {
        "skills": ("paper-polish", "anti-defensive-writing"),
        "reference_skills": (),
        "model_tier": "inherit",
        "capabilities": dict(_LOCAL),
    },
}


@dataclass(frozen=True)
class SkillRoots:
    """Read-only skill search roots in precedence order: repo-local > standalone > bundled ARIS."""

    repo_root: Path | None = None
    global_skills_root: Path | None = None

    def ordered(self) -> tuple[Path, Path, Path]:
        repo_skills = (Path(self.repo_root) / ".agents" / "skills") if self.repo_root else REPO_SKILLS_ROOT
        global_root = Path(self.global_skills_root) if self.global_skills_root else GLOBAL_SKILLS_ROOT
        return repo_skills, global_root, global_root / "research-pipeline" / "sub-skills"


def _resolve_skill_names(skill_names: tuple[str, ...], roots: SkillRoots) -> list[str]:
    """Resolve each canonical skill name exactly once; the first root containing it wins."""
    resolved: list[str] = []
    seen_names: set[str] = set()
    for skill_name in skill_names:
        if skill_name in seen_names:
            continue
        for root in roots.ordered():
            candidate = root / skill_name / "SKILL.md"
            if candidate.is_file():
                resolved.append(str(candidate))
                seen_names.add(skill_name)
                break
    return resolved


def resolve_role_skills(
    role: str,
    *,
    repo_root: Path | None = None,
    global_skills_root: Path | None = None,
) -> list[str]:
    """Resolve a role's primary SKILL.md paths read-only (deduplicated by canonical skill name)."""
    binding = ROLE_BINDINGS.get(role)
    if binding is None:
        return []
    return _resolve_skill_names(binding["skills"], SkillRoots(repo_root, global_skills_root))


def resolve_role_reference_skills(
    role: str,
    *,
    repo_root: Path | None = None,
    global_skills_root: Path | None = None,
) -> list[str]:
    """Resolve a role's optional reference SKILL.md paths read-only (opened only when a tool/API needs it)."""
    binding = ROLE_BINDINGS.get(role)
    if binding is None:
        return []
    return _resolve_skill_names(binding["reference_skills"], SkillRoots(repo_root, global_skills_root))


def _narrow_allowlist(spec: StageSpec, task_id: str, pdir: Path) -> tuple[str, ...]:
    if task_id == "visual_audit":
        return (str(pdir / RENDER_CACHE_DIRNAME),)
    if task_id == "claim_audit":
        return ("paper/", "results/")
    if task_id == "proof_audit":
        return ("paper/",)
    return spec.input_allowlist


def _resolve_task_contracts(stage_id: str, task_id: str) -> tuple[str, ...]:
    return (*STAGE_CONTRACTS.get(stage_id, ()), *TASK_CONTRACTS.get(task_id, ()))


def _build_skills_block(prompt_spec: TaskPromptSpec) -> str:
    primary = "\n".join(f"- {p}" for p in prompt_spec.skill_paths) or "- (none resolved locally)"
    block = f"Primary read-only skill instructions (read ONLY these):\n{primary}\n"
    if not prompt_spec.reference_skill_paths:
        return block
    refs = "\n".join(f"- {p}" for p in prompt_spec.reference_skill_paths)
    return (
        f"{block}Reference skills (DO NOT read reference skills unless needed for a specific tool/API):\n{refs}\n"
    )


def _build_task_prompt(prompt_spec: TaskPromptSpec) -> str:
    allow_block = ", ".join(prompt_spec.allowlist)
    schema_line = (
        f"Required output schema: {prompt_spec.schema}"
        if prompt_spec.schema
        else "Output a concise JSON status object."
    )
    contracts = _resolve_task_contracts(prompt_spec.stage_id, prompt_spec.task_id)
    contract_block = (
        "Mandatory operational contracts:\n" + "\n".join(f"- {rule}" for rule in contracts) + "\n"
        if contracts
        else ""
    )
    metadata_block = "".join(f"{line}\n" for line in prompt_spec.metadata_lines)
    return (
        f"Stage: {prompt_spec.stage_id} | Task: {prompt_spec.task_id} | Role: {prompt_spec.role}\n"
        f"Input allowlist (read ONLY these): {allow_block}\n"
        f"{schema_line}\n"
        f"{metadata_block}"
        f"{contract_block}"
        f"{_build_skills_block(prompt_spec)}"
    )


def _load_matching_repair_ticket(pdir: Path, stage_id: str) -> Path | None:
    ticket_path = pdir / "repair_ticket.json"
    if not ticket_path.is_file():
        return None
    try:
        ticket = json.loads(ticket_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return ticket_path if str(ticket.get("target_stage") or "") == stage_id else None


def _purge_outputs_dir(outputs_dir: Path) -> None:
    for existing in outputs_dir.iterdir():
        if existing.is_file() or existing.is_symlink():
            existing.unlink()


def _task_metadata_lines(task_id: str, project_root: Path) -> tuple[str, ...]:
    """Inject the current PDF digest so the visual auditor never needs paper/main.pdf or the render manifest."""
    pdf_path = project_root / "paper" / "main.pdf"
    if task_id != "visual_audit" or not pdf_path.is_file():
        return ()
    return (f"target_sha256 (current paper/main.pdf digest, copy verbatim): {sha256_file(pdf_path)}",)


def _write_task_prompt(prompt_spec: TaskPromptSpec, prompt_path: Path, repair_ticket: Path | None) -> None:
    prompt_text = _build_task_prompt(prompt_spec)
    if repair_ticket is not None:
        prompt_text += f"Repair ticket (address ALL listed issues): {repair_ticket}\n"
    prompt_path.write_text(prompt_text, encoding="utf-8")


def _build_task_entry(
    spec: StageSpec,
    task_id: str,
    prompts_dir: Path,
    outputs_dir: Path,
) -> dict[str, Any]:
    role, schema = _AUDIT_TASK_META.get(task_id, (spec.role, spec.schema))
    binding = ROLE_BINDINGS[role]
    skill_paths = tuple(resolve_role_skills(role))
    reference_paths = tuple(resolve_role_reference_skills(role))
    pdir = prompts_dir.parent.parent
    allowlist = _narrow_allowlist(spec, task_id, pdir)
    repair_ticket = _load_matching_repair_ticket(pdir, spec.stage_id)
    if repair_ticket is not None:
        allowlist = (*allowlist, str(repair_ticket))
    prompt_path = prompts_dir / f"{task_id}.txt"
    output_path = outputs_dir / f"{task_id}.json"
    metadata = _task_metadata_lines(task_id, pdir.parent.parent)
    prompt_spec = TaskPromptSpec(spec.stage_id, task_id, role, schema, skill_paths, reference_paths, allowlist, metadata)
    _write_task_prompt(prompt_spec, prompt_path, repair_ticket)
    return {
        "task_id": task_id,
        "role": role,
        "schema": schema,
        "model_tier": binding["model_tier"],
        "skills": list(skill_paths),
        "reference_skills": list(reference_paths),
        "capabilities": dict(binding["capabilities"]),
        "input_allowlist": list(allowlist),
        "prompt_path": str(prompt_path),
        "output_path": str(output_path),
    }


def build_wave_packet(project_root: Path, state: dict[str, Any], stage_id: str) -> tuple[Path, dict[str, Any]]:
    """Stage prompts to disk and emit a cryptographically signed tasks.json wave packet."""
    spec = STAGE_SPECS[stage_id]
    pdir = pipeline_dir(project_root)
    prompts_dir = pdir / "prompts" / stage_id
    outputs_dir = pdir / "outputs" / stage_id
    prompts_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    _purge_outputs_dir(outputs_dir)

    tasks = [_build_task_entry(spec, tid, prompts_dir, outputs_dir) for tid in spec.default_task_ids]
    signature = sign_wave(project_root, stage_id, [wave_task_binding(t) for t in tasks])
    packet: dict[str, Any] = {
        "stage": stage_id,
        "run_id": state["run_id"],
        "wave_nonce": signature.wave_nonce,
        "signature_hex": signature.signature_hex,
        "tasks": tasks,
    }
    tasks_path = pdir / "tasks.json"
    atomic_write_json(tasks_path, packet)
    return tasks_path, packet
