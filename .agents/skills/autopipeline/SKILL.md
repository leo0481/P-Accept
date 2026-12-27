---
name: autopipeline
description: Code-enforced 15-stage autonomous research pipeline (S1..S6) built into P-Accept (`p-accept autopipeline`). Orchestrates isolated subagent waves, deterministic SHA-256/HMAC gates (G1..G6), read-only reuse of third-party MIT skills (`research-pipeline` / ARIS), Stage 6 blind P-Accept v4.2 evaluation loop, and P-Accept GUI workbench monitoring.
---

# AutoPipeline (`p-accept autopipeline`)

Code-enforced control plane for running end-to-end research workflows with zero single-agent drift. Every stage emits a signed `tasks.json` wave packet (`exit 3`), validates every submitted artifact against strict JSON schemas, locks on-disk SHA-256 digests, and blocks progression on deterministic gates (`G1`–`G6`).

## External Read-Only Skill Reuse (MIT Compliance)

Third-party skills installed under `~/.agents/skills/` (including MIT ARIS `research-pipeline/sub-skills/`) are **strictly read-only** and resolved by path reference only in `wave_builder.resolve_role_skills()`:

1. Repo-local: `<repo>/.agents/skills/<name>/SKILL.md` (e.g., `p-accept`, `autopipeline`)
2. Standalone global: `~/.agents/skills/<name>/SKILL.md`
3. Read-only ARIS sub-skills: `~/.agents/skills/research-pipeline/sub-skills/<name>/SKILL.md`

No files outside this repository are ever modified.

## Core Loop (All Hosts)

```bash
# 1. Initialize per-run state & HMAC key under .aris/pipeline/ (reports codex_available preflight)
p-accept autopipeline init --run-dir <DIR> --topic "<TOPIC>" --venue ICLR --host-family google

# 2. Export next isolated wave (exit 3) or pass gate / complete (exit 0)
p-accept autopipeline advance --run-dir <DIR>

# 2b. Non-AGY hosts: execute cross-family wave tasks directly via Codex CLI with payload-bound HMAC receipts
p-accept autopipeline codex-review --run-dir <DIR> --tasks <DIR>/.aris/pipeline/tasks.json

# 2c. Only if codex CLI is unavailable or host_family matches provider (audited in state_ledger.jsonl)
p-accept autopipeline allow-provisional --run-dir <DIR> --reason "<WHY>"

# 3. Validate & commit worker outputs (HMAC + schema checked)
p-accept autopipeline submit-subagent-results --run-dir <DIR> --tasks <TASKS_JSON> --responses <RESPONSES_JSON>

# 4. Legal negative-ablation pruning (only allowed at S2_CODE_PREP)
p-accept autopipeline prune-component --run-dir <DIR> --name <COMPONENT> --reason "<EVIDENCE>"

# 5. Parse completed P-Accept report into blind-sanitized defects ticket
p-accept autopipeline parse-p-accept --report <REPORT_JSON> --round 1 --out <DEFECTS_JSON>
```

Exit codes: `0` ok/completed, `1` infra error, `2` gate blocked / halt for human, `3` wave required.

## Host Execution Modes

- **Antigravity (`run_workflow`)**: Run `.agents/skills/autopipeline/scripts/agy_workflow.py` with `Args={"run_dir": "<DIR>", "venue": "ICLR", "concurrency": 3}`. It delegates Stage 6 (`S6_P_ACCEPT_EVAL`) directly to `p-accept`'s `host_subagent_workflow.py`, routes `cross_family` tasks straight to `codex exec` (no wrapper subagent), and resolves worker tiers as `model_overrides[role]` > `model_overrides["*"]` > explicit `model` (ignored when `auto`/`inherit`) > task `model_tier`.
- **Cross-family receipts**: every `IdeaCritiqueV1`/`AutoReviewV1` receipt is HMAC-bound to its payload SHA-256 + wave (`stage`, `wave_nonce`, `task_id`); editing `score`/`verdict`/`ablation_audit` invalidates it. `G1`/`G3` reject unsigned receipts and `provider == host_family` unless `allow-provisional` is set and the receipt carries `provisional_same_family=true`.
- **Headless CLI**: `p-accept autopipeline advance --run-dir <DIR> --executor codex-cli` (or `claude-cli`). Routes headless outputs through the identical HMAC and schema boundary.
- **Claude Code / Codex CLI / Cursor**: Call `p-accept autopipeline advance` and dispatch each task in `.aris/pipeline/tasks.json` to an isolated subagent reading ONLY `input_allowlist`.
- **P-Accept v4.2 GUI Workbench**: Open the **AutoPipeline** tab (`p-accept gui --open`) to inspect runs, 15-stage progress chips, gate receipts, repair tickets, P-Accept round history, ledger tail, initialize/advance/prune, hand off `paper/main.pdf` straight into Stage 6 Evaluate, and ingest completed GUI reports back into Gate `G6`.

## Stage 6 P-Accept Loop & Safety Guards

- `parse_p_accept_report` redacts peer IDs, titles, URLs, and anchor keys before writing `P_ACCEPT_DEFECTS_r{N}.json`.
- Class C subjective noise is dropped; Class A experiment defects reroute to `S2_CODE_PREP`; soundness/clarity defects reroute to `S4_COHESION_COMPILE`.
- Enforces `G5` soundness monotonicity, bounded rounds (`max_rounds=2`), stalled-delta stop (`<= 0.02`), and peak-snapshot rollback on score regression.
- Both CLI `advance` and GUI `AutoPipelineService.ingest_report` share `p_accept.autopipeline.cli.apply_stage_gate_transition` for identical state/snapshot transitions.

## Orchestrator Context Budget

- Keep orchestrator context `<100k-150k` tokens and send **0 raw images** into the orchestrator thread.
- Every worker runs in isolation with only its stage `input_allowlist` and disk-staged prompt (`prompts/<stage>/<task_id>.txt`).

## 17-Role to Slim Read-Only Skill & Model-Tier Routing Table

Primary skills (`<= 2` per role, deduplicated `repo_local > standalone > bundled`) load unconditionally; reference skills stay unread unless needed for a specific tool/API. Only mechanical high-volume roles (`lit-scout`, `gpu-runner`) default to `model_tier=flash`; coding, synthesis, writing, polish, and all four `G5` auditors default to `inherit`.

| Role | Primary Skills | Reference Skills | `model_tier` | Capabilities |
|---|---|---|---|---|
| `lit-scout` | `deep-research` | `arxiv`, `semantic-scholar`, `openalex` | `flash` | `web_search=true` |
| `idea-architect` | `idea-creator`, `experiment-plan` | `research-refine` | `inherit` | local only |
| `idea-reviewer` | `novelty-check` | — | `inherit` | `cross_family=true` |
| `code-implementer` | `experiment-bridge`, `clean-code-guard` | — | `inherit` | `bash=true` |
| `pre-gpu-auditor` | `experiment-audit`, `clean-code-guard` | — | `inherit` | local only |
| `gpu-runner` | `colab-operator`, `ssh-win-lab` | `experiment-bridge` | `flash` | `bash=true` |
| `post-exp-reviewer` | `result-to-claim` | `auto-review-loop` | `inherit` | `cross_family=true` |
| `thesis-architect` | `tech-paper-template`, `anti-defensive-writing` | `paper-plan`, `bestpaper-writing` | `inherit` | local only |
| `figure-designer` | `figure-designer`, `scientific-visualization` | `paper-figure`, `figgenie-paper-diagram` | `inherit` | `bash=true` |
| `section-writer-core` | `paper-writer` | `proof-writer` | `inherit` | local only |
| `section-writer-framing` | `intro-drafter`, `anti-defensive-writing` | — | `inherit` | local only |
| `cohesion-compiler` | `paper-polish`, `latex-local-build` | `avoid-ai-writing` | `inherit` | `bash=true` |
| `claim-auditor` | `paper-claim-audit` | — | `inherit` | local only |
| `citation-auditor` | `citation-audit` | — | `inherit` | `web_search=true` |
| `proof-checker` | `proof-checker` | — | `inherit` | local only |
| `visual-pdf-auditor` | `scientific-visualization`, `pre-submission-reviewer` | — | `inherit` | `vision=true` |
| `p-accept-reviser` | `paper-polish`, `anti-defensive-writing` | — | `inherit` | local only |

## Validated Operational Contracts (Injected by `wave_builder.py`)

All 7 contracts are owned inside this repository (`src/p_accept/autopipeline/wave_builder.py`) and injected into staged prompts rather than modifying third-party MIT skills:

1. **Web-Capable 4-Lens Literature Scout (`S1_LIT_SCOUT`)**: Dispatch 4 parallel web-capable `self` subagents (`web_search=true`); never fall back to offline `research` agents.
2. **Codex Short-Prompt Chunking (`S1_IDEA_REVIEW`)**: 1-idea-per-chunk cross-family Codex CLI (`codex exec -m gpt-6.3-astra -c model_reasoning_effort="high" --sandbox read-only --skip-git-repo-check --ephemeral -`), `<=250`-word JSON, `90s` timeout, max 1 `medium` retry, signed `reviewer_receipt`, timeout != PASS.
3. **Pre-GPU Audit (`G2a`) & Colab Preemption Contract (`S2_GPU_EXEC` / `G2b`)**: Zero-context `S2_PRE_GPU_AUDIT` locks on-disk `disk_code_bundle_sha256`, `resume_verified=true`, and `ground_truth_eval_ok=true`. Failed `G2a` reroutes to `S2_CODE_PREP` and clears `pending_pre_audit_src_sha`. GPU jobs run in `<= 8-10 min` chunks with `--resume` restoring model/optimizer/scheduler/RNG, atomic per-model JSON flush, and immediate local download to `results/`. Partial/preempted `G2b` stays on `S2_GPU_EXEC` with `repair_ticket.json`; SHA-256 drift rewinds to `S2_CODE_PREP`.
4. **Quantitative Negative-Ablation Veto (`S3_AUTO_REVIEW` / `G3`)**: Prose-blind fresh cross-family reviewer reading only raw `results/` + `src/`. If `n_degraded >= ceil(M/2)` or primary metric is non-improving, `G3` emits `VETO_NEGATIVE_ABLATION` (prose cannot override). Prune via `p-accept autopipeline prune-component` at `S2_CODE_PREP` and rerun matched seeds.
5. **Thesis & Macro Lock (`S4_THESIS_LOCK` / `G4a`)**: Freeze `THESIS_LOCK.json` (pruned components quarantined out of `core_thesis`/`contributions`, `evidence_refs` verified) + `paper/macros.tex` + `PAPER_ACCEPTANCE_CONTRACT.md` before figures or drafting.
6. **Chunked Per-Section Contract & Hard Macro Ban (`S4_SECTIONS_CORE`, `S4_SECTIONS_FRAMING`, `S4_COHESION_COMPILE` / `G4c`)**: Core writers read `THESIS_LOCK.json` + `paper/macros.tex` + `figure_manifest.json` + `results/`; framing writers read only `THESIS_LOCK.json` + `paper/macros.tex` + `paper/sections/*.interface.json`. `G4c` forbids local `\newcommand`/`\renewcommand`/`\providecommand`/`\def`/`\edef`/`\gdef`/`\xdef`/`\let` in `paper/sections/*.tex`.
7. **Isolated 300-DPI Full-Page Visual Audit & Dual-SHA Claim Audit (`S5_PARALLEL_AUDITS` / `G5`)**: `render_manifest.json` lives outside `render_cache/` at `.aris/pipeline/render_manifest.json`. `visual_audit` reads only 300-DPI PNGs in `.aris/pipeline/render_cache/` (0 raw images to orchestrator, no manifest hash-copy shortcut, no raw `paper/main.pdf`). Every rendered page must appear once with a matching on-disk SHA-256 and a concrete `page_summary` (`>= 15` chars). `claim_audit` binds both `target_sha256` and `results_sha256`. Failed `G5` reroutes to `S4_COHESION_COMPILE` with `repair_ticket.json` (`audit_fix > 2 -> HALT_FOR_HUMAN`).
