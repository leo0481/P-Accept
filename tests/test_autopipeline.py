"""Comprehensive tests for `p_accept.autopipeline`, CLI route, AutoPipelineService, and GUI API."""

from __future__ import annotations

import ast
import asyncio
import http.client
import json
import subprocess
import threading
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from p_accept import cli as root_cli
from p_accept.autopipeline import (
    agy_driver,
    cli as pipeline_cli,
    codex_chunker,
    gates,
    p_accept_loop,
    schemas,
    state as state_mod,
    wave_builder,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return str(path)


def _ok_receipt(model: str = "gpt-6.3-astra", provider: str = "openai") -> dict[str, str]:
    return {"model": model, "provider": provider, "status": "ok", "receipt_id": "rcpt_001"}


def _sign_artifact(
    root: Path,
    payload: dict[str, Any],
    *,
    stage: str = "S1_IDEA_REVIEW",
    task_id: str = "t1",
    provider: str = "openai",
) -> dict[str, Any]:
    receipt = state_mod.sign_reviewer_receipt(
        root,
        {"model": "gpt-6.3-astra", "provider": provider, "status": "ok", "receipt_id": f"rcpt_{task_id}"},
        payload=payload,
        context=state_mod.ReceiptContext(stage, "nonce_001", task_id),
    )
    return {**payload, "reviewer_receipt": receipt}


def _write_render_manifest(root: Path, pdf_sha: str, pages: list[dict[str, str]]) -> Path:
    manifest_file = state_mod.render_manifest_path(root)
    state_mod.atomic_write_json(manifest_file, {"pdf_sha256": pdf_sha, "dpi": 300, "rendered_pages": pages})
    return manifest_file


def _make_pdf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as doc:
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 72), "Test Paper Title", fontsize=14)
        doc.save(str(path))
    return path


def test_role_skill_resolution_read_only_and_capabilities() -> None:
    lit_skills = wave_builder.resolve_role_skills("lit-scout")
    assert lit_skills and len(lit_skills) <= 2 and all(Path(p).is_file() for p in lit_skills)
    p_accept_skills = wave_builder.resolve_role_skills("p-accept-reviser")
    assert p_accept_skills and all(Path(p).parts[-2] != "p-accept" for p in p_accept_skills)
    aris_sub = wave_builder.resolve_role_skills("claim-auditor")
    assert any("research-pipeline" in p and "paper-claim-audit" in p for p in aris_sub)
    for role, binding in wave_builder.ROLE_BINDINGS.items():
        assert len(binding["skills"]) <= 2, f"{role} exceeds 2 primary skills"
        resolved = wave_builder.resolve_role_skills(role)
        names = [Path(p).parent.name for p in resolved]
        assert len(names) == len(set(names)), f"duplicate resolved skill for {role}: {names}"
    assert wave_builder.ROLE_BINDINGS["lit-scout"]["capabilities"]["web_search"] is True
    assert wave_builder.ROLE_BINDINGS["visual-pdf-auditor"]["capabilities"]["vision"] is True
    assert wave_builder.ROLE_BINDINGS["idea-reviewer"]["capabilities"]["cross_family"] is True
    assert wave_builder.STAGE_SPECS["S2_CODE_PREP"].role == "code-implementer"
    assert wave_builder.STAGE_SPECS["S2_GPU_EXEC"].role == "gpu-runner"


def test_root_cli_delegates_autopipeline_subcommand(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert root_cli.main(["autopipeline", "init", "--run-dir", str(tmp_path), "--topic", "delegated", "--venue", "ICLR"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "initialized"
    assert root_cli.main(["autopipeline", "status", "--run-dir", str(tmp_path)]) == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["stage"] == "S1_LIT_SCOUT"


def test_state_hmac_tamper_and_invalidation(tmp_path: Path) -> None:
    st = state_mod.init_state(tmp_path, topic="test-topic", venue="ICLR", run_id="r1")
    bindings_ab = [
        {"task_id": "a", "schema": "LitCardBatchV1", "output_path": "/tmp/a.json"},
        {"task_id": "b", "schema": "LitCardBatchV1", "output_path": "/tmp/b.json"},
    ]
    bindings_ac = [bindings_ab[0], {"task_id": "c", "schema": "LitCardBatchV1", "output_path": "/tmp/c.json"}]
    bindings_tampered_schema = [bindings_ab[0], {**bindings_ab[1], "schema": "FakeSchema"}]
    sig = state_mod.sign_wave(tmp_path, "S1_LIT_SCOUT", bindings_ab)
    assert state_mod.verify_wave_signature(tmp_path, "S1_LIT_SCOUT", bindings_ab, sig)
    assert not state_mod.verify_wave_signature(tmp_path, "S1_LIT_SCOUT", bindings_ac, sig)
    assert not state_mod.verify_wave_signature(tmp_path, "S1_LIT_SCOUT", bindings_tampered_schema, sig)
    assert not state_mod.verify_wave_signature(
        tmp_path, "S1_LIT_SCOUT", bindings_ab, state_mod.WaveSignature(sig.wave_nonce, "0" * 64)
    )
    st["gate_receipts"] = {"G2a": {"passed": True}, "G3": {"passed": True}, "G5": {"passed": True}}
    assert state_mod.invalidate_downstream_receipts(tmp_path, st, "code_bundle", "aaa") == []
    assert set(state_mod.invalidate_downstream_receipts(tmp_path, st, "code_bundle", "bbb")) == {"G2a", "G3", "G5"}


def test_three_strike_halt_and_two_cycle_oscillation(tmp_path: Path) -> None:
    st = state_mod.init_state(tmp_path, topic="strikes")
    assert not state_mod.record_error_strike(tmp_path, st, "g3:VETO_NEGATIVE_ABLATION")
    assert not state_mod.record_error_strike(tmp_path, st, "g3:VETO_NEGATIVE_ABLATION")
    assert state_mod.record_error_strike(tmp_path, st, "g3:VETO_NEGATIVE_ABLATION")
    assert state_mod.load_state(tmp_path)["status"] == "HALT_FOR_HUMAN"

    osc = tmp_path / "osc"
    osc_st = state_mod.init_state(osc, topic="osc")
    assert not state_mod.record_error_strike(osc, osc_st, "A")
    assert not state_mod.record_error_strike(osc, osc_st, "B")
    assert not state_mod.record_error_strike(osc, osc_st, "A")
    assert state_mod.record_error_strike(osc, osc_st, "B")
    assert state_mod.load_state(osc)["status"] == "HALT_FOR_HUMAN"


def test_schemas_reject_non_finite_bool_polarity_and_bad_counts() -> None:
    with pytest.raises(schemas.SchemaValidationError):
        schemas.validate_payload("ExpRunSummaryV1", {
            "chunk_id": "c1", "status": "completed", "seeds": [42], "metrics": {"mse": float("nan")},
            "checkpoint_paths": [], "code_bundle_sha256": "abc", "eval_harness_sha256": "def",
        })
    with pytest.raises(schemas.SchemaValidationError):
        schemas.validate_payload("PAcceptDefectsV1", {
            "round": 1, "p_accept": 0.5, "tier_key": "accept", "fatal_flaw_severity": "minor",
            "defects": [], "dropped_class_c_count": ["bad"],
        })
    with pytest.raises(schemas.SchemaValidationError):
        schemas.validate_payload("AutoReviewV1", {
            "score": 8.0, "verdict": "ready", "weaknesses": [], "reviewer_receipt": _ok_receipt(),
            "ablation_audit": [{"component": "c", "disposition": "kept", "metrics": [{"name": "a", "polarity": True, "is_primary": True, "full_mean": 1.0, "ablated_mean": 0.9}]}],
        })


def test_g1_blocks_timeout_and_passes_genuine_receipt(tmp_path: Path) -> None:
    st = state_mod.init_state(tmp_path, topic="g1")
    lit = _write_json(tmp_path / "lit.json", {"lens": "sota", "cards": [{"title": "T", "source_url": "https://x", "year": "2026", "key_finding": "F"}]})
    bad_rev = _write_json(tmp_path / "bad_rev.json", {"idea_id": "i1", "verdict": "proceed", "score": 8.0, "rationale": "ok", "reviewer_receipt": {"model": "gpt-6.3-astra", "provider": "openai", "status": "timeout", "receipt_id": "t1"}})
    st["stage_artifacts"] = {"S1_LIT_SCOUT": [lit], "S1_IDEA_REVIEW": [bad_rev]}
    assert gates.evaluate_g1_idea(tmp_path, st).code == "G1_BLOCKED"
    good_rev = _write_json(tmp_path / "good_rev.json", _sign_artifact(tmp_path, {"idea_id": "i1", "verdict": "proceed", "score": 8.0, "rationale": "solid"}))
    st["stage_artifacts"]["S1_IDEA_REVIEW"] = [good_rev]
    assert gates.evaluate_g1_idea(tmp_path, st).passed


def test_g2a_g2b_and_measured_figure_audit(tmp_path: Path) -> None:
    st = state_mod.init_state(tmp_path, topic="g2")
    audit = _write_json(tmp_path / "pre_gpu.json", {"verdict": "PASS", "critical_issues": [], "resume_verified": True, "ground_truth_eval_ok": True, "code_bundle_sha256": "c1", "eval_harness_sha256": "e1"})
    st["stage_artifacts"]["S2_PRE_GPU_AUDIT"] = [audit]
    assert gates.evaluate_g2a_pre_gpu(tmp_path, st).passed
    st["locks"] = {"code_bundle_sha256": "c1", "eval_harness_sha256": "e1"}
    c1 = _write_json(tmp_path / "c1.json", {"chunk_id": "c1", "status": "completed", "seeds": [42, 123], "metrics": {"mse": 0.5}, "checkpoint_paths": [], "code_bundle_sha256": "c1", "eval_harness_sha256": "e1"})
    c2 = _write_json(tmp_path / "c2.json", {"chunk_id": "c2", "status": "completed", "seeds": [42], "metrics": {"mse": 0.4}, "checkpoint_paths": [], "code_bundle_sha256": "c1", "eval_harness_sha256": "e1"})
    st["stage_artifacts"]["S2_GPU_EXEC"] = [c1, c2]
    res = gates.evaluate_g2b_exp_complete(tmp_path, st)
    assert not res.passed and "mismatched seeds" in " ".join(res.reasons)

    pdf = _make_pdf(tmp_path / "measured.pdf")
    fig_res = gates.run_measured_figure_audit(pdf)
    assert fig_res["available"] is True and fig_res["model_calls"] == 0


def test_g3_negative_ablation_veto_and_pruned_resolution(tmp_path: Path) -> None:
    st = state_mod.init_state(tmp_path, topic="g3")
    metrics = [{"name": f"m{i}", "polarity": -1, "is_primary": (i == 0), "full_mean": 0.55, "ablated_mean": 0.52} for i in range(5)]
    rev = _write_json(tmp_path / "review.json", _sign_artifact(tmp_path, {"score": 7.5, "verdict": "ready", "weaknesses": [], "ablation_audit": [{"component": "aux_regularizer", "disposition": "kept", "metrics": metrics}]}, stage="S3_AUTO_REVIEW"))
    st["stage_artifacts"]["S3_AUTO_REVIEW"] = [rev]
    assert gates.evaluate_g3_review_veto(tmp_path, st).code == "VETO_NEGATIVE_ABLATION"
    _write_json(tmp_path / "review.json", _sign_artifact(tmp_path, {"score": 7.5, "verdict": "ready", "weaknesses": [], "ablation_audit": [{"component": "aux_regularizer", "disposition": "removed_and_rerun", "metrics": metrics}]}, stage="S3_AUTO_REVIEW"))
    assert not gates.evaluate_g3_review_veto(tmp_path, st).passed
    st["pruned_components"] = ["aux_regularizer"]
    assert gates.evaluate_g3_review_veto(tmp_path, st).passed


def test_g4c_macro_ban_and_g5_soundness_ratchet(tmp_path: Path) -> None:
    st = state_mod.init_state(tmp_path, topic="g45")
    paper_dir = tmp_path / "paper"
    sec_dir = paper_dir / "sections"
    cache_dir = tmp_path / ".aris" / "pipeline" / "render_cache"
    sec_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)
    (sec_dir / "1.tex").write_text("Gain 5\\% % \\newcommand{\\bad}{1}\n", encoding="utf-8")
    pdf = paper_dir / "main.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    assert gates.evaluate_g4c_compile(tmp_path, st).passed
    (sec_dir / "2.tex").write_text("\\def\\foo{bar}\n", encoding="utf-8")
    assert gates.evaluate_g4c_compile(tmp_path, st).code == "G4C_BLOCKED"

    pdf_sha = state_mod.sha256_file(pdf)
    png = cache_dir / "page-001.png"
    png.write_bytes(b"PNG")
    png_sha = state_mod.sha256_file(png)
    _write_render_manifest(tmp_path, pdf_sha, [{"png_path": str(png), "sha256": png_sha}])
    st["stage_artifacts"]["S5_PARALLEL_AUDITS_MAP"] = {
        "claim_audit": _write_json(tmp_path / "c.json", {"verdict": "PASS", "issues": [], "target_sha256": pdf_sha}),
        "citation_audit": _write_json(tmp_path / "ci.json", {"verdict": "PASS", "issues": [], "target_sha256": pdf_sha}),
        "proof_audit": _write_json(tmp_path / "p.json", {"verdict": "PASS", "issues": [], "target_sha256": pdf_sha}),
        "visual_audit": _write_json(tmp_path / "v.json", {"verdict": "PASS", "issues": [], "target_sha256": pdf_sha, "dpi": 300, "rendered_pages": [{"png_path": str(png), "sha256": png_sha, "page_summary": "Page 1 title and abstract layout legible."}], "blocking_issues": []}),
    }
    g5_ok = gates.evaluate_g5_submission_audits(tmp_path, st)
    assert g5_ok.passed
    st["g5_baseline"] = g5_ok.state_updates["g5_baseline"]
    _write_json(tmp_path / "c.json", {"verdict": "WARN", "issues": ["drift"], "target_sha256": pdf_sha})
    assert gates.evaluate_g5_submission_audits(tmp_path, st).code == "SOUNDNESS_REGRESSION"


def test_codex_chunker_timeout_retry_and_non_json() -> None:
    efforts: list[str] = []

    def fake_timeout_then_ok(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        efforts.append(cmd[cmd.index("-c") + 1])
        if len(efforts) == 1:
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        return subprocess.CompletedProcess(cmd, 0, stdout='model: gpt-6.3-astra\n{"verdict": "proceed"}', stderr="")

    ok = codex_chunker.review_single_chunk("idea", runner=fake_timeout_then_ok)
    assert ok["status"] == "ok" and len(ok["attempts"]) == 2
    bad = codex_chunker.review_single_chunk("idea", runner=lambda c, **k: subprocess.CompletedProcess(c, 0, stdout="no json", stderr='{"x":1}'))
    assert bad["status"] == "error" and bad["parsed"] is None


def test_p_accept_loop_redaction_and_synthetic_report(tmp_path: Path) -> None:
    synthetic_report = tmp_path / "synthetic_report.json"
    _write_json(
        synthetic_report,
        {
            "calibration": {"p_accept": 0.78, "positioning": {"tier_key": "strong_accept", "label": "Strong Accept"}},
            "reference_pool": [
                {"paper_id": "ICLR2026_SynthPeerA", "title": "Synthetic Peer Baseline Architecture"},
                {"paper_id": "ICLR2026_SynthPeerB", "title": "Synthetic Peer Optimization Study"},
            ],
            "dossier": {
                "fatal_flaw_severity": "minor",
                "fatal_flaw_reason": "",
                "key_weaknesses_and_gaps": [
                    "Prefer a warmer stylistic tone",
                    "Compared against Synthetic Peer Baseline Architecture (ICLR2026_SynthPeerA) with single-seed table",
                ],
            },
            "pairwise": {
                "anchor_keys": ["ICLR2026_SynthPeerA"],
                "anchor_details": [
                    {"ref_key": "ICLR2026_SynthPeerB", "outcome": "loss", "verdict_reason": "Lost to Paper_B on Synthetic Peer Optimization Study."}
                ],
                "defender_by_paper": {"CAND_main": []},
            },
        },
    )
    out = tmp_path / "defects.json"
    defects = p_accept_loop.parse_p_accept_report(synthetic_report, round_num=1, output_path=out)
    assert defects["tier_key"] == "strong_accept" and defects["blind_sanitized"] is True
    assert defects["dropped_class_c_count"] == 1
    text = out.read_text(encoding="utf-8")
    for forbidden in ("ICLR2026_SynthPeerA", "ICLR2026_SynthPeerB", "Synthetic Peer Baseline Architecture", "Synthetic Peer Optimization Study"):
        assert forbidden not in text
    assert p_accept_loop.evaluate_p_accept_round(
        {"round": 2, "p_accept": 0.41, "tier_key": "borderline_reject", "fatal_flaw_severity": "minor", "unresolved_fatal_charges": [], "defects": [{"ticket_id": "T1", "classification": "class_b_clarity", "description": "minor"}]},
        [{"round": 1, "p_accept": 0.40}],
        max_rounds=3,
    ).decision == "STOP_STALLED"


def test_cli_tamper_rejected_and_agy_driver_workflow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    wf_src = (REPO_ROOT / ".agents" / "skills" / "autopipeline" / "scripts" / "agy_workflow.py").read_text(encoding="utf-8")
    compile(wf_src, "agy_workflow.py", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

    assert pipeline_cli.main(["init", "--run-dir", str(tmp_path), "--topic", "demo", "--venue", "ICLR"]) == 0
    capsys.readouterr()
    assert pipeline_cli.main(["advance", "--run-dir", str(tmp_path)]) == 3
    adv = json.loads(capsys.readouterr().out)
    tasks_path = Path(adv["tasks_path"])
    packet = json.loads(tasks_path.read_text(encoding="utf-8"))
    bad_tasks = tmp_path / "bad_tasks.json"
    bad_tasks.write_text(json.dumps({**packet, "signature_hex": "0" * 64}), encoding="utf-8")
    resp_file = tmp_path / "resp.json"
    resp_file.write_text("{}", encoding="utf-8")
    assert pipeline_cli.main(["submit-subagent-results", "--run-dir", str(tmp_path), "--tasks", str(bad_tasks), "--responses", str(resp_file)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "TAMPER_REJECTED"

    # Verify agy_driver retry + completion on mock CLI.
    out_a = tmp_path / "a.json"
    mock_tasks = tmp_path / "mt.json"
    mock_tasks.write_text(json.dumps({"stage": "S1_LIT_SCOUT", "tasks": [{"task_id": "a", "role": "lit-scout", "prompt_path": str(tmp_path / "p.txt"), "output_path": str(out_a), "input_allowlist": []}]}), encoding="utf-8")
    step = {"n": 0, "calls": 0}

    async def fake_cli(cmd: list[str], cwd: Path) -> tuple[int, str, str]:
        if "advance" in cmd:
            step["n"] += 1
            return (3, json.dumps({"tasks_path": str(mock_tasks)}), "") if step["n"] == 1 else (0, "{}", "")
        return 0, "{}", ""

    async def fake_agent(prompt: str, **kwargs: Any) -> dict[str, str]:
        step["calls"] += 1
        if step["calls"] == 2:
            out_a.write_text('{"ok": true}\n', encoding="utf-8")
        return {"status": "ok", "output_path": str(out_a)}

    cb = agy_driver.WorkflowCallbacks(agent_fn=fake_agent, phase_fn=lambda _: None, log_fn=lambda _: None, cli_runner=fake_cli)
    res = asyncio.run(agy_driver.run_research_pipeline_workflow({"run_dir": str(tmp_path), "max_retries": 1}, cb))
    assert res["status"] == "completed" and step["calls"] == 2


def test_gui_autopipeline_api_security_and_lifecycle(tmp_path: Path) -> None:
    from p_accept.gui.contracts import LaunchConfig
    from p_accept.gui.server import create_server

    cwd = tmp_path / "cwd"
    workspace = tmp_path / "workspace"
    cwd.mkdir()
    workspace.mkdir()
    cfg = LaunchConfig(host="127.0.0.1", port=0, workspace=workspace, open_browser=False, cwd=cwd)
    server, ctx = create_server(cfg)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        origin = f"http://127.0.0.1:{port}"
        conn.request("POST", "/api/session", body=json.dumps({"token": ctx.security.bootstrap_token}), headers={"Host": f"127.0.0.1:{port}", "Origin": origin, "Content-Type": "application/json"})
        resp = conn.getresponse()
        cookie = resp.getheader("Set-Cookie", "").split(";", 1)[0]
        csrf = json.loads(resp.read())["csrf_token"]
        hdrs = {"Host": f"127.0.0.1:{port}", "Origin": origin, "Cookie": cookie, "X-CSRF-Token": csrf, "Content-Type": "application/json"}

        # Path traversal outside allowed roots must be rejected.
        conn.request("POST", "/api/autopipeline/init", body=json.dumps({"run_dir": "../../outside_evil", "topic": "x"}), headers=hdrs)
        r = conn.getresponse()
        r.read()
        assert r.status == 403

        # Init inside cwd succeeds and strips secrets (wave_nonce, signature_hex, state_hmac.key).
        conn.request("POST", "/api/autopipeline/init", body=json.dumps({"run_dir": "my_run", "topic": "GUI Test", "venue": "ICLR", "run_id": "gui_r1"}), headers=hdrs)
        r = conn.getresponse()
        body = json.loads(r.read())
        assert r.status == 201 and body["run_id"] == "gui_r1"

        conn.request("POST", "/api/autopipeline/runs/gui_r1/advance", body="{}", headers=hdrs)
        r = conn.getresponse()
        adv = json.loads(r.read())
        assert r.status == 200 and adv["exit_code"] == 3
        serialized = json.dumps(adv["run"])
        assert "wave_nonce" not in serialized and "signature_hex" not in serialized and "state_hmac.key" not in serialized

        conn.request("GET", "/api/autopipeline/runs", headers={"Host": f"127.0.0.1:{port}", "Cookie": cookie})
        r = conn.getresponse()
        runs = json.loads(r.read())["runs"]
        assert r.status == 200 and any(item["run_id"] == "gui_r1" for item in runs)

        # Symlink escape via <run_dir>/paper/main.pdf must be rejected with 403 (both outside allowed_roots and sibling inside cwd).
        outside_secret = tmp_path / "outside_secret.pdf"
        outside_secret.write_bytes(b"%PDF-1.4 SECRET")
        sibling_pdf = cwd / "sibling.pdf"
        sibling_pdf.write_bytes(b"%PDF-1.4 SIBLING")
        paper_dir = cwd / "my_run" / "paper"
        paper_dir.mkdir(parents=True, exist_ok=True)
        link_pdf = paper_dir / "main.pdf"
        for target in (outside_secret, sibling_pdf):
            link_pdf.unlink(missing_ok=True)
            link_pdf.symlink_to(target)
            conn.request("POST", "/api/autopipeline/runs/gui_r1/handoff-eval", body="{}", headers=hdrs)
            r = conn.getresponse()
            r.read()
            assert r.status == 403
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_g2a_g2b_g5_reroutes_and_audit_fix_loop_cap(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    st = state_mod.init_state(tmp_path, topic="reroutes", venue="ICLR")
    src = tmp_path / "src"
    src.mkdir()
    (src / "m.py").write_text("v = 1\n", encoding="utf-8")
    src_sha = state_mod.sha256_directory(src, suffixes=state_mod.CODE_SUFFIXES)

    # G2a fail reroutes to S2_CODE_PREP and clears pending_pre_audit_src_sha.
    bad_audit = _write_json(tmp_path / "pre_fail.json", {"verdict": "FAIL", "critical_issues": ["bug"], "resume_verified": False, "ground_truth_eval_ok": False, "code_bundle_sha256": src_sha, "eval_harness_sha256": "e1"})
    st["current_stage"] = "S2_PRE_GPU_AUDIT"
    st["stage_artifacts"]["S2_PRE_GPU_AUDIT"] = [bad_audit]
    st["locks"]["pending_pre_audit_src_sha"] = src_sha
    state_mod.save_state(tmp_path, st)
    out = pipeline_cli.apply_stage_gate_transition(tmp_path, state_mod.load_state(tmp_path), "S2_PRE_GPU_AUDIT")
    loaded = state_mod.load_state(tmp_path)
    assert not out["passed"] and loaded["current_stage"] == "S2_CODE_PREP"
    assert loaded["locks"]["pending_pre_audit_src_sha"] == ""

    # G2b partial stays on S2_GPU_EXEC; G2b drift rewinds to S2_CODE_PREP.
    loaded["locks"].update({"code_bundle_sha256": src_sha, "eval_harness_sha256": "e1", "disk_code_bundle_sha256": src_sha})
    partial = _write_json(tmp_path / "c_partial.json", {"chunk_id": "c1", "status": "partial", "seeds": [42], "metrics": {"m": 1.0}, "checkpoint_paths": [], "code_bundle_sha256": src_sha, "eval_harness_sha256": "e1"})
    loaded["current_stage"] = "S2_GPU_EXEC"
    loaded["stage_artifacts"]["S2_GPU_EXEC"] = [partial]
    state_mod.save_state(tmp_path, loaded)
    pipeline_cli.apply_stage_gate_transition(tmp_path, state_mod.load_state(tmp_path), "S2_GPU_EXEC")
    assert state_mod.load_state(tmp_path)["current_stage"] == "S2_GPU_EXEC"

    loaded = state_mod.load_state(tmp_path)
    drift = _write_json(tmp_path / "c_drift.json", {"chunk_id": "c1", "status": "completed", "seeds": [42], "metrics": {"m": 1.0}, "checkpoint_paths": [], "code_bundle_sha256": "WRONG", "eval_harness_sha256": "e1"})
    loaded["stage_artifacts"]["S2_GPU_EXEC"] = [drift]
    state_mod.save_state(tmp_path, loaded)
    pipeline_cli.apply_stage_gate_transition(tmp_path, state_mod.load_state(tmp_path), "S2_GPU_EXEC")
    assert state_mod.load_state(tmp_path)["current_stage"] == "S2_CODE_PREP"

    # G5 fail reroutes to S4_COHESION_COMPILE and caps audit_fix > 2 -> HALT_FOR_HUMAN.
    g5_dir = tmp_path / "g5cap"
    gst = state_mod.init_state(g5_dir, topic="g5cap", venue="ICLR")
    (g5_dir / "paper").mkdir()
    pdf = g5_dir / "paper" / "main.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    for idx in range(1, 4):
        gst = state_mod.load_state(g5_dir)
        gst["current_stage"] = "S5_PARALLEL_AUDITS"
        gst["stage_artifacts"]["S5_PARALLEL_AUDITS_MAP"] = {}
        state_mod.save_state(g5_dir, gst)
        outcome = pipeline_cli.apply_stage_gate_transition(g5_dir, state_mod.load_state(g5_dir), "S5_PARALLEL_AUDITS")
        after = state_mod.load_state(g5_dir)
        assert after["current_stage"] == "S4_COHESION_COMPILE"
        assert after["loop_counts"]["audit_fix"] == idx
        if idx <= 2:
            assert not outcome["halted"] and after["status"] == "active"
        else:
            assert outcome["halted"] and after["status"] == "HALT_FOR_HUMAN"
    assert capsys.readouterr().out == ""


def test_wave_builder_injects_all_seven_operational_contracts(tmp_path: Path) -> None:
    st = state_mod.init_state(tmp_path, topic="contracts", venue="ICLR", run_id="c1")
    expectations: dict[str, tuple[str, tuple[str, ...]]] = {
        "S1_LIT_SCOUT": ("scout_foundations", ("web_search=true", "NEVER fall back to offline")),
        "S1_IDEA_REVIEW": ("idea_review_1", ("gpt-6.3-astra", "90s timeout", "reviewer_receipt")),
        "S2_PRE_GPU_AUDIT": ("pre_gpu_audit", ("disk_code_bundle_sha256", "resume_verified=true", "ground_truth_eval_ok=true")),
        "S2_GPU_EXEC": ("gpu_chunk_1", ("8-10 min", "--resume", "results/")),
        "S3_AUTO_REVIEW": ("post_exp_review", ("VETO_NEGATIVE_ABLATION", "prune-component", "ceil(M/2)")),
        "S4_THESIS_LOCK": ("thesis_lock", ("THESIS_LOCK.json", "PAPER_ACCEPTANCE_CONTRACT.md", "evidence_refs")),
        "S4_SECTIONS_CORE": ("sec_method", ("figure_manifest.json", "Hard Macro Ban (G4c)", "\\def")),
        "S4_SECTIONS_FRAMING": ("sec_intro", ("*.interface.json", "Hard Macro Ban (G4c)", "\\newcommand")),
        "S4_COHESION_COMPILE": ("cohesion_compile", ("Hard Macro Ban (G4c)", "paper/macros.tex")),
        "S5_PARALLEL_AUDITS": ("visual_audit", ("300-DPI PNGs", "page_summary", "target_sha256", "NO raw `paper/main.pdf`")),
        "S6_P_ACCEPT_EVAL": ("p_accept_eval", ("parse-p-accept", "soundness monotonicity", "peak snapshot rollback")),
    }
    for stage_id, (task_id, needles) in expectations.items():
        _, packet = wave_builder.build_wave_packet(tmp_path, st, stage_id)
        by_id = {t["task_id"]: t for t in packet["tasks"]}
        prompt_text = Path(by_id[task_id]["prompt_path"]).read_text(encoding="utf-8")
        for needle in needles:
            assert needle in prompt_text, f"{stage_id}/{task_id} missing contract marker: {needle!r}"
        if stage_id == "S5_PARALLEL_AUDITS":
            claim_prompt = Path(by_id["claim_audit"]["prompt_path"]).read_text(encoding="utf-8")
            assert "target_sha256" in claim_prompt and "results_sha256" in claim_prompt
            assert all("render_manifest.json" not in entry for entry in by_id["visual_audit"]["input_allowlist"])


def test_skill_dedup_model_tier_precedence_and_flash_allowlist(tmp_path: Path) -> None:
    repo_skill = tmp_path / ".agents" / "skills" / "paper-polish"
    global_skill = tmp_path / "global" / "paper-polish"
    aris_skill = tmp_path / "global" / "research-pipeline" / "sub-skills" / "paper-polish"
    for directory in (repo_skill, global_skill, aris_skill):
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_text("# skill\n", encoding="utf-8")
    resolved = wave_builder.resolve_role_skills("cohesion-compiler", repo_root=tmp_path, global_skills_root=tmp_path / "global")
    assert resolved == [str(repo_skill / "SKILL.md")]

    flash_roles = {r for r, b in wave_builder.ROLE_BINDINGS.items() if b["model_tier"] == "flash"}
    assert flash_roles == {"lit-scout", "gpu-runner"}
    for keep_inherit in ("code-implementer", "citation-auditor", "cohesion-compiler"):
        assert wave_builder.ROLE_BINDINGS[keep_inherit]["model_tier"] == "inherit"

    assert agy_driver.resolve_task_model_tier({"role": "lit-scout", "model_tier": "flash"}, {"model": "inherit"}) == "flash"
    assert agy_driver.resolve_task_model_tier({"role": "lit-scout", "model_tier": "flash"}, {"model": "auto"}) == "flash"
    assert agy_driver.resolve_task_model_tier({"role": "lit-scout", "model_tier": "flash"}, {"model": "pro"}) == "pro"
    assert agy_driver.resolve_task_model_tier({"role": "lit-scout", "model_tier": "flash"}, {"model": "pro", "model_overrides": {"*": "flash_lite"}}) == "flash_lite"
    assert agy_driver.resolve_task_model_tier({"role": "lit-scout", "model_tier": "flash"}, {"model": "pro", "model_overrides": {"*": "flash_lite", "lit-scout": "inherit"}}) == "inherit"


def test_g2b_code_error_abort_reroutes_to_code_prep(tmp_path: Path) -> None:
    st = state_mod.init_state(tmp_path, topic="abort", venue="ICLR")
    abort = _write_json(tmp_path / "abort.json", {
        "chunk_id": "c1", "status": "code_error_abort", "seeds": [42], "metrics": {},
        "checkpoint_paths": [], "code_bundle_sha256": "c1", "eval_harness_sha256": "e1",
    })
    st["current_stage"] = "S2_GPU_EXEC"
    st["locks"] = {"code_bundle_sha256": "c1", "eval_harness_sha256": "e1"}
    st["stage_artifacts"]["S2_GPU_EXEC"] = [abort]
    state_mod.save_state(tmp_path, st)
    outcome = pipeline_cli.apply_stage_gate_transition(tmp_path, state_mod.load_state(tmp_path), "S2_GPU_EXEC")
    assert not outcome["passed"] and state_mod.load_state(tmp_path)["current_stage"] == "S2_CODE_PREP"


def test_unsigned_receipt_payload_swap_and_same_family_checks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    st = state_mod.init_state(tmp_path, topic="sec", venue="ICLR")
    assert st["locks"]["require_signed_receipts"] is True
    assert st["locks"]["allow_provisional_same_family"] is False
    lit = _write_json(tmp_path / "lit.json", {"lens": "sota", "cards": [{"title": "T", "source_url": "https://x", "year": "2026", "key_finding": "F"}]})
    unsigned = _write_json(tmp_path / "unsigned.json", {"idea_id": "i1", "verdict": "proceed", "score": 8.0, "rationale": "forged", "reviewer_receipt": _ok_receipt()})
    st["stage_artifacts"] = {"S1_LIT_SCOUT": [lit], "S1_IDEA_REVIEW": [unsigned]}
    assert gates.evaluate_g1_idea(tmp_path, st).code == "G1_BLOCKED"

    # Payload-swap attack: reuse HMAC from a low-scoring rejection on a fabricated ready/8.5 review.
    rejected = _sign_artifact(tmp_path, {"score": 3.0, "verdict": "not ready", "weaknesses": ["broken"], "ablation_audit": []}, stage="S3_AUTO_REVIEW")
    swapped = {**rejected, "score": 8.5, "verdict": "ready"}
    swapped_path = _write_json(tmp_path / "swapped.json", swapped)
    st["stage_artifacts"]["S3_AUTO_REVIEW"] = [swapped_path]
    res = gates.evaluate_g3_review_veto(tmp_path, st)
    assert not res.passed and res.code == "G3_BLOCKED"

    # Same-family inversion blocked until audited allow-provisional enables it.
    st["host_family"] = "openai"
    valid_s3 = _sign_artifact(tmp_path, {"score": 8.0, "verdict": "ready", "weaknesses": [], "ablation_audit": []}, stage="S3_AUTO_REVIEW")
    st["stage_artifacts"]["S3_AUTO_REVIEW"] = [_write_json(tmp_path / "valid_s3.json", valid_s3)]
    assert not gates.evaluate_g3_review_veto(tmp_path, st).passed
    state_mod.save_state(tmp_path, st)
    assert pipeline_cli.main(["allow-provisional", "--run-dir", str(tmp_path), "--reason", "offline host"]) == 0
    capsys.readouterr()
    st_after = state_mod.load_state(tmp_path)
    assert not gates.evaluate_g3_review_veto(tmp_path, st_after).passed  # receipt lacks provisional_same_family flag
    prov_receipt = state_mod.sign_reviewer_receipt(
        tmp_path,
        {"model": "gpt-6.3-astra", "provider": "openai", "status": "ok", "receipt_id": "prov_1", "provisional_same_family": True},
        payload={"score": 8.0, "verdict": "ready", "weaknesses": [], "ablation_audit": []},
        context=state_mod.ReceiptContext("S3_AUTO_REVIEW", "nonce_001", "t1"),
    )
    st_after["stage_artifacts"]["S3_AUTO_REVIEW"] = [_write_json(tmp_path / "prov_s3.json", {"score": 8.0, "verdict": "ready", "weaknesses": [], "ablation_audit": [], "reviewer_receipt": prov_receipt})]
    assert gates.evaluate_g3_review_veto(tmp_path, st_after).passed


def test_wave_signature_binds_cross_family_capability(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    st = state_mod.init_state(tmp_path, topic="cf_tamper", venue="ICLR")
    tasks_path, packet = wave_builder.build_wave_packet(tmp_path, st, "S1_IDEA_REVIEW")
    st["active_wave"] = {"stage": "S1_IDEA_REVIEW", "wave_nonce": packet["wave_nonce"], "tasks_path": str(tasks_path)}
    state_mod.save_state(tmp_path, st)
    flipped = json.loads(tasks_path.read_text(encoding="utf-8"))
    flipped["tasks"][0]["capabilities"]["cross_family"] = False
    bad_tasks = tmp_path / "flipped_tasks.json"
    bad_tasks.write_text(json.dumps(flipped), encoding="utf-8")
    resp = tmp_path / "resp.json"
    resp.write_text("{}", encoding="utf-8")
    assert pipeline_cli.main(["submit-subagent-results", "--run-dir", str(tmp_path), "--tasks", str(bad_tasks), "--responses", str(resp)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "TAMPER_REJECTED"


def test_agy_driver_dispatches_cross_family_without_agent_fn(tmp_path: Path) -> None:
    st = state_mod.init_state(tmp_path, topic="cf_dispatch", venue="ICLR")
    tasks_path, packet = wave_builder.build_wave_packet(tmp_path, st, "S1_IDEA_REVIEW")
    agent_calls: list[str] = []
    runner_calls: list[str] = []

    def fake_runner(run_dir: Path, task: dict[str, Any], wave_ctx: codex_chunker.CrossFamilyWaveContext) -> str:
        runner_calls.append(f"{wave_ctx.stage}:{task['task_id']}")
        return codex_chunker.write_signed_review(
            run_dir,
            task,
            {"idea_id": "i1", "verdict": "proceed", "score": 7.5, "rationale": "ok", "reviewer_receipt": _ok_receipt()},
            state_mod.ReceiptContext(wave_ctx.stage, wave_ctx.wave_nonce, str(task["task_id"])),
        )

    async def forbidden_agent(prompt: str, **kwargs: Any) -> dict[str, str]:
        agent_calls.append(prompt)
        return {}

    step = {"n": 0}

    async def fake_cli(cmd: list[str], cwd: Path) -> tuple[int, str, str]:
        if "advance" in cmd:
            step["n"] += 1
            return (3, json.dumps({"tasks_path": str(tasks_path)}), "") if step["n"] == 1 else (0, "{}", "")
        return 0, "{}", ""

    cb = agy_driver.WorkflowCallbacks(
        agent_fn=forbidden_agent, phase_fn=lambda _: None, log_fn=lambda _: None, cli_runner=fake_cli, cross_family_runner=fake_runner
    )
    res = asyncio.run(agy_driver.run_research_pipeline_workflow({"run_dir": str(tmp_path)}, cb))
    assert res["status"] == "completed" and agent_calls == [] and runner_calls == ["S1_IDEA_REVIEW:idea_review_1"]
    written = json.loads(Path(packet["tasks"][0]["output_path"]).read_text(encoding="utf-8"))
    assert state_mod.verify_reviewer_receipt(tmp_path, written["reviewer_receipt"], payload=written)


def test_codex_review_tasks_signs_payload_bound_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert pipeline_cli.main(["init", "--run-dir", str(tmp_path), "--topic", "cx", "--host-family", "Google"]) == 0
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["host_family"] == "google" and isinstance(init_out["codex_available"], bool)
    st = state_mod.load_state(tmp_path)
    tasks_path, packet = wave_builder.build_wave_packet(tmp_path, st, "S1_IDEA_REVIEW")
    prompt_text = Path(packet["tasks"][0]["prompt_path"]).read_text(encoding="utf-8")
    assert '"verdict": "proceed|proceed_with_caution|abandon"' in prompt_text
    assert packet["tasks"][0]["model_tier"] == "inherit"
    st["active_wave"] = {"stage": "S1_IDEA_REVIEW", "wave_nonce": packet["wave_nonce"], "tasks_path": str(tasks_path)}
    state_mod.save_state(tmp_path, st)
    reply = 'model: gpt-6.3-astra\n{"idea_id": "i1", "verdict": "proceed", "score": 7.0, "rationale": "novel"}'
    monkeypatch.setattr(codex_chunker.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=reply, stderr=""))
    out_file = tmp_path / "codex_resp.json"
    assert pipeline_cli.main(["codex-review", "--run-dir", str(tmp_path), "--tasks", str(tasks_path), "--out", str(out_file)]) == 0
    capsys.readouterr()
    written = json.loads(Path(packet["tasks"][0]["output_path"]).read_text(encoding="utf-8"))
    receipt = written["reviewer_receipt"]
    assert receipt["stage"] == "S1_IDEA_REVIEW" and receipt["wave_nonce"] == packet["wave_nonce"]
    assert state_mod.verify_reviewer_receipt(tmp_path, receipt, payload=written)
    assert not state_mod.verify_reviewer_receipt(tmp_path, receipt, payload={**written, "score": 9.9})
    assert pipeline_cli.main(["submit-subagent-results", "--run-dir", str(tmp_path), "--tasks", str(tasks_path), "--responses", str(out_file)]) == 0


def test_agy_driver_provisional_fallback_requires_explicit_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st = state_mod.init_state(tmp_path, topic="prov", venue="ICLR")
    st["host_family"] = "openai"
    state_mod.save_state(tmp_path, st)
    tasks_path, packet = wave_builder.build_wave_packet(tmp_path, st, "S3_AUTO_REVIEW")
    monkeypatch.setattr(agy_driver, "codex_available", lambda: False)
    out_path = Path(packet["tasks"][0]["output_path"])

    async def worker(prompt: str, **kwargs: Any) -> dict[str, str]:
        out_path.write_text(json.dumps({"score": 7.0, "verdict": "ready", "weaknesses": [], "ablation_audit": []}), encoding="utf-8")
        return {"status": "ok", "output_path": str(out_path)}

    cb = agy_driver.WorkflowCallbacks(agent_fn=worker, phase_fn=lambda _: None, log_fn=lambda _: None)
    with pytest.raises(codex_chunker.CrossFamilyReviewError):
        asyncio.run(agy_driver._execute_wave(packet, cb, {"run_dir": str(tmp_path)}))
    state_mod.enable_provisional_same_family(tmp_path, state_mod.load_state(tmp_path), "no codex on host")
    result = asyncio.run(agy_driver._execute_wave(packet, cb, {"run_dir": str(tmp_path)}))
    written = json.loads(Path(result["post_exp_review"]).read_text(encoding="utf-8"))
    assert written["reviewer_receipt"]["provisional_same_family"] is True
    assert written["reviewer_receipt"]["provider"] == "openai"
    st_after = state_mod.load_state(tmp_path)
    st_after["stage_artifacts"]["S3_AUTO_REVIEW"] = [str(out_path)]
    assert gates.evaluate_g3_review_veto(tmp_path, st_after).passed


def test_g5_visual_full_page_coverage_and_path_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st = state_mod.init_state(tmp_path, topic="vis", venue="ICLR")
    paper_dir = tmp_path / "paper"
    cache_dir = state_mod.render_cache_dir(tmp_path)
    paper_dir.mkdir()
    cache_dir.mkdir(parents=True)
    pdf = paper_dir / "main.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    pdf_sha = state_mod.sha256_file(pdf)
    pages: list[dict[str, str]] = []
    for idx in range(1, 4):
        png = cache_dir / f"page-{idx:03d}.png"
        png.write_bytes(f"PNG-{idx}".encode("ascii"))
        pages.append({"png_path": str(png), "sha256": state_mod.sha256_file(png)})
    summary = "Clear layout with legible axes and no clipping."
    common_audit = _write_json(tmp_path / "ok.json", {"verdict": "PASS", "issues": [], "target_sha256": pdf_sha})
    vis_path = tmp_path / "vis.json"
    st["stage_artifacts"]["S5_PARALLEL_AUDITS_MAP"] = {
        "claim_audit": common_audit, "citation_audit": common_audit, "proof_audit": common_audit, "visual_audit": str(vis_path)
    }

    # Missing render_manifest.json fails closed.
    _write_json(vis_path, {"verdict": "PASS", "issues": [], "target_sha256": pdf_sha, "dpi": 300, "rendered_pages": [{**p, "page_summary": summary} for p in pages], "blocking_issues": []})
    assert gates.evaluate_g5_submission_audits(tmp_path, st).code == "G5_BLOCKED"

    # Stale manifest pdf_sha256 fails closed.
    _write_render_manifest(tmp_path, "stale_sha", pages)
    assert gates.evaluate_g5_submission_audits(tmp_path, st).code == "G5_BLOCKED"

    _write_render_manifest(tmp_path, pdf_sha, pages)
    # 1-of-3 pages fails.
    _write_json(vis_path, {"verdict": "PASS", "issues": [], "target_sha256": pdf_sha, "dpi": 300, "rendered_pages": [{**pages[0], "page_summary": summary}], "blocking_issues": []})
    assert "skipped 2" in " ".join(gates.evaluate_g5_submission_audits(tmp_path, st).reasons)

    # Duplicate page-001 x3 fails.
    _write_json(vis_path, {"verdict": "PASS", "issues": [], "target_sha256": pdf_sha, "dpi": 300, "rendered_pages": [{**pages[0], "page_summary": summary} for _ in range(3)], "blocking_issues": []})
    assert "duplicate" in " ".join(gates.evaluate_g5_submission_audits(tmp_path, st).reasons)

    # Short page_summary fails schema.
    _write_json(vis_path, {"verdict": "PASS", "issues": [], "target_sha256": pdf_sha, "dpi": 300, "rendered_pages": [{**p, "page_summary": "looks ok"} for p in pages], "blocking_issues": []})
    assert not gates.evaluate_g5_submission_audits(tmp_path, st).passed

    # Relative path resolved against project_root works even when cwd differs + extra in-root PNG allowed.
    extra = cache_dir / "fig_crop.png"
    extra.write_bytes(b"EXTRA")
    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    rel_entries = [{"png_path": f".aris/pipeline/render_cache/page-{idx:03d}.png", "sha256": pages[idx - 1]["sha256"], "page_summary": summary} for idx in range(1, 4)]
    rel_entries.append({"png_path": ".aris/pipeline/render_cache/fig_crop.png", "sha256": state_mod.sha256_file(extra), "page_summary": summary})
    _write_json(vis_path, {"verdict": "PASS", "issues": [], "target_sha256": pdf_sha, "dpi": 300, "rendered_pages": rel_entries, "blocking_issues": []})
    assert gates.evaluate_g5_submission_audits(tmp_path, st).passed

    # Outside-project_root PNG rejected.
    outside = tmp_path.parent / f"{tmp_path.name}_outside.png"
    outside.write_bytes(b"OUTSIDE")
    try:
        bad_entries = [{**p, "page_summary": summary} for p in pages]
        bad_entries.append({"png_path": str(outside), "sha256": state_mod.sha256_file(outside), "page_summary": summary})
        _write_json(vis_path, {"verdict": "PASS", "issues": [], "target_sha256": pdf_sha, "dpi": 300, "rendered_pages": bad_entries, "blocking_issues": []})
        assert "outside project root" in " ".join(gates.evaluate_g5_submission_audits(tmp_path, st).reasons)
    finally:
        outside.unlink(missing_ok=True)
