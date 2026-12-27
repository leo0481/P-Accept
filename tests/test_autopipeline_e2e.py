"""Synthetic end-to-end S1..S6 trajectory and live P-Accept v4.2 GUI integration tests."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

from p_accept.autopipeline.cli import main as cli_main
from p_accept.autopipeline.gates import run_measured_figure_audit
from p_accept.autopipeline.p_accept_loop import parse_p_accept_report
from p_accept.autopipeline.state import (
    CODE_SUFFIXES,
    ReceiptContext,
    atomic_write_json,
    load_state,
    pipeline_dir,
    render_manifest_path,
    sha256_directory,
    sha256_file,
    sign_reviewer_receipt,
)
from p_accept.gui.contracts import LaunchConfig
from p_accept.gui.server import create_server


@dataclass(frozen=True)
class _SyntheticChunk:
    chunk_id: str
    score: float
    status: str = "completed"


def _call_cli(args: list[str]) -> tuple[int, dict[str, Any]]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = int(cli_main(args))
    lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    return rc, json.loads(lines[-1]) if lines else {}


def _advance(work_dir: Path) -> tuple[int, dict[str, Any], dict[str, Any] | None]:
    rc, payload = _call_cli(["advance", "--run-dir", str(work_dir)])
    packet = json.loads(Path(payload["tasks_path"]).read_text(encoding="utf-8")) if payload.get("tasks_path") else None
    return rc, payload, packet


def _submit(work_dir: Path, packet: dict[str, Any], responses: dict[str, str]) -> dict[str, Any]:
    resp_path = pipeline_dir(work_dir) / f"e2e_resp_{packet['stage']}.json"
    atomic_write_json(resp_path, responses)
    rc, payload = _call_cli([
        "submit-subagent-results",
        "--run-dir", str(work_dir),
        "--tasks", str(pipeline_dir(work_dir) / "tasks.json"),
        "--responses", str(resp_path),
    ])
    assert rc == 0, f"submit failed at {packet['stage']}: {payload}"
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> str:
    atomic_write_json(path, payload)
    return str(path)


def _sign_review(work_dir: Path, payload: dict[str, Any], *, stage: str, task_id: str, receipt_id: str) -> dict[str, Any]:
    receipt = sign_reviewer_receipt(
        work_dir,
        {"model": "gpt-6.3-astra", "provider": "openai", "status": "ok", "receipt_id": receipt_id},
        payload=payload,
        context=ReceiptContext(stage, "e2e_nonce", task_id),
    )
    return {**payload, "reviewer_receipt": receipt}


def _write_synthetic_pdf(target: Path, tag: str) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as doc:
        for idx in range(1, 3):
            page = doc.new_page(width=612, height=792)
            page.insert_text((72, 72), f"Synthetic Benchmark Study ({tag}) - Page {idx}", fontsize=13)
        doc.save(str(target))
    now = max(target.stat().st_mtime, time.time()) + 2.0
    os.utime(target, (now, now))
    return target


def _write_src(work_dir: Path, tag: str) -> None:
    src_dir = work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "model.py").write_text(f"# Synthetic model {tag}\nVERSION = {tag!r}\n", encoding="utf-8")


def _submit_pre_gpu(work_dir: Path, pkt: dict[str, Any], *, fail: bool, pruned: list[str] | None = None) -> None:
    disk_sha = sha256_directory(work_dir / "src", suffixes=CODE_SUFFIXES)
    payload: dict[str, Any] = {
        "verdict": "FAIL" if fail else "PASS",
        "critical_issues": ["synthetic data leakage bug"] if fail else [],
        "resume_verified": not fail,
        "ground_truth_eval_ok": not fail,
        "code_bundle_sha256": disk_sha,
        "eval_harness_sha256": "synthetic_eval_v1",
    }
    if pruned is not None:
        payload["pruned_components"] = pruned
    _submit(work_dir, pkt, {"pre_gpu_audit": _write_json(Path(pkt["tasks"][0]["output_path"]), payload)})


def _submit_gpu(work_dir: Path, pkt: dict[str, Any], chunk: _SyntheticChunk) -> None:
    disk_sha = sha256_directory(work_dir / "src", suffixes=CODE_SUFFIXES)
    res_dir = work_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(res_dir / f"{chunk.chunk_id}.json", {"seeds": [1, 2, 3], "loss": chunk.score})
    payload = {
        "chunk_id": chunk.chunk_id,
        "status": chunk.status,
        "seeds": [1, 2, 3],
        "metrics": {"loss": chunk.score},
        "checkpoint_paths": [f"ckpt/{chunk.chunk_id}.pt"],
        "code_bundle_sha256": disk_sha,
        "eval_harness_sha256": "synthetic_eval_v1",
    }
    _submit(work_dir, pkt, {"gpu_chunk_1": _write_json(Path(pkt["tasks"][0]["output_path"]), payload)})


def _write_s5_audits(work_dir: Path, pkt: dict[str, Any], *, claim_fail: bool) -> dict[str, str]:
    pdf_sha = sha256_file(work_dir / "paper" / "main.pdf")
    res_sha = sha256_directory(work_dir / "results", suffixes=(".json", ".jsonl", ".csv", ".tsv"))
    manifest = json.loads(render_manifest_path(work_dir).read_text(encoding="utf-8"))
    by_id = {t["task_id"]: t for t in pkt["tasks"]}
    assert "paper/main.pdf" not in by_id["visual_audit"]["input_allowlist"]
    assert all("render_manifest.json" not in entry for entry in by_id["visual_audit"]["input_allowlist"])
    audited_pages = [
        {**page, "page_summary": f"Page {idx} renders cleanly with legible layout."}
        for idx, page in enumerate(manifest["rendered_pages"], start=1)
    ]
    return {
        "claim_audit": _write_json(
            Path(by_id["claim_audit"]["output_path"]),
            {"verdict": "FAIL" if claim_fail else "PASS", "issues": ["table mismatch"] if claim_fail else [], "target_sha256": pdf_sha, "results_sha256": res_sha},
        ),
        "citation_audit": _write_json(Path(by_id["citation_audit"]["output_path"]), {"verdict": "PASS", "issues": [], "target_sha256": pdf_sha}),
        "proof_audit": _write_json(Path(by_id["proof_audit"]["output_path"]), {"verdict": "PASS", "issues": [], "target_sha256": pdf_sha}),
        "visual_audit": _write_json(
            Path(by_id["visual_audit"]["output_path"]),
            {"verdict": "PASS", "issues": [], "target_sha256": pdf_sha, "dpi": 300, "rendered_pages": audited_pages, "blocking_issues": []},
        ),
    }


def _run_synthetic_s1_to_s6(work_dir: Path) -> list[str]:
    events: list[str] = []
    rc, init_out = _call_cli(["init", "--run-dir", str(work_dir), "--topic", "Synthetic Attention Benchmark", "--venue", "ICLR", "--run-id", "synth_e2e"])
    assert rc == 0 and init_out["run_id"] == "synth_e2e"

    # S1: 4 web scouts -> idea synth -> signed review
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S1_LIT_SCOUT"
    _submit(work_dir, pkt, {t["task_id"]: _write_json(Path(t["output_path"]), {"lens": t["task_id"], "cards": [{"title": f"Paper {t['task_id']}", "source_url": "https://example.org/p", "year": "2026", "key_finding": "Baseline"}]}) for t in pkt["tasks"]})
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S1_IDEA_SYNTH"
    _submit(work_dir, pkt, {"idea_synth": _write_json(Path(pkt["tasks"][0]["output_path"]), {"ideas": ["idea_a", "idea_b"]})})
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S1_IDEA_REVIEW"
    _submit(work_dir, pkt, {"idea_review_1": _write_json(Path(pkt["tasks"][0]["output_path"]), _sign_review(work_dir, {"idea_id": "idea_a", "verdict": "proceed", "score": 8.0, "rationale": "Solid hypothesis."}, stage="S1_IDEA_REVIEW", task_id="idea_review_1", receipt_id="s1_r"))})
    events.append("S1_PASS")

    # S2: G2a blocks buggy src -> reroutes to S2_CODE_PREP -> clean pass -> G2b partial -> resume pass
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S2_CODE_PREP"
    _write_src(work_dir, "v1_bug")
    _submit(work_dir, pkt, {"code_prep": _write_json(Path(pkt["tasks"][0]["output_path"]), {"status": "ok"})})
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S2_PRE_GPU_AUDIT"
    _submit_pre_gpu(work_dir, pkt, fail=True)
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S2_CODE_PREP"
    events.append("G2A_REROUTED_TO_CODE_PREP")
    _write_src(work_dir, "v2_clean")
    _submit(work_dir, pkt, {"code_prep": _write_json(Path(pkt["tasks"][0]["output_path"]), {"status": "fixed"})})
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S2_PRE_GPU_AUDIT"
    _submit_pre_gpu(work_dir, pkt, fail=False)
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S2_GPU_EXEC"
    _submit_gpu(work_dir, pkt, _SyntheticChunk("run_v2", 0.80, "partial"))
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S2_GPU_EXEC"
    events.append("G2B_PARTIAL_RESUMED")
    _submit_gpu(work_dir, pkt, _SyntheticChunk("run_v2", 0.80, "completed"))

    # S3: Negative ablation veto -> reroute S2_CODE_PREP -> prune -> rerun -> G3 pass
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S3_AUTO_REVIEW"
    bad_ablation = [{"name": f"m{i}", "polarity": -1, "is_primary": (i == 0), "full_mean": 0.80, "ablated_mean": 0.74} for i in range(5)]
    _submit(work_dir, pkt, {"post_exp_review": _write_json(Path(pkt["tasks"][0]["output_path"]), _sign_review(work_dir, {"score": 6.5, "verdict": "almost", "weaknesses": ["aux_mod_a hurts"], "ablation_audit": [{"component": "aux_mod_a", "disposition": "kept", "metrics": bad_ablation}]}, stage="S3_AUTO_REVIEW", task_id="post_exp_review", receipt_id="s3_v"))})
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S2_CODE_PREP"
    events.append("G3_VETO_REROUTED")
    assert _call_cli(["prune-component", "--run-dir", str(work_dir), "--name", "aux_mod_a", "--reason", "negative ablation"])[0] == 0
    _write_src(work_dir, "v3_pruned")
    _submit(work_dir, pkt, {"code_prep": _write_json(Path(pkt["tasks"][0]["output_path"]), {"status": "pruned"})})
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S2_PRE_GPU_AUDIT"
    _submit_pre_gpu(work_dir, pkt, fail=False, pruned=["aux_mod_a"])
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S2_GPU_EXEC"
    _submit_gpu(work_dir, pkt, _SyntheticChunk("run_v3", 0.74, "completed"))
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S3_AUTO_REVIEW"
    _submit(work_dir, pkt, {"post_exp_review": _write_json(Path(pkt["tasks"][0]["output_path"]), _sign_review(work_dir, {"score": 7.5, "verdict": "ready", "weaknesses": [], "ablation_audit": [{"component": "aux_mod_a", "disposition": "removed_and_rerun", "metrics": bad_ablation}]}, stage="S3_AUTO_REVIEW", task_id="post_exp_review", receipt_id="s3_ok"))})
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S3_NARRATIVE"
    _submit(work_dir, pkt, {"narrative_synth": _write_json(Path(pkt["tasks"][0]["output_path"]), {"status": "ok"})})
    events.append("S3_PASS")

    # S4: G4a quarantine -> figures -> chunked sections -> G4c macro ban
    paper_dir = work_dir / "paper"
    sec_dir = paper_dir / "sections"
    sec_dir.mkdir(parents=True, exist_ok=True)
    macros = paper_dir / "macros.tex"
    macros.write_text("\\newcommand{\\synth}{Synth}\n", encoding="utf-8")
    contract = work_dir / "PAPER_ACCEPTANCE_CONTRACT.md"
    contract.write_text("Contract.\n", encoding="utf-8")
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S4_THESIS_LOCK"
    bad_lock = {"title": "Synthetic Study", "core_thesis": "Core claim.", "contributions": ["Uses aux_mod_a"], "section_order": ["intro", "method"], "macros_path": str(macros), "contract_path": str(contract)}
    _submit(work_dir, pkt, {"thesis_lock": _write_json(Path(pkt["tasks"][0]["output_path"]), bad_lock)})
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S4_THESIS_LOCK"
    events.append("G4A_BLOCKED_PRUNED")
    _submit(work_dir, pkt, {"thesis_lock": _write_json(Path(pkt["tasks"][0]["output_path"]), {**bad_lock, "contributions": ["Clean core method"], "disproven_or_negative_findings": ["aux_mod_a pruned"], "evidence_refs": [str(contract)]})})
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S4_FIGURES"
    fig_pdf = paper_dir / "figures" / "fig1.pdf"
    fig_py = paper_dir / "figures" / "gen_fig1.py"
    fig_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig_pdf.write_bytes(b"%PDF-1.4 fig1\n")
    fig_py.write_text("# fig1\n", encoding="utf-8")
    _submit(work_dir, pkt, {"figures_main": _write_json(Path(pkt["tasks"][0]["output_path"]), {"figures": [{"figure_id": "fig1", "pdf_path": str(fig_pdf), "script_path": str(fig_py), "sha256": sha256_file(fig_pdf), "caption": "Fig 1"}]})})
    for expected in ("S4_SECTIONS_CORE", "S4_SECTIONS_FRAMING"):
        rc, _, pkt = _advance(work_dir)
        assert rc == 3 and pkt and pkt["stage"] == expected
        resp = {}
        for t in pkt["tasks"]:
            tex = sec_dir / f"{t['task_id']}.tex"
            tex.write_text(f"% {t['task_id']}\nText.\n", encoding="utf-8")
            resp[t["task_id"]] = _write_json(Path(t["output_path"]), {"section_id": t["task_id"], "tex_path": str(tex), "labels_defined": [], "citations_used": [], "key_claims": []})
        _submit(work_dir, pkt, resp)
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S4_COHESION_COMPILE"
    (sec_dir / "sec_method.tex").write_text("\\def\\bad{1}\n", encoding="utf-8")
    _write_synthetic_pdf(paper_dir / "main.pdf", "bad_macro")
    _submit(work_dir, pkt, {"cohesion_compile": _write_json(Path(pkt["tasks"][0]["output_path"]), {"status": "ok"})})
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S4_COHESION_COMPILE"
    events.append("G4C_BLOCKED_MACRO")
    (sec_dir / "sec_method.tex").write_text("Clean text.\n", encoding="utf-8")
    _write_synthetic_pdf(paper_dir / "main.pdf", "clean_v1")
    _submit(work_dir, pkt, {"cohesion_compile": _write_json(Path(pkt["tasks"][0]["output_path"]), {"status": "ok"})})

    # S5: G5 claim fail -> reroutes to S4_COHESION_COMPILE -> recompile -> G5 pass
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S5_PARALLEL_AUDITS"
    assert run_measured_figure_audit(paper_dir / "main.pdf")["model_calls"] == 0
    _submit(work_dir, pkt, _write_s5_audits(work_dir, pkt, claim_fail=True))
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S4_COHESION_COMPILE"
    events.append("G5_REROUTED_TO_COMPILE")
    _write_synthetic_pdf(paper_dir / "main.pdf", "clean_v2")
    _submit(work_dir, pkt, {"cohesion_compile": _write_json(Path(pkt["tasks"][0]["output_path"]), {"status": "recompiled"})})
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S5_PARALLEL_AUDITS"
    _submit(work_dir, pkt, _write_s5_audits(work_dir, pkt, claim_fail=False))
    events.append("S5_PASS")

    # S6: Round 1 revise -> S4 -> S5 -> Round 2 pass -> COMPLETED
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S6_P_ACCEPT_EVAL"
    r1_rep = work_dir / "synth_r1.json"
    _write_json(r1_rep, {"calibration": {"p_accept": 0.45, "positioning": {"tier_key": "borderline_reject", "label": "Borderline Reject"}}, "dossier": {"fatal_flaw_severity": "major", "fatal_flaw_reason": "Scope gap", "key_weaknesses_and_gaps": ["Prefer warmer prose", "Abstract overstates scope"]}, "pairwise": {"anchor_details": [], "defender_by_paper": {"CAND_main": []}}})
    r1_def = parse_p_accept_report(r1_rep, round_num=1, output_path=Path(pkt["tasks"][0]["output_path"]))
    assert r1_def["dropped_class_c_count"] == 1
    _submit(work_dir, pkt, {"p_accept_eval": pkt["tasks"][0]["output_path"]})
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S4_COHESION_COMPILE"
    events.append("G6_R1_REROUTED")
    _write_synthetic_pdf(paper_dir / "main.pdf", "clean_r2")
    _submit(work_dir, pkt, {"cohesion_compile": _write_json(Path(pkt["tasks"][0]["output_path"]), {"status": "patched"})})
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S5_PARALLEL_AUDITS"
    _submit(work_dir, pkt, _write_s5_audits(work_dir, pkt, claim_fail=False))
    rc, _, pkt = _advance(work_dir)
    assert rc == 3 and pkt and pkt["stage"] == "S6_P_ACCEPT_EVAL"
    r2_rep = work_dir / "synth_r2.json"
    _write_json(r2_rep, {"calibration": {"p_accept": 0.81, "positioning": {"tier_key": "strong_accept", "label": "Strong Accept"}}, "dossier": {"fatal_flaw_severity": "minor", "fatal_flaw_reason": "", "key_weaknesses_and_gaps": []}, "pairwise": {"anchor_details": [], "defender_by_paper": {"CAND_main": []}}})
    parse_p_accept_report(r2_rep, round_num=2, output_path=Path(pkt["tasks"][0]["output_path"]))
    _submit(work_dir, pkt, {"p_accept_eval": pkt["tasks"][0]["output_path"]})
    rc, done, _ = _advance(work_dir)
    assert rc == 0 and done["status"] == "COMPLETED"
    events.append("G6_R2_COMPLETED")
    return events


def _http_json(port: int, method: str, path: str, *, headers: dict[str, str], body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        raw = json.dumps(body).encode("utf-8") if body is not None else None
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, json.loads(data.decode("utf-8")) if data else {}
    finally:
        conn.close()


def test_synthetic_s1_to_s6_e2e_and_live_v42_gui(tmp_path: Path) -> None:
    run_dir = tmp_path / "synth_run"
    events = _run_synthetic_s1_to_s6(run_dir)
    assert events == [
        "S1_PASS",
        "G2A_REROUTED_TO_CODE_PREP",
        "G2B_PARTIAL_RESUMED",
        "G3_VETO_REROUTED",
        "S3_PASS",
        "G4A_BLOCKED_PRUNED",
        "G4C_BLOCKED_MACRO",
        "G5_REROUTED_TO_COMPILE",
        "S5_PASS",
        "G6_R1_REROUTED",
        "G6_R2_COMPLETED",
    ]
    assert load_state(run_dir)["pruned_components"] == ["aux_mod_a"]

    # Live v4.2 GUI server: test Round-1 reroute, Round-2 regression peak rollback, and Round-2 pass.
    workspace = tmp_path / "gui_ws"
    workspace.mkdir()
    cfg = LaunchConfig(host="127.0.0.1", port=0, workspace=workspace, open_browser=False, cwd=tmp_path)
    server, ctx = create_server(cfg)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        origin = f"http://127.0.0.1:{port}"
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        conn.request("POST", "/api/session", body=json.dumps({"token": ctx.security.bootstrap_token}), headers={"Host": f"127.0.0.1:{port}", "Origin": origin, "Content-Type": "application/json"})
        sresp = conn.getresponse()
        cookie = sresp.getheader("Set-Cookie", "").split(";", 1)[0]
        csrf = json.loads(sresp.read())["csrf_token"]
        conn.close()
        auth_get = {"Host": f"127.0.0.1:{port}", "Cookie": cookie}
        auth_post = {**auth_get, "Origin": origin, "X-CSRF-Token": csrf, "Content-Type": "application/json"}

        st, handoff = _http_json(port, "POST", "/api/autopipeline/runs/synth_e2e/handoff-eval", headers=auth_post, body={})
        assert st == 200 and handoff["candidate_id"].startswith("f_") and handoff["venue"] == "ICLR"

        # GUI regression rollback run: Round 1 (0.58) -> Round 2 drop (0.42) restores Round 1 PDF bytes.
        st, rb_init = _http_json(port, "POST", "/api/autopipeline/init", headers=auth_post, body={"run_dir": "rb_run", "topic": "Rollback Test", "venue": "ICLR", "run_id": "rb_e2e"})
        assert st == 201 and rb_init["run_id"] == "rb_e2e"
        rb_dir = tmp_path / "rb_run"
        rb_pdf = rb_dir / "paper" / "main.pdf"
        rb_pdf.parent.mkdir(parents=True, exist_ok=True)
        rb_pdf.write_bytes(b"%PDF-1.4 PEAK_R1\n")
        rb_st = load_state(rb_dir)
        rb_st["current_stage"] = "S6_P_ACCEPT_EVAL"
        atomic_write_json(pipeline_dir(rb_dir) / "state.json", rb_st)

        r1_file = tmp_path / "gui_r1.json"
        _write_json(r1_file, {"calibration": {"p_accept": 0.58, "positioning": {"tier_key": "borderline_reject", "label": "Borderline Reject"}}, "dossier": {"fatal_flaw_severity": "major", "fatal_flaw_reason": "Scope gap", "key_weaknesses_and_gaps": ["Scope gap"]}, "pairwise": {"anchor_details": [], "defender_by_paper": {"CAND_main": []}}})
        ctx.security.authorize_file(r1_file)
        r1_loaded = ctx.reports.load_report(ctx.files.register_path(r1_file, role="report_json")["id"])
        st, ing1 = _http_json(port, "POST", "/api/autopipeline/runs/rb_e2e/ingest-report", headers=auth_post, body={"report_id": r1_loaded["report_id"]})
        assert st == 200 and ing1["gate"]["code"] == "G6_REVISE_TEXT"
        assert ing1["run"]["current_stage"] == "S4_COHESION_COMPILE" and ing1["run"]["repair_ticket"] is not None

        rb_pdf.write_bytes(b"%PDF-1.4 REGRESSED_R2\n")
        rb_st = load_state(rb_dir)
        rb_st["current_stage"] = "S6_P_ACCEPT_EVAL"
        atomic_write_json(pipeline_dir(rb_dir) / "state.json", rb_st)
        r2_file = tmp_path / "gui_r2.json"
        _write_json(r2_file, {"calibration": {"p_accept": 0.42, "positioning": {"tier_key": "reject", "label": "Reject"}}, "dossier": {"fatal_flaw_severity": "major", "fatal_flaw_reason": "Regression", "key_weaknesses_and_gaps": ["Regression"]}, "pairwise": {"anchor_details": [], "defender_by_paper": {"CAND_main": []}}})
        ctx.security.authorize_file(r2_file)
        r2_loaded = ctx.reports.load_report(ctx.files.register_path(r2_file, role="report_json")["id"])
        st, ing2 = _http_json(port, "POST", "/api/autopipeline/runs/rb_e2e/ingest-report", headers=auth_post, body={"report_id": r2_loaded["report_id"]})
        assert st == 200 and ing2["gate"]["code"] == "G6_STOP_MAX_ROUNDS"
        assert ing2["run"]["status"] == "COMPLETED" and ing2["run"]["repair_ticket"] is None
        assert rb_pdf.read_bytes() == b"%PDF-1.4 PEAK_R1\n"
        assert any(rec.get("event") == "snapshot_restored" for rec in ing2["run"]["ledger_tail"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
