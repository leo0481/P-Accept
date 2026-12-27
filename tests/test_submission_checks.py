"""Controlled changes to review manuscripts, never real editorial decisions."""
import json
from pathlib import Path

import pymupdf
import pytest

from p_accept import cli
from p_accept.desk import inspect_submission
from p_accept.revision_notes import append_pdf_notes
from p_accept.ranking import (
    _render_v41_aspect_prefix, _validate_stage_b_fork_payload, clarity_opening,
)

LIMITS = "Limitations\nResults cover one setting."
IMPACT = "Impact Statement\nPossible privacy harms are discussed."
AI = "AI Disclosure Statement\nNo generative tools were used."
REF = "References\n[1] A prior study."
BODY = "Anonymous submission\nAbstract\nThis paper considers a simple question."


def fixture(path, venue, pages, tail, *, metadata="", size=None):
    with pymupdf.open() as doc:
        for text in [BODY] * pages + [tail]:
            w, h = size or ((595, 842) if venue == "ACL" else (612, 792))
            page = doc.new_page(width=w, height=h)
            page.insert_text((79, 107), text)
        doc.set_metadata({"author": metadata})
        doc.save(path)
    return path


# Each trial specifies the rule and level before the checker sees the file.
CASES = [
    ("ACL", "main", 8, LIMITS+"\n"+REF, "length", "pass"),
    ("ACL", "main", 9, LIMITS+"\n"+REF, "length", "risk"),
    ("ACL", "short", 4, LIMITS+"\n"+REF, "length", "pass"),
    ("ACL", "short", 5, LIMITS+"\n"+REF, "length", "risk"),
    ("ACL", "short", 4, "Remaining content here.\n"+LIMITS+"\n"+REF, "length", "risk"),
    ("ACL", "short", 4, "We discuss limitations here.\n"+REF, "limitations", "risk"),
    ("ACL", "main", 7, LIMITS+"\n"+REF, "limitations", "pass"),
    ("ACL", "main", 7, REF+"\n"+LIMITS, "limitations", "risk"),
    ("ACL", "main", 7, "Limitations\n"+REF, "limitations", "risk"),
    ("ACL", "main", 7, "Limitations and Future Work\nText here.\n"+REF, "limitations", "risk"),
    ("ACL", "main", 7, LIMITS+"\nConclusion\nA result.\n"+REF, "limitations", "review"),
    ("ACL", "short", 3, LIMITS+"\nhttps://dropbox.com/example\n"+REF, "links_scan", "review"),
    ("ICML", "main", 8, IMPACT+"\n"+AI+"\n"+REF, "length", "pass"),
    ("ICML", "main", 9, IMPACT+"\n"+AI+"\n"+REF, "length", "risk"),
    ("ICML", "main", 8, IMPACT+"\n"+REF, "ai", "risk"),
    ("ICML", "main", 8, AI+"\n"+REF, "impact", "risk"),
    ("ICML", "main", 8, IMPACT+"\n"+AI+"\n"+REF, "ai", "pass"),
    ("ICML", "main", 8, IMPACT+"\n8 "+AI+"\n"+REF, "ai", "review"),
    ("ICML", "main", 8, IMPACT+"\n"+REF+"\n"+AI, "ai", "review"),
    ("ICML", "main", 8, IMPACT+"\nAI Disclosure Statement\nTBD\n"+REF, "ai", "risk"),
    ("ICML", "main", 8, AI+"\n"+REF+"\n"+IMPACT, "impact", "risk"),
    ("ICML", "main", 8, "Anonymous@example.com\n"+IMPACT+"\n"+AI+"\n"+REF, "email_scan", "review"),
    ("ICLR", "main", 9, "AI use statement\nNo tools used.\n"+REF, "ai", "pass"),
    ("ICLR", "main", 9, REF, "ai", "risk"),
    ("CVPR", "main", 8, REF+"\nLLM Usage Statement\nNo tools used.", "ai", "pass"),
    ("CVPR", "main", 8, REF, "ai", "risk"),
    ("NeurIPS", "main", 9, REF+"\nNeurIPS Paper Checklist\n1. Yes", "checklist", "pass"),
    ("NeurIPS", "main", 9, REF, "checklist", "risk"),
]


def check_case(path, case):
    venue, track, pages, tail, rule, expected = case
    fixture(path, venue, pages, tail)
    report = inspect_submission(path, venue, 2026 if venue == "NeurIPS" else 2027, paper_type=track)
    row = next(x for x in report["checks"] if x["rule"] == rule)
    return row["status"]


@pytest.mark.parametrize("case", CASES)
def test_changes(tmp_path, case):
    assert check_case(tmp_path / "test.pdf", case) == case[-1]


def test_wrong_size_metadata_and_private_data(tmp_path):
    path = fixture(tmp_path/"x.pdf", "ACL", 2, LIMITS+"\n"+REF, metadata="Private Name", size=(612, 792))
    d = inspect_submission(path, "ACL", 2027)
    issues = {c["rule"] for c in d["checks"] if c["status"] == "review"}
    assert {"paper_size", "metadata"} <= issues
    assert "Private Name" not in json.dumps(d)
    assert "Anonymous submission" not in json.dumps(d)
    append_pdf_notes({"desk_check": d, "ranking": {"clarity_source": "opening", "clarity_feedback": ["Repair transition."]}}, path)
    with pymupdf.open(path) as doc:
        notes = "".join(p.get_text() for p in doc)
        assert "Repair transition" in notes and "Desk check" in notes and "Policy sources" in notes


def test_wrong_track_or_year(tmp_path):
    path = fixture(tmp_path/"x.pdf", "ICML", 2, REF)
    for year, track in [(2026, "main"), (2027, "other"), (None, "main")]:
        d = inspect_submission(path, "ICML", year, paper_type=track)
        assert d["profile"] == "general" and not d["sources"]
        assert not any(c["rule"] in {"impact", "ai"} for c in d["checks"])
    with pytest.raises(ValueError):
        inspect_submission(path, "ICML", 2027, paper_type="short")


def test_strict_stops_before_fetch_or_model(tmp_path, monkeypatch):
    path = fixture(tmp_path/"x.pdf", "ICML", 8, REF)
    monkeypatch.setattr(cli, "_load_candidate", lambda *_: pytest.fail("must stop before evaluation"))
    base = ["--candidate", str(path), "--venue", "ICML", "--year", "2027"]
    assert cli.main(["evaluate", *base, "--strict-desk"]) == 2
    assert cli.main(["desk-check", *base]) == 0
    path.write_bytes(b"unreadable")
    assert cli.main(["desk-check", *base]) == 2


def test_text_and_empty_page_uncertainty(tmp_path):
    path = tmp_path/"paper.md"
    path.write_text(BODY)
    assert "risk" not in inspect_submission(path, "ACL", 2027)["counts"]
    pdf = fixture(tmp_path/"p.pdf", "ICML", 1, "")
    result = inspect_submission(pdf, "ICML", 2027)
    assert "risk" not in result["counts"] and result["main_pages"] is None


def test_openings_bound_and_remap():
    text = "# [Paper_72]\n## Title\nSecret\n## Abstract\nSee Paper_07.\n## Main Body\nBody.\n## Technical Appendix\nExtra."
    assert clarity_opening(text) == "See [redacted].\n\nBody."
    assert len(clarity_opening(text.replace("Body.", "Z"*5000))) == 4000
    assert not clarity_opening("Raw title and names.")

    class Dossier:
        def __init__(self, key):
            self.paper_key = key

        def render_for_comparison(self, aid, aspect):
            return f"{aid} {aspect}"

    ids = ["Paper_01", "Paper_02"]
    openings = {"first": "Apple", "second": "Orange"}
    spec = dict(anon_ids=ids, cohort_ordered_dossiers=[Dossier("second"), Dossier("first")], clarity_openings=openings)
    before = _render_v41_aspect_prefix(spec, "novelty", 2)
    prompt, sha = _render_v41_aspect_prefix(spec, "clarity", 2)
    assert prompt.index("Orange") < prompt.index("Paper_02 clarity") < prompt.index("Apple")
    openings["first"] = "Pear"
    assert _render_v41_aspect_prefix(spec, "clarity", 2)[1] != sha
    assert before == _render_v41_aspect_prefix(spec, "novelty", 2)
    openings["second"] = ""
    assert "Pear" not in _render_v41_aspect_prefix(spec, "clarity", 2)[0]
    with pytest.raises(ValueError, match="clarity edit"):
        _validate_stage_b_fork_payload({"ranking": ids, "clarity_feedback": {ids[0]: "Only one."}}, "clarity", ids)


def test_early_exempt_heading_cannot_hide_results(tmp_path):
    path = fixture(tmp_path / "submission.pdf", "ICML", 8, IMPACT+"\n9 Results\nMore results.\n"+AI+"\n"+REF)
    d = inspect_submission(path, "ICML", 2027)
    assert d["main_pages"] == 9
    assert {c["rule"]: c["status"] for c in d["checks"]}["length"] == "risk"


def test_redactions_and_unsafe_evidence_do_not_qualify():
    for body in ("Paper_24", "[REDACTED]", "[UNOBSERVABLE]", "Visit https://github.com/name/project"):
        assert not clarity_opening(f"## Abstract\n{body}\n## Main Body\n")
