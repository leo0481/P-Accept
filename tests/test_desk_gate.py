"""End-to-end desk decisions on controlled PDFs. Labels are specified before extraction."""
from pathlib import Path

import pymupdf
import pytest

from p_accept.desk import inspect_submission


# Independent fixture definitions, not read from the production policy table.
TRACKS = [
    ("ACL", 2027, "long", 8, "limitations", "Limitations"),
    ("ACL", 2027, "short", 4, "limitations", "Limitations"),
    ("ICML", 2027, "main", 8, "impact", "Impact Statement"),
    ("ICML", 2027, "main", 8, "ai", "AI Disclosure Statement"),
    ("ICLR", 2027, "main", 9, "ai", "AI use statement"),
    ("CVPR", 2027, "main", 8, "ai", "LLM Usage Statement"),
    ("NeurIPS", 2026, "main", 9, "checklist", "NeurIPS Paper Checklist"),
]
VALID = ("at_limit", "below_limit", "all_caps", "split_heading", "number_only_line", "inline_body",
         "mixed_last_page", "running_header")
INVALID = ("over_limit", "mixed_overflow", "missing", "empty", "placeholder", "bracketed_todo",
           "body_mention", "missing_and_long")


def case_text(track, variant):
    venue, year, kind, limit, rule, heading = track
    prose = {
        "limitations": "We only evaluated short queries in English.",
        "impact": "Search errors could hide relevant documents.",
        "ai": "No generative tools were used in this study.",
        "checklist": "1. Yes. We state the scope of our claims in Section 1.",
    }[rule]
    refs = "References\n[1] A prior comparison of retrieval systems."
    extra = ""
    if venue == "ICML":
        extra = ("Impact Statement\nWe discuss retrieval errors.\n" if rule == "ai" else
                 "AI Disclosure Statement\nNo generative tools were used.\n")
    pages = limit + int(variant in ("over_limit", "missing_and_long", "header_long")) - int(variant == "below_limit")
    body = [f"Section {n}\nWe evaluate retrieval under partial matches. Results cover three query types.\n{n}"
            for n in range(1, pages + 1)]
    if variant == "all_caps":
        heading = heading.upper()
    elif variant in ("split_heading", "header_split", "header_long"):
        heading = heading.replace(" ", "\n", 1) if " " in heading else "6.  " + heading
    elif variant == "number_only_line":
        heading = "6\n" + heading
    if variant == "empty":
        prose = ""
    elif variant == "placeholder":
        prose = "TBD"
    elif variant == "bracketed_todo":
        prose = "[TODO: fill in before submission]"
    section = heading + (" — " if variant == "inline_body" else "\n") + prose + "\n"
    if variant in ("missing", "missing_and_long", "body_mention"):
        section = ""
    if variant == "body_mention":
        body[0] += f"\nSee the {heading} in the template for instructions."
    tail = extra + section + refs
    if venue in ("CVPR", "NeurIPS"):
        tail = refs + "\n" + section
    if variant == "mixed_last_page":
        body[-1] += "\n" + tail
    else:
        body.append(("A final result from our experiment.\n" if variant == "mixed_overflow" else "") + tail)
    if variant in ("running_header", "header_split", "header_long"):
        body = ["Anonymous manuscript under review\n" + text for text in body]
    if variant in ("over_limit", "mixed_overflow", "header_long"):
        expected = {"length"}
    elif variant == "missing_and_long":
        expected = {"length", rule}
    else:
        expected = {rule} if variant in INVALID else set()
    return body, expected


def trial(path: Path, track, variant):
    venue, year, kind, _, _, _ = track
    pages, expected = case_text(track, variant)
    with pymupdf.open() as pdf:
        for text in pages:
            page = pdf.new_page(width=595 if venue == "ACL" else 612, height=842 if venue == "ACL" else 792)
            page.insert_text((80, 101), text.replace("—", "-"), fontsize=10)
        pdf.save(path)
    desk = inspect_submission(path, venue, year, paper_type=kind)
    return expected, {item["rule"] for item in desk["checks"] if item["status"] == "risk"}


@pytest.mark.parametrize("track", TRACKS, ids=[f"{t[0]}-{t[2]}-{t[4]}" for t in TRACKS])
@pytest.mark.parametrize("variant", VALID + INVALID + ("header_split", "header_long"))
def test_gate(tmp_path, track, variant):
    expected, actual = trial(tmp_path / "submission.pdf", track, variant)
    assert actual == expected


@pytest.mark.parametrize("outcome", ["Pass", "Desk Reject", "Review", "Unreadable"])
def test_card_is_one_page_and_score_free_without_chrome(tmp_path, monkeypatch, outcome):
    from p_accept import cli, pdf_report
    monkeypatch.setattr(pdf_report, "_find_chrome_binary", lambda: None)
    candidate, output = tmp_path / "draft.pdf", tmp_path / "check.pdf"
    trial(candidate, TRACKS[3], "missing_and_long" if outcome == "Desk Reject" else "at_limit")
    if outcome == "Unreadable":
        candidate.write_bytes(b"not a PDF")
    year = "2025" if outcome == "Review" else "2027"
    rc = cli.main(["desk-check", "--candidate", str(candidate), "--out", str(output),
                   "--venue", "ICML", "--year", year])
    assert rc == (2 if outcome == "Unreadable" else 0)
    with pymupdf.open(output) as doc:
        assert len(doc) == 1
        text = " ".join(doc[0].get_text().split())
        assert outcome in text and "No model tokens" in text
        assert "Acceptance Probability" not in text
        assert ("--ignore-desk-warning" in text) == (outcome == "Desk Reject")


def test_submission_check_shares_print_template(tmp_path):
    from p_accept import desk_warning, pdf_report
    path = tmp_path / "sample.pdf"
    trial(path, TRACKS[3], "missing")
    desk = inspect_submission(path, "ICML", 2027)
    html = desk_warning._html(desk_warning._card(desk))
    assert pdf_report.report_styles(is_zh=False, has_stage2=False) in html
    assert 'class="review-card"' in html and 'class="top-rule"' in html
    assert "Desk Reject" in html and "AI Disclosure Statement" in html
