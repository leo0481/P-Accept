"""Local, score-free warning page for the submission gate."""

from __future__ import annotations

from html import escape
from typing import Any

import pymupdf


TITLE = "Desk rejection warning"
PAUSE = "Review paused before peer search. No model tokens used."
NOTE = "These findings may lead to desk rejection. Only the venue can decide. Check the original PDF for possible extraction errors."
FIX = "Correct any issues in your manuscript and run the check again."
CONTINUE = (
    "If the paper meets the requirements, choose Continue anyway in the app or rerun "
    "the same evaluation with --ignore-desk-warning. Remove --strict-desk if present. "
    "Continuing uses your configured model and keeps these findings in the report."
)


def _content(desk: dict[str, Any]) -> tuple[str, list[str]]:
    label = " ".join(str(desk[k]) for k in ("venue", "year", "paper_type") if desk[k])
    return label, [item["detail"] for item in desk["checks"] if item["status"] == "risk"]


def warning_markdown(desk: dict[str, Any]) -> str:
    label, risks = _content(desk)
    return "\n\n".join([
        f"# {TITLE}", escape(label), PAUSE, NOTE, "## Check before submitting",
        "\n".join(f"- {escape(item)}" for item in risks),
        "## What to do next", FIX, CONTINUE,
    ]) + "\n"


def warning_pdf(desk: dict[str, Any]) -> bytes:
    """One self-contained A4 page. Only rule messages appear, never manuscript text."""
    label, risks = _content(desk)
    ink, muted, rust = "#142e43", "#3f596d", "#a53b1d"
    rows = "".join(
        f'<div style="margin-bottom:11pt"><b style="color:{rust}">{i:02d} &nbsp;</b>{escape(item)}</div>'
        for i, item in enumerate(risks, 1)
    )
    html = f"""
    <div style="font-family:sans-serif;color:{ink};line-height:1.38">
      <div style="font-size:10pt;color:{muted}"><b>P-ACCEPT</b> &nbsp; / &nbsp; SUBMISSION CHECK &nbsp; / &nbsp; {escape(label)}</div>
      <div style="margin-top:24pt;color:{rust};font-size:26pt"><b>{TITLE}</b></div>
      <div style="margin:10pt 0 12pt;padding:12pt;background:#fff1e5;color:{rust}"><b>{PAUSE}</b></div>
      <div style="color:{muted}">{NOTE}</div>
      <h3>Check before submitting</h3>
      {rows}
      <div style="margin-top:22pt;padding:16pt;background:#edf5f7">
        <b>Fix and recheck</b>
        <div style="margin:4pt 0 14pt">{FIX}</div>
        <b>Continue anyway</b>
        <div style="margin-top:4pt">{CONTINUE}</div>
      </div>
    </div>"""
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        page.draw_rect((0, 0, 595, 8), color=None, fill=(0.65, 0.23, 0.11))
        page.insert_htmlbox((44, 42, 551, 786), html, css="body{font-size:12pt;margin:0}")
        page.draw_line((44, 793), (551, 793), color=(0.77, 0.83, 0.87))
        page.insert_text((44, 813), "LOCAL CHECK    /    No acceptance score generated", fontsize=9,
                         color=(0.25, 0.35, 0.43))
        doc.subset_fonts()
        return doc.tobytes(garbage=4, deflate=True)
