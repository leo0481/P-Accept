"""Conservative ICML 2027 reference checks from visible PDF text and positions."""

import re
import unicodedata

_YEAR = r"(?:18|19|20)\d{2}[a-z]?"
_NAME = r"(?:[A-ZÀ-Þ][^\W\d_]*(?:[-'’][^\W\d_]+)*)"
_CITE = re.compile(
    rf"\b({_NAME})(?: et al\.| (?:&|and) {_NAME})?(?:,\s*|\s*\()({_YEAR}(?:,\s*{_YEAR})*)\b"
)
_AUTHOR = re.compile(r"^((?:[\w'’\-]{1,24} ){0,3}[^\W\d_][\w'’\-]{0,40}),\s*[A-ZÀ-Þ]\.")
_NUMBER = re.compile(r"^(?:\[\d+\]|\d{1,3}[.)]\s)")
_END = re.compile(r"^(?:appendi(?:x|ces)\b|supplement(?:ary material)?$|[A-Z]\.\s+[A-Z])", re.I)
_UNRESOLVED = re.compile(r"\[\s*\?+\s*\]|\(\s*\?+\s*\)|[;(]\s*\?+\s*[;)]|\\cite[pt]?\{[^}]+\}|(?<!\w)\?{2,}(?!\w)")


def _name_key(name: str) -> str:
    # Cope with extracted accent marks and name particles without exposing surnames.
    ascii_base = unicodedata.normalize("NFKD", name.split()[-1].casefold())
    return "".join(c for c in ascii_base if c.isalpha())


def _join(lines):
    return " ".join(re.sub(r"(?<=\w)-\n(?=\w)", "", "\n".join(lines)).split())


def _entries(rows):
    """Group wrapped lines by author initials, independent of indentation errors."""
    entries = []
    offsets = []
    for x, line in rows:
        author = _AUTHOR.match(line)
        # A justified line can be split into several spans far from the column edge.
        if author and (x < 100 or 295 < x < 350):
            entries.append((author[1], [line]))
        elif entries:
            entries[-1][1].append(line)
            margin = 55.4 if x < 295 else 307.4
            if -4 < x - margin < 40:
                offsets.append(x - margin)
    return entries, offsets


def check_references(rows: list[tuple[float, str]], heading, add):
    """Return only counts and advice. Ambiguous matches should never block review."""
    start = next((i for i, (_, line) in enumerate(rows)
                  if (m := heading.fullmatch(line)) and m.lastgroup == "references"), len(rows))
    body = _join(line for _, line in rows[:start])
    refs = []
    for x, line in rows[start + 1:]:
        if _END.match(line) or heading.fullmatch(line):
            break
        refs.append((x, line))

    problems = []
    if _UNRESOLVED.search(body):
        problems.append("Resolve citation placeholders and rebuild the PDF.")
    numbered = sum(bool(_NUMBER.match(line)) for _, line in refs)
    if numbered >= 2 or (numbered and re.search(r"\[\d+\]", body)):
        problems.append("Replace numbered references with ICML author–year citations.")
    if problems:
        add("reference_format", "risk", " ".join(problems))
        return
    if start == len(rows) or not refs:
        add("reference_format", "review", "No readable bibliography found. Check the References section.")
        return

    entries, offsets = _entries(refs)
    issues = []
    if heading.fullmatch(rows[start][1])["num"]:
        issues.append("use an unnumbered heading")
    if numbered:
        issues.append("check reference numbering")
    if not entries:
        issues.append("check author names and publication years")
    if offsets and sum(abs(x - 10) > 2.5 for x in offsets) * 2 >= len(offsets):
        issues.append("use 10 pt hanging indents")

    keys = []
    for author, lines in entries:
        # The official style normally prints the year after the title, before any URL.
        text = re.split(r"\b(?:https?://|doi:|URL )", _join(lines), maxsplit=1)[0]
        years = re.findall(rf"\b{_YEAR}\b", text)
        if years:
            keys.append((_name_key(author), years[-1]))
    if len(keys) != len(entries):
        issues.append("check missing publication years")
    if len(set(keys)) != len(keys):
        issues.append("check ambiguous author–year pairs")
    if keys != sorted(keys):
        issues.append("check alphabetical order and dates")
    cited = {(_name_key(name), year) for name, years in _CITE.findall(body)
             for year in re.findall(_YEAR, years)}
    if not cited:
        issues.append("check author–year citations")
    else:
        missing = cited.difference(keys)
        if missing:
            issues.append(f"unmatched citations ({len(missing)})")
        unmatched = set(keys) - cited
        if unmatched:
            issues.append(f"unmatched references ({len(unmatched)})")
    for group in re.findall(r"\(([^()]{1,500})\)", body):
        if ";" in group:
            years = [year for _, dates in _CITE.findall(group) for year in re.findall(_YEAR, dates)]
            if years != sorted(years):
                issues.append("order grouped citations by year")
                break
    if issues:
        advice = ". ".join(s[0].upper() + s[1:] for s in issues)
        add("reference_format", "review", f"Verify the bibliography. {advice}.")
    else:
        add("reference_format", "pass", f"Matched {len(entries)} references to author–year citations. No obvious format issues.")
