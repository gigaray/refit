"""Turn the copied proposal (report/doc/f26-AIAD-ReFIT-report.docx) into the report's section skeleton.

Run from the repo root:
    pip install python-docx            # once
    python report/doc/make_report_headings.py

Edits the .docx in place. It refuses to run twice: it stops if the file already has the report headings.
The proposal's original .docx and PDF stay unchanged (report/proposal/ has the PDF).

What it does (fonts, two-column layout, title block, abstract, CCS concepts, keywords, references and the GenAI
statement are kept as they are):

    proposal                              report
    1  Introduction and Motivation   ->   1  Introduction                (text and 1.1 Research question kept)
    2  Related Work                  ->   2  Preliminaries / Background  (text kept)
    3  Proposed approach             ->   3  Method / System / Approach  (3.1 MC, 3.2 DC and Figure 1 kept)
    3.3 Evaluation and Scope         ->   4  Evaluation / Experiments    (its text kept, the subheading dropped)
    4  Tentative Timeline            ->   deleted
    5  Work Assignments              ->   deleted
                                          5  Results / Discussion        (new, empty)
                                          6  Applications                (new, empty)
                                          7  Future Work                 (new, empty)
                                          8  Conclusion                  (new, empty)
                                          ACKNOWLEDGMENTS                (new, empty; styled like REFERENCES)
    REFERENCES, GenAI Statement      ->   kept

The proposal's headings are formatted by hand (no Word heading styles): every numbered heading is a copy of the
"1  Introduction and Motivation" paragraph, so all eight look the same.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

DOCX = Path(__file__).resolve().parent / "f26-AIAD-ReFIT-report.docx"
W14 = "{http://schemas.microsoft.com/office/word/2010/wordml}"

NUMBERED = [
    (1, "Introduction"),
    (2, "Preliminaries / Background"),
    (3, "Method / System / Approach"),
    (4, "Evaluation / Experiments"),
    (5, "Results / Discussion"),
    (6, "Applications"),
    (7, "Future Work"),
    (8, "Conclusion"),
]


def norm(text: str) -> str:
    return " ".join(text.split())


def find(doc, pred, what: str) -> Paragraph:
    hits = [p for p in doc.paragraphs if pred(norm(p.text))]
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one paragraph for {what!r}, found {len(hits)}; file not changed")
    return hits[0]


def clean_copy(p: Paragraph):
    """Deep copy of a paragraph without the ids Word expects to be unique (paraId/textId, bookmarks)."""
    el = copy.deepcopy(p._p)
    for attr in (W14 + "paraId", W14 + "textId"):
        el.attrib.pop(attr, None)
    for tag in ("w:bookmarkStart", "w:bookmarkEnd"):
        for b in el.findall(".//" + qn(tag)):
            b.getparent().remove(b)
    return el


def set_runs(el, parent, first: str | None, last: str, drop_middle: bool = False):
    """Set the text of the first and last runs; optionally remove the runs in between."""
    runs = Paragraph(el, parent).runs
    if not runs:
        raise SystemExit("template paragraph has no runs; file not changed")
    if drop_middle:
        for r in runs[1:]:
            el.remove(r._r)
        runs[0].text = last
        return el
    if first is not None:
        runs[0].text = first
    runs[-1].text = last
    return el


def replace(old: Paragraph, new_el) -> None:
    old._p.addprevious(new_el)
    old._p.getparent().remove(old._p)


def main() -> None:
    doc = Document(DOCX)
    if any("Preliminaries / Background" in norm(p.text) for p in doc.paragraphs):
        raise SystemExit(f"{DOCX.name} already has the report headings; nothing to do")

    # Locate everything before changing anything (all must be found exactly once).
    h1 = find(doc, lambda t: t.startswith("1") and t.endswith("Introduction and Motivation"), "1 Introduction and Motivation")
    h2 = find(doc, lambda t: t.startswith("2") and t.endswith("Related Work"), "2 Related Work")
    h3 = find(doc, lambda t: t.startswith("3") and t.endswith("Proposed approach"), "3 Proposed approach")
    sub_eval = find(doc, lambda t: t == "Evaluation and Scope", "Evaluation and Scope")
    scope = find(doc, lambda t: t.startswith("Project Scope:"), "Project Scope: ...")
    h_timeline = find(doc, lambda t: t.startswith("4") and t.endswith("Tentative Timeline"), "4 Tentative Timeline")
    refs = find(doc, lambda t: t == "REFERENCES", "REFERENCES")
    body_tmpl = find(doc, lambda t: t.startswith("Time-series inference is important"), "first Introduction paragraph")
    parent = h1._parent

    def heading(n: int, title: str):
        return set_runs(clean_copy(h1), parent, str(n), title)

    def empty_body():
        return set_runs(clean_copy(body_tmpl), parent, None, "", drop_middle=True)

    # Delete "4 Tentative Timeline" through the end of "5 Work Assignments" (everything up to REFERENCES).
    doomed, el = [], h_timeline._p
    while el is not None and el is not refs._p:
        if el.find(".//" + qn("w:sectPr")) is not None:
            raise SystemExit("a section break lies between Timeline and REFERENCES; file not changed")
        doomed.append(el)
        el = el.getnext()
    if el is None:
        raise SystemExit("REFERENCES does not follow the Timeline section; file not changed")

    titles = dict(NUMBERED)
    replace(h1, heading(1, titles[1]))
    replace(h2, heading(2, titles[2]))
    replace(h3, heading(3, titles[3]))
    replace(sub_eval, heading(4, titles[4]))
    for e in doomed:
        e.getparent().remove(e)

    anchor = scope._p
    for n in (5, 6, 7, 8):
        h, b = heading(n, titles[n]), empty_body()
        anchor.addnext(h)
        h.addnext(b)
        anchor = b

    ack = set_runs(clean_copy(refs), parent, None, "ACKNOWLEDGMENTS", drop_middle=True)
    refs._p.addprevious(ack)
    ack.addnext(empty_body())

    tmp = DOCX.with_name(DOCX.stem + ".tmp.docx")
    doc.save(tmp)
    os.replace(tmp, DOCX)

    # Self-check: reopen and print the outline.
    check = Document(DOCX)
    wanted = {f"{n} {t}" for n, t in NUMBERED} | {"ACKNOWLEDGMENTS", "REFERENCES", "GenAI Statement", "ABSTRACT",
                                                   "CCS CONCEPTS", "KEYWORDS"}
    print(f"updated {DOCX} ({DOCX.stat().st_size:,} bytes, {len(check.paragraphs)} paragraphs, "
          f"deleted {len(doomed)} proposal paragraphs). Outline:")
    for p in check.paragraphs:
        t = norm(p.text)
        sub = p._p.find(".//" + qn("w:numPr")) is not None and p.runs and any(r.bold for r in p.runs)
        if t in wanted or (sub and len(t) < 60):
            print(f"  {'   ' if sub else ''}{t}")


if __name__ == "__main__":
    main()
