# report/: the paper and the slide deck (proposed)

**Status:** proposed by Abhi on 2026-11-28 for the team to agree in the PR review.

**Purpose:** one place for the team's written deliverables: the final report ("a report discussing limitations",
a P0 deliverable in the project plan §13) and the final presentation (plan §11, week 5). The plan is
`FPGA_RC_Project_Context_v3a.md`.

## Proposed layout

| Folder | Holds | Now |
|---|---|---|
| `proposal/` | the submitted project proposal, for reference (research question, MC / DC method, scope, work assignments) | `f26-AIAD-ReFIT-proposal-03d.docx.pdf` |
| `doc/` | the working draft of the report: Word (.docx), two columns (the proposal's layout), edited with tracked changes | `f26-AIAD-ReFIT-report.docx` (section headings), `make_report_headings.py` |
| `paper/` | the final report (.docx) and its exported PDF | empty |
| `slides/` | the presentation (.pptx): a subset of the report, plus diagrams that suit slides better than the report | `f26-AIAD-ReFIT-slides.pptx` (9 slides, titles only), `make_slides.py` |
| `figures/` | figures for the report and slides, with the scripts that make them | empty |
| `website/` | **stretch goal:** the report as a web page, reusing its text and figures | empty |

"Report" and "paper" mean the same document here: `doc/` holds the draft, `paper/` the final two-column version.

## Workflow

### 1. Starting files (done once, 2026-11-28)

Two scripts made the starting files. They have been run; **do not run them again**. Each refuses to overwrite
hand edits: `make_report_headings.py` stops if the headings are already there, and `make_slides.py` stops if
the deck exists. **Never run `make_slides.py --force`:** it would replace the deck, theme and all slides
included, with the two-slide starting deck.

| Script (from the repo root) | What it made | Needs |
|---|---|---|
| `python report/doc/make_report_headings.py` | `doc/f26-AIAD-ReFIT-report.docx`: the report's section headings. The file started as a copy of the proposal's .docx (fonts and two-column layout already set); the script kept the proposal's text under the matching new headings and dropped its Timeline and Work Assignments | `pip install python-docx` |
| `python report/slides/make_slides.py` | `slides/f26-AIAD-ReFIT-slides.pptx`: a title slide and one title-only slide, 16:9. Since then edited in PowerPoint (theme "Lines", slides 3–9) | `pip install python-pptx` |

### 2. Editing

- **The .docx and .pptx files are the source now.** Edit them directly in Word and PowerPoint.
- **Word: turn on Track Changes** (Review → Track Changes), and use comments for questions, so everyone can see
  what changed and who changed it.
- **One person edits a file at a time.** Word and PowerPoint files are binary: git cannot merge two people's
  edits to the same file. Pull before you start, say in the team chat which file you are editing, and commit
  and push when you stop.
- **Commit at milestones,** with a message that says what changed (e.g. "report: section 4 tables filled";
  "slides: results slides 8–9"). git cannot show line-by-line changes for these files.
- **Fonts:** the deck uses the "Lines" theme fonts (Univers Condensed, Arial Nova Light). Where they are not
  installed (e.g. Google Slides, LibreOffice), similar fonts are substituted and line breaks can move.

### 3. Changes made with Claude (Claude Code, for Abhi)

- Claude **reads** the .docx and .pptx directly (text, tracked changes, comments, slide titles and layouts).
- Claude **does not repack** these files. Its changes come either as text to paste in, or as a small script
  that edits the **existing** file in place (never regenerates it). Abhi runs such scripts; Claude does not run
  scripts in this project.

### 4. Final versions

- `paper/`: the final report, plus its PDF (Word: File → Save As → PDF).
- `slides/`: the deck, plus a PDF export for sharing.

## Proposed sections of the report

Abstract · Introduction · Preliminaries / Background · Method / System / Approach · Evaluation / Experiments ·
Results / Discussion · Applications · Future Work · Conclusion · Acknowledgements · References · GenAI statement.

Notes so far:
- **Preliminaries / Background** includes the UCI HAR dataset, and the framing: human movement can be modeled and
  analyzed as a dynamical system; a reservoir is itself a dynamical system, which suits RC to robotics, soft
  robotics in particular (references to be added).

## Proposed rules

- **Numbers come from committed files.** Every number and figure is taken from a file in the repo, for example
  `results/mc/`, `results/reports/top/`, `results/reports/board/`, `results/numerics/`, `rc/esn/`. Each figure's
  script sits next to it in `figures/`, so anyone can regenerate it.
- **Label where and how each number was measured** (plan §9): the machine (this laptop, Ronnie's PC, Colab, the
  KR260 board) and the kind (HLS estimate, co-simulation, post-implementation report, board measurement).
- **Claims stay within the research question:** compare and contrast RC and RNN, not RC superiority; no
  whole-system energy-saving claims without comparable power measurements (plan §4, §9).

## To decide in the review

1. **Formats (proposed by Abhi):** report in Word (.docx), starting from the proposal's two-column layout;
   slides in PowerPoint (.pptx). No LaTeX, for time. See "Workflow" above for working with binary files in git.
2. **Who writes which section,** e.g. following the proposal's work assignments.
3. **The folder name** `report/`.
