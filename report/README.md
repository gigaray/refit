# report/: the paper and the slide deck (proposed)

**Status:** proposed by Abhi on 2026-11-28 for the team to agree in the PR review. Nothing here is decided until
Ronnie and Tamjid approve.

**Purpose:** one place for the team's written deliverables: the final report ("a report discussing limitations",
a P0 deliverable in the project plan §13) and the final presentation (plan §11, week 5). The plan is
`FPGA_RC_Project_Context_v3a.md`.

## Proposed layout

| Folder | Holds | Now |
|---|---|---|
| `proposal/` | the submitted project proposal, for reference (research question, MC / DC method, scope, work assignments) | `f26-AIAD-ReFIT-proposal-03d.docx.pdf` |
| `doc/` | the working draft of the report: Word (.docx), single column, edited with tracked changes | empty |
| `paper/` | the final report: the two-column version (.docx) and its exported PDF | empty |
| `slides/` | the final presentation (.pptx): a subset of the report, plus diagrams that suit slides better than the report | empty |
| `figures/` | figures for the report and slides, with the scripts that make them | empty |
| `website/` | **stretch goal:** the report as a web page, reusing its text and figures | empty |

"Report" and "paper" mean the same document here: `doc/` holds the draft, `paper/` the final two-column version.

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

1. **Formats (proposed by Abhi):** report in Word (.docx), first single column, then two columns (the proposal's
   layout); slides in PowerPoint (.pptx). No LaTeX, for time. Word and PowerPoint files are binary, so git shows no
   line-by-line changes: commit at milestones with a clear message.
2. **Who writes which section,** e.g. following the proposal's work assignments.
3. **The folder name** `report/`.
