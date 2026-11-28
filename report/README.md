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
| `paper/` | the final report: source files and the exported PDF | empty (format to decide) |
| `slides/` | the final presentation | empty (format to decide) |
| `figures/` | figures for the paper and slides, with the scripts that make them | empty |

## Proposed rules

- **Numbers come from committed files.** Every number and figure is taken from a file in the repo, for example
  `results/mc/`, `results/reports/top/`, `results/reports/board/`, `results/numerics/`, `rc/esn/`. Each figure's
  script sits next to it in `figures/`, so anyone can regenerate it.
- **Label where and how each number was measured** (plan §9): the machine (this laptop, Ronnie's PC, Colab, the
  KR260 board) and the kind (HLS estimate, co-simulation, post-implementation report, board measurement).
- **Claims stay within the research question:** compare and contrast RC and RNN, not RC superiority; no
  whole-system energy-saving claims without comparable power measurements (plan §4, §9).

## To decide in the review

1. **Format of the paper:** LaTeX (Overleaf can sync with this GitHub repo), Markdown, or Word. Text formats
   (LaTeX, Markdown) show changes line by line in git; Word files are binary and do not.
2. **Format of the slides:** PowerPoint, Google Slides (exported PDF here), or LaTeX Beamer.
3. **Who writes which section,** e.g. following the proposal's work assignments.
4. **The folder name** `report/`.
