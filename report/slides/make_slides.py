"""Make the starting ReFIT slide deck: a title slide and one title-only slide, 16:9.

Run from the repo root:
    pip install python-pptx            # once
    python report/slides/make_slides.py

Writes report/slides/f26-AIAD-ReFIT-slides.pptx. Refuses to overwrite it (the deck will be edited by hand in
PowerPoint) unless --force is given.

The slides use PowerPoint's own layouts ("Title Slide", "Title Only") with their placeholders, so the theme,
fonts and layouts can be changed later in PowerPoint (View > Slide Master) in one place.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu, Inches

OUT = Path(__file__).resolve().parent / "f26-AIAD-ReFIT-slides.pptx"
WIDE_W, HEIGHT = Inches(13.333), Inches(7.5)  # 16:9

TITLE = "FPGA-Accelerated Reservoir Computing for Temporal Inference"
SUBTITLE = (
    "Accuracy, Latency, and Resource Tradeoffs in Dynamic Sensing Systems\n"
    "Abhijit Rao · Tamjid H Khan · Ronnie Yin\n"
    "MECPS 295 · AI Accelerator Design · Fall 2026"
)
SECOND_TITLE = "Outline"


def widen_to_16x9(prs: Presentation) -> None:
    """python-pptx's built-in template is 4:3 (10 x 7.5 in). Make it 16:9 (13.333 x 7.5 in) and stretch every
    layout and master placeholder horizontally, so titles stay centered and full width.

    Layouts first: a layout placeholder without its own position inherits the master's, so all layout
    positions are read before the master is changed (otherwise they would be stretched twice).
    """
    if prs.slide_height != HEIGHT:
        raise SystemExit(f"unexpected template height {prs.slide_height} EMU; expected {HEIGHT} (7.5 in)")
    scale = WIDE_W / prs.slide_width
    layout_new = [(sh, Emu(int(sh.left * scale)), Emu(int(sh.width * scale)))
                  for layout in prs.slide_layouts for sh in layout.placeholders
                  if sh.left is not None and sh.width is not None]
    master_new = [(sh, Emu(int(sh.left * scale)), Emu(int(sh.width * scale)))
                  for sh in prs.slide_master.shapes
                  if sh.left is not None and sh.width is not None]
    for sh, left, width in layout_new + master_new:
        sh.left, sh.width = left, width
    prs.slide_width = WIDE_W


def layout(prs: Presentation, name: str):
    for lay in prs.slide_layouts:
        if lay.name == name:
            return lay
    raise SystemExit(f"layout {name!r} not found; have {[lay.name for lay in prs.slide_layouts]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help=f"overwrite {OUT.name} if it exists")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        raise SystemExit(f"{OUT} exists (it may have hand edits). Use --force to overwrite it.")

    prs = Presentation()
    widen_to_16x9(prs)

    s1 = prs.slides.add_slide(layout(prs, "Title Slide"))
    s1.shapes.title.text = TITLE
    s1.placeholders[1].text = SUBTITLE  # subtitle placeholder; "\n" makes separate paragraphs

    s2 = prs.slides.add_slide(layout(prs, "Title Only"))
    s2.shapes.title.text = SECOND_TITLE

    props = prs.core_properties
    props.title = TITLE
    props.author = "Abhijit Rao, Tamjid H Khan, Ronnie Yin"
    props.subject = "ReFIT final presentation, MECPS 295, Fall 2026"

    prs.save(OUT)

    # Self-check: reopen and list what was written.
    check = Presentation(OUT)
    w_in, h_in = check.slide_width / 914400, check.slide_height / 914400
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes), {len(check.slides)} slides, {w_in:.3f} x {h_in:.3f} in")
    for i, slide in enumerate(check.slides, 1):
        print(f"  slide {i} [{slide.slide_layout.name}]: {slide.shapes.title.text_frame.text.splitlines()[0]}")


if __name__ == "__main__":
    main()
