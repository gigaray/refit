"""Diagrams for the ReFIT report, redrawn in the style of the data figures (one column, 3.3 in).

Adapted from the ESN-Anatomy page (https://claude.ai/artifact/B3gAmyHoKGz8Ht1aWBvwXx), Figures 1,
5 and 8. Grayscale on purpose: in the report, color always means a model (make_figures.py), so
here trained weights are near-black and thick, fixed weights mid-grey and thin.

Run from the repo root:
    python report/figures/make_diagrams.py

Writes report/figures/fig_esn_network, fig_unrolled and fig_fpga_step (.png at 300 dpi and .pdf),
overwriting only its own outputs. Uses the style of make_figures.py (imported from it).
report/doc/make_report_draft2.py inserts the PNGs as Figures 2-4. Needs matplotlib.
"""
import math
import sys
import time

from make_figures import INK, INK2, LIGHT, MUTED, NEUTRAL, W, save, style  # sets the Agg backend

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

TRAINED, FIXED = INK, NEUTRAL      # line colors
LW_T, LW_F = 1.2, 0.6              # line widths: trained, fixed
FS, FS_S = 6.5, 5.5                # font sizes: labels, small labels
UNIT = W / 10                      # every diagram is 10 units wide
PALE = "#f4f3f0"                   # fill for the weights box


# ---------------------------------------------------------------- helpers

def canvas(height_units):
    fig = plt.figure(figsize=(W, UNIT * height_units))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, height_units)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, trained=False, bold=False, fs=FS, fill="white"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.08",
                                linewidth=LW_T if trained else 0.6,
                                edgecolor=TRAINED if trained else INK2, facecolor=fill, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", zorder=4, linespacing=1.15)


def arrow(ax, x0, y0, x1, y1, trained=False, ls="-", color=None, lw=None):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=2,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=6, shrinkA=0, shrinkB=0,
                                color=color or (TRAINED if trained else FIXED),
                                lw=lw or (LW_T if trained else LW_F), linestyle=ls))


def line(ax, xs, ys, trained=False, ls="-", color=None, lw=None):
    ax.plot(xs, ys, color=color or (TRAINED if trained else FIXED),
            lw=lw or (LW_T if trained else LW_F), linestyle=ls, solid_capstyle="round", zorder=2)


def small(ax, x, y, text, ha="center", va="center", color=INK2):
    ax.text(x, y, text, ha=ha, va=va, fontsize=FS_S, color=color)


def key(ax, x, y):
    """Trained / fixed key, drawn in data coordinates."""
    for i, (label, trained) in enumerate((("trained", True), ("fixed (never trained)", False))):
        x0 = x + i * 1.7
        line(ax, [x0, x0 + 0.45], [y, y], trained=trained)
        small(ax, x0 + 0.55, y, label, ha="left")


# ---------------------------------------------------------------- Figure 2

def fig_esn_network():
    """One time step of the leaky reservoir as a network (ESN-Anatomy Figure 1)."""
    H = 6.4
    fig, ax = canvas(H)
    ys = [0.75 + i * 0.92 for i in range(6)][::-1]          # 6 rows, top to bottom
    inputs = ["total_acc x", "total_acc y", "total_acc z", "body_gyro x", "body_gyro y",
              "body_gyro z"]
    classes = ["walking", "upstairs", "downstairs", "sitting", "standing", "lying"]
    cx, cy, R, ring, n = 5.0, 3.05, 1.85, 1.3, 10

    # inputs and W_in (fixed): every input reaches every unit
    hub_x = cx - R - 0.35
    for y, name in zip(ys, inputs):
        ax.add_patch(Circle((1.75, y), 0.11, fill=False, ec=INK2, lw=0.6, zorder=3))
        small(ax, 1.55, y, name, ha="right", color=INK)
        line(ax, [1.86, hub_x], [y, cy])
    arrow(ax, hub_x, cy, cx - R, cy)
    small(ax, 2.1, 5.85, "W_in (64 × 6)", ha="left")

    # reservoir: n of the 64 units on a ring, all-to-all W_res (fixed)
    ax.add_patch(Circle((cx, cy), R, fill=False, ec=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1))
    pts = [(cx + ring * math.cos(math.pi / 2 + 2 * math.pi * k / n),
            cy + ring * math.sin(math.pi / 2 + 2 * math.pi * k / n)) for k in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            line(ax, [pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color=LIGHT, lw=0.35)
    for p in pts:
        ax.add_patch(Circle(p, 0.14, fc="white", ec=INK2, lw=0.6, zorder=3))
    small(ax, cx, cy + R + 0.22, "reservoir: 64 leaky tanh units (10 drawn)", va="bottom")
    small(ax, cx, cy - R - 0.18, "W_res (64 × 64): every unit hears all 64", va="top")

    # readout W_out (trained), from the final state x[128] to the 6 classes
    for y, name in zip(ys, classes):
        line(ax, [cx + R, 8.15], [cy, y], trained=True, lw=0.9)
        ax.add_patch(Circle((8.26, y), 0.11, fc="white", ec=TRAINED, lw=0.9, zorder=3))
        small(ax, 8.46, y, name, ha="left", color=INK)
    small(ax, 7.45, 5.85, "W_out (6 × 64), reads x[128]", color=INK)

    key(ax, 0.1, H - 0.15)
    save(fig, "fig_esn_network")


# ---------------------------------------------------------------- Figure 3

def unrolled_row(ax, y, s, title, trained_rec, w_rec, w_in):
    bw, bh = 0.85, 0.6
    ax.text(0.0, y + 1.05, title, ha="left", va="center", fontsize=FS, color=INK,
            fontweight="bold")
    small(ax, 0.0, y, f"{s}[0] = 0", ha="left")
    cols = [(1.75, "1"), (3.0, "2"), (4.25, "3"), (6.2, "128")]
    arrow(ax, 0.98, y, cols[0][0] - bw / 2, y, trained=trained_rec)
    for i, (c, t) in enumerate(cols):
        box(ax, c, y, bw, bh, f"{s}[{t}]", fs=FS_S)
        arrow(ax, c, y - 0.95, c, y - bh / 2, trained=trained_rec)   # input weights
        small(ax, c, y - 1.05, f"u[{t}]", va="top")
        if i < 2:
            arrow(ax, c + bw / 2, y, cols[i + 1][0] - bw / 2, y, trained=trained_rec)
    arrow(ax, 4.25 + bw / 2, y, 4.98, y, trained=trained_rec)
    ax.text(5.2, y, "…", ha="center", va="center", fontsize=FS, color=INK2)
    arrow(ax, 5.42, y, 6.2 - bw / 2, y, trained=trained_rec)
    small(ax, 2.375, y + 0.1, w_rec, va="bottom")
    small(ax, 1.83, y - 0.65, w_in, ha="left")
    # readout (trained in both models) and argmax
    box(ax, 7.7, y, bw, bh, "z (6)", trained=True, fs=FS_S)
    arrow(ax, 6.2 + bw / 2, y, 7.7 - bw / 2, y, trained=True)
    small(ax, 6.95, y + 0.1, "W_out", va="bottom", color=INK)
    arrow(ax, 7.7 + bw / 2, y, 8.85, y, color=INK2, lw=0.6)
    small(ax, 8.49, y + 0.1, "argmax", va="bottom")
    ax.text(8.95, y, "class", ha="left", va="center", fontsize=FS, color=INK)


def fig_unrolled():
    """The leaky ESN and the vanilla RNN unrolled over one window (ESN-Anatomy Figure 5)."""
    H = 6.6
    fig, ax = canvas(H)
    unrolled_row(ax, 4.35, "x", "Leaky ESN: only W_out is trained (ridge, one solve)",
                 trained_rec=False, w_rec="W_res", w_in="W_in")
    small(ax, 0.0, 4.35 + 0.72, "each step also keeps (1 − a) of the previous state",
          ha="left")
    line(ax, [0, 10], [2.85, 2.85], color=LIGHT, lw=0.5)
    unrolled_row(ax, 1.35, "h", "Vanilla RNN: every weight is trained (BPTT)",
                 trained_rec=True, w_rec="W_rec", w_in="W_x")
    key(ax, 0.0, H - 0.2)
    save(fig, "fig_unrolled")


# ---------------------------------------------------------------- Figure 4

def fig_fpga_step():
    """One leaky-ESN step as the FPGA IP computes it (ESN-Anatomy Figure 8)."""
    H = 5.0
    fig, ax = canvas(H)
    y, bh = 2.9, 0.85
    blocks = [(0.65, 1.3, "u[t]\n6 × <16,5>", False),
              (2.55, 1.9, "MAC array\n4,480 per step", False),
              (4.55, 1.5, "tanh table\n513 entries", False),
              (6.45, 1.7, "leak: shift\n(x̃ − x) >> k", True),
              (8.45, 1.7, "state x[t]\n64 × <16,2>", False)]
    for x, w, text, bold in blocks:
        box(ax, x, y, w, bh, text, bold=bold, fs=FS_S + 0.3)
    for (x0, w0, *_), (x1, w1, *_) in zip(blocks, blocks[1:]):
        arrow(ax, x0 + w0 / 2, y, x1 - w1 / 2, y, color=INK2, lw=0.7)
    small(ax, 5.45, y + 0.1, "x̃", va="bottom")

    # weights: constants compiled into the IP
    box(ax, 2.55, 4.45, 4.6, 0.7, "weights: 4,934 constants in the IP\n"
                                  "W_in, W_res, b_res, W_out, b_out", fs=FS_S, fill=PALE)
    arrow(ax, 2.55, 4.45 - 0.35, 2.55, y + bh / 2, color=INK2, lw=0.7)
    small(ax, 2.65, 3.75, "read", ha="left")

    # feedback: the new state is the next step's input, 128 times
    fb = 1.85
    dash = (0, (3, 2))
    line(ax, [8.0, 8.0, 2.55], [y - bh / 2, fb, fb], color=INK2, lw=0.7, ls=dash)
    arrow(ax, 2.55, fb, 2.55, y - bh / 2, color=INK2, lw=0.7, ls=dash)
    small(ax, 5.3, fb + 0.1, "x[t−1] for the next step, 128 times", va="bottom")

    # readout once, after step 128 (trained weights)
    arrow(ax, 8.9, y - bh / 2, 8.9, 1.225, color=INK2, lw=0.7)
    small(ax, 9.0, 1.85, "after\nt = 128", ha="left")
    box(ax, 8.2, 0.85, 2.3, 0.75, "readout, once\nW_out·x + b_out", trained=True,
        fs=FS_S + 0.3)
    arrow(ax, 8.2 - 1.15, 0.85, 5.9, 0.85, color=INK2, lw=0.7)
    small(ax, 5.8, 0.85, "6 logits → class (argmax)", ha="right", color=INK)

    key(ax, 0.0, 0.2)
    save(fig, "fig_fpga_step")


DIAGRAMS = (fig_esn_network, fig_unrolled, fig_fpga_step)


def main():
    t0 = time.time()
    font = style()
    print(f"font: {font}", flush=True)
    for i, make in enumerate(DIAGRAMS, 1):
        print(f"[{i}/{len(DIAGRAMS)}] {make.__name__}", flush=True)
        make()
    print(f"OK: {len(DIAGRAMS)} diagrams in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    sys.exit(main())
