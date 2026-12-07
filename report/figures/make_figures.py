"""Data figures for the ReFIT report, drawn with matplotlib at one-column width (3.3 in).

Every number below is copied from a committed source, named next to it (board report =
results/reports/board/summary.md; design .md = rc/esn/OnRequest-esn-design-questions.md;
data table = report/OnRequest-refit-data-collected.md; spec = spec/model_spec.md).

Run from the repo root:
    python report/figures/make_figures.py

Writes report/figures/fig_*.png (300 dpi) and fig_*.pdf next to this script, overwriting only
its own outputs. report/doc/make_report_draft.py inserts the PNGs into the draft report.
Needs matplotlib.
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = Path(__file__).resolve().parent
W = 3.3  # one column of the two-column report, inches

# Categorical slots 1-3 of the dataviz reference palette (validated all-pairs, light mode).
# Color follows the model in every figure.
C_RNN, C_E32, C_E64 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8985", "#e4e3df"
NEUTRAL, LIGHT = "#a3a29d", "#d6d5d0"
MODELS = (("Vanilla RNN", C_RNN), ("ESN a = 1/32", C_E32), ("ESN a = 1/64", C_E64))


def pick_font():
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Linux Biolinum O", "Linux Biolinum", "Arial", "DejaVu Sans"):
        if name in have:
            return name
    return "DejaVu Sans"


def style():
    font = pick_font()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [font, "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "axes.titleweight": "bold",
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "legend.handlelength": 1.2,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
    })
    return font


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {name}.png, {name}.pdf", flush=True)


def ygrid(ax):
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)


def legend_above(ax, ncol, handles=None):
    kw = {"loc": "lower left", "bbox_to_anchor": (0, 1.02), "ncol": ncol,
          "handletextpad": 0.4, "columnspacing": 1.0, "borderaxespad": 0}
    if handles is not None:
        kw["handles"] = handles
    ax.legend(**kw)


# ---------------------------------------------------------------- figures

def fig_channels():
    """Spec §1 channel check, fit -> validation (1,296 windows); test not used."""
    cats = ["No gravity\n(body_acc + body_gyro)", "Gravity kept\n(total_acc + body_gyro)"]
    rnn = (0.671, 0.935)      # spec §1: tuned RNN, val acc
    logreg = (0.660, 0.881)   # spec §1: logistic regression on window mean/std, val acc
    fig, ax = plt.subplots(figsize=(W, 2.1))
    bw = 0.34
    for off, vals, color, label in ((-bw / 2, rnn, C_RNN, "Vanilla RNN (team spec, tuned)"),
                                    (bw / 2, logreg, NEUTRAL,
                                     "Logistic regression (window mean, std)")):
        bars = ax.bar([i + off for i in range(2)], vals, bw, color=color, label=label,
                      edgecolor="white", linewidth=0.8)
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=6.5, color=INK2)
    ax.set_xticks(range(2))
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Validation accuracy")
    ygrid(ax)
    legend_above(ax, ncol=1)
    save(fig, "fig_channels")


def fig_leak_sweep():
    """Design .md Table 12 (leakx, val) and Table 14 (test of the two models carried forward)."""
    labels = ["1", "1/2", "1/4", "1/8", "1/16", "1/32", "1/64", "1/128"]
    seed0 = (0.646, 0.674, 0.719, 0.760, 0.816, 0.852, 0.859, 0.852)
    mean = (0.633, 0.668, 0.697, 0.747, 0.791, 0.841, 0.841, 0.834)
    sd = (0.008, 0.018, 0.024, 0.031, 0.023, 0.017, 0.019, 0.023)
    test = {5: (0.8154, C_E32), 6: (0.7910, C_E64)}
    fig, ax = plt.subplots(figsize=(W, 2.2))
    for i in range(8):
        c = C_E32 if i == 5 else C_E64 if i == 6 else NEUTRAL
        ax.errorbar(i, mean[i], yerr=sd[i], fmt="o", ms=4, color=c, ecolor=c, elinewidth=1,
                    capsize=2, zorder=3)
        ax.plot(i - 0.24, seed0[i], "o", ms=4, mfc="white", mec=c, mew=1, zorder=3)
    for i, (v, c) in test.items():
        ax.plot(i + 0.24, v, "D", ms=3.8, color=c, zorder=3)
    ax.set_xticks(range(8))
    ax.set_xticklabels(labels)
    for i in (5, 6):
        ax.get_xticklabels()[i].set_fontweight("bold")
    ax.set_xlim(-0.6, 7.6)
    ax.set_ylim(0.60, 0.90)
    ax.set_xlabel("Leak rate a  (bold: the two models on the FPGA)")
    ax.set_ylabel("Accuracy")
    ygrid(ax)
    handles = [Line2D([], [], marker="o", ls="none", color=INK2, ms=4,
                      label="val, mean ± sd (10 seeds)"),
               Line2D([], [], marker="o", ls="none", mfc="white", mec=INK2, ms=4,
                      label="val, seed 0"),
               Line2D([], [], marker="D", ls="none", color=INK2, ms=3.8, label="test, seed 0")]
    legend_above(ax, ncol=3, handles=handles)
    save(fig, "fig_leak_sweep")


def fig_val_test():
    """Design .md Table 14: val and test accuracy of the selected models (seed 0, x[T] readout)."""
    rows = (("Vanilla RNN", C_RNN, 0.9352, 0.8571, 0.0),
            ("ESN a = 1/32", C_E32, 0.8519, 0.8154, -0.013),
            ("ESN a = 1/64", C_E64, 0.8588, 0.7910, 0.013),
            ("ESN a = 1 (spec as first written)", NEUTRAL, 0.6366, 0.6396, 0.0))
    fig, ax = plt.subplots(figsize=(W, 2.4))
    for name, c, v, t, nudge in rows:
        ax.plot([0, 1], [v, t], "-o", color=c, lw=1.5, ms=4, label=name, zorder=3)
        ax.text(-0.07, v + nudge, f"{v:.3f}", ha="right", va="center", fontsize=6.5, color=INK2)
        ax.text(1.07, t, f"{t:.3f}", ha="left", va="center", fontsize=6.5, color=INK2)
    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Validation\n(1,296 windows)", "Test\n(2,947 windows)"])
    ax.set_ylim(0.60, 1.0)
    ax.set_ylabel("Accuracy")
    ygrid(ax)
    legend_above(ax, ncol=2)
    save(fig, "fig_val_test")


def fig_training_cost():
    """Design .md Table 19: trained values; laptop fit time (RNN ≈ 205 s per configuration,
    ESN ≈ 0.8 s per reservoir incl. all 11 λ)."""
    names = ["RNN", "ESN\n1/32", "ESN\n1/64"]
    cols = [C_RNN, C_E32, C_E64]
    vals = (4934, 390, 390)
    secs = (205, 0.8, 0.8)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 1.9))
    bars = a1.bar(range(3), vals, 0.6, color=cols, edgecolor="white", linewidth=0.8)
    for r, v in zip(bars, vals):
        a1.text(r.get_x() + r.get_width() / 2, v + 80, f"{v:,}", ha="center", va="bottom",
                fontsize=6.5, color=INK2)
    a1.set_ylim(0, 5600)
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a1.set_title("Trained values", loc="left")
    ygrid(a1)
    # log scale: points, not bars (a bar's length means nothing on a log axis)
    for i, (s, c) in enumerate(zip(secs, cols)):
        a2.plot(i, s, "o", ms=5, color=c, zorder=3)
        a2.text(i, s * 1.9, f"≈ {s:g} s", ha="center", va="bottom", fontsize=6.5, color=INK2)
    a2.set_yscale("log")
    a2.set_ylim(0.3, 1000)
    a2.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a2.yaxis.set_minor_formatter(NullFormatter())
    a2.set_xlim(-0.5, 2.5)
    a2.set_title("Time to fit one model (s, log)", loc="left")
    ygrid(a2)
    for ax in (a1, a2):
        ax.set_xticks(range(3))
        ax.set_xticklabels(names)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_training_cost")


def fig_rnn_fragility():
    """Data table, RNN versions: Beta1 (body-only 6 ch), Beta2 (9 ch), and the team channels
    and settings (Alpha on the AMD PC and the laptop; Beta3-A on the laptop and Colab)."""
    rows = (("Body-only 6 ch\nearlier script, 5 machines", (60.06, 53.44, 47.00, 36.48, 35.22)),
            ("All 9 ch\nearlier script, 3 machines", (84.56, 81.71, 73.67)),
            ("Team 6 ch and settings\n3 machines, 2 scripts", (85.71, 87.07, 86.87, 86.46)))
    fig, ax = plt.subplots(figsize=(W, 1.9))
    for k, (label, vals) in enumerate(rows):
        y = 2 - k
        lo, hi = min(vals), max(vals)
        ax.plot([lo, hi], [y, y], color=LIGHT, lw=3, solid_capstyle="round", zorder=1)
        ax.plot(vals, [y] * len(vals), "o", ms=4.5, color=C_RNN, mec="white", mew=0.6, zorder=3)
        if hi - lo > 2.5:
            for v in (lo, hi):
                ax.text(v, y + 0.22, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5,
                        color=INK2)
        else:  # dots too close to label separately: show the range once
            ax.text((lo + hi) / 2, y + 0.22, f"{lo:.1f}–{hi:.1f}", ha="center", va="bottom",
                    fontsize=6.5, color=INK2)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.5, 2.7)
    ax.set_xlim(30, 92)
    ax.set_xlabel("Test accuracy (%), same vanilla RNN")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_rnn_fragility")


def fig_latency():
    """Board report §1, §4 (FPGA kernel, A53 NumPy); arm/arm-tests.md (A53 C/C++, median of
    1,000 runs); results/mc/summary.csv (PC NumPy, Ryzen 7 9800X3D, 1 thread). Batch 1."""
    platforms = ("FPGA (kernel)", "Arm A53, C/C++", "Arm A53, NumPy", "x86 PC, NumPy")
    vals = {"Vanilla RNN": (278.97, 3190.7, 7911, 298.6),
            "ESN a = 1/32": (278.83, 3087.2, 14646, 456.1),
            "ESN a = 1/64": (278.83, 3218.9, 14569, 458.5)}
    fig, ax = plt.subplots(figsize=(W, 2.2))
    for k, (name, c) in enumerate(MODELS):
        dy = 0.2 - 0.2 * k
        ys = [3 - i + dy for i in range(4)]
        ax.plot(vals[name], ys, "o", ms=4.5, color=c, label=name, zorder=3)
    for i in range(4):
        ax.axhline(3 - i, color=GRID, lw=0.6, zorder=0)
    ax.text(330, 3, "279 µs", va="center", fontsize=6.5, color=INK2)
    ax.text(3900, 2, "3.1–3.2 ms", va="center", fontsize=6.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(150, 40000)
    ax.xaxis.set_major_locator(FixedLocator([200, 500, 1000, 2000, 5000, 10000, 20000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Latency per window (µs, log scale)")
    ax.set_yticks([3, 2, 1, 0])
    ax.set_yticklabels(platforms)
    ax.set_ylim(-0.6, 3.6)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    legend_above(ax, ncol=3)
    save(fig, "fig_latency")


def fig_energy():
    """Board report §3 (FPGA) and §6 (A53 C/C++), INA260, whole SOM at 5 V."""
    whole = {"FPGA": (0.954, 0.954, 0.956), "Arm A53\nC/C++": (10.6, 10.3, 10.8)}   # mJ
    above = {"FPGA": (33, 33, 36), "Arm A53\nC/C++": (494, 510, 531)}             # µJ
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.0))
    bw = 0.26
    for ax, data, title, ratio, fmt in ((axes[0], whole, "Whole module (mJ)", "≈ 11×", "{:.1f}"),
                                        (axes[1], above, "Above idle (µJ)", "≈ 15×", "{:,.0f}")):
        cats = list(data)
        for k, (name, c) in enumerate(MODELS):
            xs = [i + (k - 1) * bw for i in range(2)]
            ax.bar(xs, [data[cat][k] for cat in cats], bw, color=c, label=name,
                   edgecolor="white", linewidth=0.6)
        top = max(max(v) for v in data.values())
        arm = data[cats[1]]
        ax.text(1, top * 1.06, f"{fmt.format(min(arm))}–{fmt.format(max(arm))}", ha="center",
                va="bottom", fontsize=6.5, color=INK2)
        ax.text(0, top * 0.16, ratio + " less", ha="center", va="bottom", fontsize=6.5,
                color=INK2)
        ax.set_xticks(range(2))
        ax.set_xticklabels(cats)
        ax.set_ylim(0, top * 1.22)
        ax.set_title(title, loc="left")
        ygrid(ax)
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    handles = [Patch(color=c, label=n) for n, c in MODELS]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3,
               frameon=False, handletextpad=0.4, columnspacing=1.0)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_energy")


def fig_power():
    """Board report §3 (FPGA run: idle 3.30 W, 3.42 W running the RNN) and §6 (A53 C/C++ run:
    idle 3.175 W, 3.33 W running the RNN). The ESN runs are within 0.01 W of the RNN's."""
    rows = (("FPGA run", 3.30, 0.12, "3.30", "0.12"),
            ("Arm A53\nC/C++ run", 3.175, 0.155, "3.175", "0.155"))
    fig, ax = plt.subplots(figsize=(W, 1.25))
    for k, (label, idle, extra, idle_s, extra_s) in enumerate(rows):
        y = 1 - k
        ax.barh(y, idle, 0.5, color=LIGHT, edgecolor="white", linewidth=0.6)
        ax.barh(y, extra, 0.5, left=idle, color=INK2, edgecolor="white", linewidth=0.6)
        ax.text(0.08, y, f"idle {idle_s} W", va="center", fontsize=6.5, color=INK)
        ax.text(idle + extra + 0.05, y, f"+{extra_s} W", va="center", fontsize=6.5,
                color=INK2)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 4.0)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("Module power (W)")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [Patch(color=LIGHT, label="idle"), Patch(color=INK2, label="while computing")]
    legend_above(ax, ncol=2, handles=handles)
    save(fig, "fig_power")


FIGURES = (fig_channels, fig_leak_sweep, fig_val_test, fig_training_cost, fig_rnn_fragility,
           fig_latency, fig_energy, fig_power)


def main():
    t0 = time.time()
    font = style()
    print(f"font: {font}; writing to {OUT}", flush=True)
    for i, make in enumerate(FIGURES, 1):
        print(f"[{i}/{len(FIGURES)}] {make.__name__}", flush=True)
        make()
    print(f"OK: {len(FIGURES)} figures in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
