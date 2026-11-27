"""MC comparison of exported models on the test set (task 1.6; context doc section 4).

Loads every model exported to artifacts/<id>/ (weights.npz, via export.load_weights), evaluates it
on the test split, and times it at batch size 1 with the shared NumPy loop (metrics.forward_window,
float32, BLAS pinned to 1 thread). ESN and RNN go through exactly the same code path; only the weights
differ. Hidden size is matched (64) per the spec; a MAC-budget comparison is a separate, later step.

Writes:
    results/mc/summary.csv                one row per model: accuracy, macro-F1, params, MACs, latency
    results/mc/per_class_f1.csv           class x model
    results/mc/confusion_<name>.csv       rows = true class, cols = predicted (name = esn_a1-32 for esn/a1-32)
    results/mc/summary.json               everything above + timing spread, machine, weight hashes
    results/mc/figures/summary.png        accuracy / macro-F1, per-class F1, latency
    results/mc/figures/confusion_<name>.png

Latency is a host-CPU measurement of the float NumPy reference loop (not ARM, not FPGA).

Usage:
    python python/mc_compare.py            # all exported models: rnn, esn, and variants esn/<v>/
    python python/mc_compare.py rnn esn/a1-32   # just these (model ids, export.model_kind)
    python python/mc_compare.py --artifacts build/esn_dryrun/artifacts   # models exported elsewhere

Outputs go to <artifacts>/../results/mc/, i.e. results/mc/ for the repo's artifacts/; a dry-run export
under build/ therefore never overwrites the committed results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import data  # noqa: E402
import export  # noqa: E402
import metrics  # noqa: E402

OUT_DIR = data.REPO_ROOT / "results" / "mc"


def out_dir_for(root: Path) -> Path:
    """results/mc next to an artifacts dir: <root>/../results/mc (OUT_DIR for the repo's artifacts/)."""
    return Path(root).resolve().parent / "results" / "mc"


def _display(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(data.REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()

# Which arrays are trained: the ESN trains only its readout; the RNN trains everything.
TRAINABLE = {"esn": ("W_out", "b_out"), "rnn": export.ARRAY_NAMES["rnn"]}

# Fixed color per model (categorical slots 1 and 2 of the reference palette, validated all-pairs).
# ESN variants are shades of the ESN blue, fixed per variant (color follows the model, not its position);
# #0f4a96 vs #2a78d6: OKLab dE 15.8, mostly lightness. Other variants fall back to their kind's color.
MODEL_COLORS = {"esn": "#2a78d6", "rnn": "#eb6834", "esn/a1-32": "#2a78d6", "esn/a1-64": "#0f4a96"}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
SEQ_BLUE = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

TIMING = {"warmup": 50, "repeats": 5, "blas_threads": 1}


def available_models(root: Path = data.ARTIFACTS_DIR) -> list[str]:
    """Model ids with a weights.npz under root: <kind>/ and one level of variants <kind>/<v>/."""
    out = []
    for kind in sorted(export.ARRAY_NAMES):
        if (Path(root) / kind / "weights.npz").is_file():
            out.append(kind)
        out += sorted(f"{kind}/{p.parent.name}" for p in (Path(root) / kind).glob("*/weights.npz"))
    return out


def model_color(model: str) -> str:
    return MODEL_COLORS.get(model, MODEL_COLORS[export.model_kind(model)])


def model_label(model: str) -> str:
    """Figure label: "RNN", "ESN", "ESN a1-32"."""
    kind = export.model_kind(model)
    return " ".join([kind.upper(), *model.split("/")[1:]])


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate_model(model: str, X: np.ndarray, y: np.ndarray, root: Path = data.ARTIFACTS_DIR,
                   timing: dict = TIMING) -> dict:
    """Accuracy/F1 (float32 forward_batch, as in rnn.py final) and batch-1 latency over all of X."""
    arrays = export.load_weights(model, root=root)
    W = export.as_roles(model, arrays)  # float32
    leak = export.load_leak(model, root=root)
    X = np.asarray(X, dtype=np.float32)
    _, Z = metrics.forward_batch(*W, X, leak=leak)
    cls = metrics.classification_metrics(y, metrics.predict(Z), n_classes=data.N_CLASSES)
    n_h, n_in = W[0].shape
    n_out = W[3].shape[0]
    t = metrics.time_per_window(lambda u: metrics.forward_window(*W, u, leak=leak), X, **timing)
    t.pop("samples_us")
    return {
        "model": model,
        "dims": {"n_in": n_in, "n_h": n_h, "n_out": n_out, "T": int(X.shape[1])},
        "leak": leak,
        "test": cls,
        "params": metrics.param_counts(arrays, trainable=TRAINABLE[export.model_kind(model)]),
        "macs": metrics.mac_counts(n_in, n_h, n_out, int(X.shape[1])),
        "latency_us": t,
        "weights_npz_sha256": _sha256(export.model_dir(model, root) / "weights.npz"),
    }


# ---------------------------------------------------------------- tables


def write_tables(results: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["model", "n_in", "n_h", "test_n", "accuracy", "macro_f1", "params_trainable", "params_total",
            "macs_per_window", "latency_median_us", "latency_p25_us", "latency_p75_us", "latency_p5_us",
            "latency_p95_us"]
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in results:
            lat = r["latency_us"]
            w.writerow([r["model"], r["dims"]["n_in"], r["dims"]["n_h"], r["test"]["n"],
                        f"{r['test']['accuracy']:.4f}", f"{r['test']['macro_f1']:.4f}",
                        r["params"]["trainable"], r["params"]["total"], r["macs"]["total_per_window"],
                        *(f"{lat[k]:.1f}" for k in ("median", "p25", "p75", "p5", "p95"))])
    with open(out_dir / "per_class_f1.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class"] + [r["model"] for r in results])
        for i, name in enumerate(data.CLASS_NAMES):
            w.writerow([name] + [f"{r['test']['per_class_f1'][i]:.4f}" for r in results])
    for r in results:
        with open(out_dir / f"confusion_{export.model_name(r['model'])}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["true\\pred"] + list(data.CLASS_NAMES))
            for name, row in zip(data.CLASS_NAMES, r["test"]["confusion"]):
                w.writerow([name] + row)


# ---------------------------------------------------------------- figures


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.title.set_color(INK)


def plot_summary(results: list[dict], path: Path) -> None:
    models = [r["model"] for r in results]
    colors = [model_color(m) for m in models]
    k = len(models)
    extra = 0.35 * max(0, k - 2)  # room for the bar value labels when there are more than two models
    fig, axes = plt.subplots(1, 3, figsize=(12 + 2 * extra, 3.8), gridspec_kw={"width_ratios": [1 + extra, 1.6, 1]})
    fig.patch.set_facecolor(SURFACE)

    # (a) accuracy and macro-F1: grouped bars, one bar per model
    ax = axes[0]
    width = 0.7 / k
    for j, r in enumerate(results):
        xs = np.arange(2) + (j - (k - 1) / 2) * width
        vals = [r["test"]["accuracy"], r["test"]["macro_f1"]]
        ax.bar(xs, vals, width * 0.92, color=colors[j], label=model_label(r["model"]), zorder=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8 if k <= 2 else 7, color=INK)
    ax.set_xticks(range(2), ["accuracy", "macro-F1"])
    ax.set_ylim(0, 1.08)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_title("Test accuracy and macro-F1", fontsize=10, loc="left")

    # (b) per-class F1: dot plot, classes on y
    ax = axes[1]
    ys = np.arange(data.N_CLASSES)[::-1]
    for j, r in enumerate(results):
        ax.scatter(r["test"]["per_class_f1"], ys + (j - (k - 1) / 2) * 0.18, s=40, color=colors[j],
                   edgecolor=SURFACE, linewidth=1.5, zorder=3, label=model_label(r["model"]))
    ax.set_yticks(ys, data.CLASS_NAMES)
    ax.set_xlim(min(0.5, min(min(r["test"]["per_class_f1"]) for r in results) - 0.05), 1.02)
    ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_title("Per-class F1 (test)", fontsize=10, loc="left")

    # (c) latency: median with IQR (thick) and p5-p95 (thin)
    ax = axes[2]
    for j, r in enumerate(results):
        lat = r["latency_us"]
        ax.plot([lat["p5"], lat["p95"]], [j, j], color=colors[j], lw=1, zorder=2)
        ax.plot([lat["p25"], lat["p75"]], [j, j], color=colors[j], lw=6, solid_capstyle="round", zorder=2)
        ax.scatter([lat["median"]], [j], s=60, color=SURFACE, edgecolor=colors[j], linewidth=2, zorder=3)
        ax.text(lat["median"], j + 0.12, f"{lat['median']:.0f} µs", ha="center", fontsize=8, color=INK)
    ax.set_yticks(range(k), [model_label(m) for m in models])
    ax.set_ylim(-0.6, k - 0.4)
    ax.set_xlim(0, 1.12 * max(r["latency_us"]["p95"] for r in results))
    ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_xlabel("µs per window, batch 1\n(dot = median, thick = IQR, thin = p5–p95)", fontsize=8, color=INK_2)
    ax.set_title("Latency (host CPU, NumPy f32)", fontsize=10, loc="left")

    for ax in axes:
        _style(ax)
    if k > 1:
        axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_confusion(r: dict, path: Path) -> None:
    from matplotlib.colors import LinearSegmentedColormap

    C = np.array(r["test"]["confusion"])
    P = C / np.maximum(C.sum(axis=1, keepdims=True), 1)
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    fig.patch.set_facecolor(SURFACE)
    im = ax.imshow(P, cmap=cmap, vmin=0, vmax=1)
    for i in range(C.shape[0]):
        for j in range(C.shape[1]):
            if C[i, j]:
                ax.text(j, i, str(C[i, j]), ha="center", va="center", fontsize=8,
                        color="#ffffff" if P[i, j] > 0.55 else INK)
    short = [n.replace("WALKING_", "W_").replace("WALKING", "WALK") for n in data.CLASS_NAMES]
    ax.set_xticks(range(len(short)), short, rotation=35, ha="right")
    ax.set_yticks(range(len(short)), short)
    ax.set_xlabel("predicted", fontsize=8, color=INK_2)
    ax.set_ylabel("true", fontsize=8, color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    acc = r["test"]["accuracy"]
    ax.set_title(f"{model_label(r['model'])} test confusion (counts; shade = row share), acc {acc:.3f}",
                 fontsize=9, loc="left", color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK_2, labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- top level


def run(models: list[str], X: np.ndarray, y: np.ndarray, out_dir: Path = OUT_DIR,
        root: Path = data.ARTIFACTS_DIR, timing: dict = TIMING) -> list[dict]:
    if not models:
        raise SystemExit(f"no exported models in {root}")
    out_dir = Path(out_dir)
    results = [evaluate_model(m, X, y, root=root, timing=timing) for m in models]
    write_tables(results, out_dir)
    figs = out_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    plot_summary(results, figs / "summary.png")
    for r in results:
        plot_confusion(r, figs / f"confusion_{export.model_name(r['model'])}.png")
    summary = {
        "task": "1.6 MC comparison (matched hidden size)",
        "split": "test",
        "seed": None,  # nothing random: fixed exported weights, deterministic forward pass
        "accuracy_from": "metrics.forward_batch, float32 exported weights (same as rnn.py final)",
        "latency_label": "host-CPU measurement of the float32 NumPy reference loop "
                         "(metrics.forward_window), batch 1; not an ARM or FPGA number",
        "timing_settings": timing,
        "source_commit": export._git_commit(),
        "artifacts": _display(root),
        "models": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="*", help="model ids (rnn, esn, esn/a1-32, ...); "
                                              "default: every model exported under artifacts/")
    ap.add_argument("--repeats", type=int, default=TIMING["repeats"])
    ap.add_argument("--artifacts", type=Path, default=data.ARTIFACTS_DIR,
                    help="directory holding <model>/weights.npz (default: artifacts/); "
                         "results go to <artifacts>/../results/mc/")
    args = ap.parse_args(argv)
    root = args.artifacts
    found = available_models(root)
    bad = sorted(set(args.models) - set(found))
    if bad:
        ap.error(f"no weights.npz for {bad} under {_display(root)}; found {found}")
    models = args.models or available_models(root)
    out_dir = out_dir_for(root)
    splits, _ = data.load_splits()
    test = splits["test"]
    results = run(models, test.X, test.y, out_dir=out_dir, root=root, timing=dict(TIMING, repeats=args.repeats))
    for r in results:
        lat = r["latency_us"]
        print(f"{r['model']}: acc {r['test']['accuracy']:.4f}  macro-F1 {r['test']['macro_f1']:.4f}  "
              f"params {r['params']['trainable']}/{r['params']['total']}  "
              f"latency {lat['median']:.1f} us (IQR {lat['iqr']:.1f})")
    print(f"wrote {_display(out_dir)}/")


if __name__ == "__main__":
    main()
