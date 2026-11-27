"""ESN-x86 baseline (spec/model_spec.md sections 2-6): 64-neuron echo state network.

    spec model:  x[t] = tanh(W_res x[t-1] + W_in u[t] + b_res),  x[0] = 0,  z = W_out x[T] + b_out
    leaky (exp): x[t] = (1 - a) x[t-1] + a tanh(...)          (a = 1 is the spec model)
    mean  (exp): z = W_out (1/T) sum_t x[t] + b_out

W_in, W_res and b_res are a fixed random reservoir; only W_out and b_out are trained, by ridge
regression on one-hot targets. Design decisions: rc/esn/OnRequest-esn-design-questions.md.

    python rc/esn/esn.py tune  --out DIR [--experiment A|leak|leakx|mean|wide]
        grid on validation only -> DIR/results/esn/{grid.csv, tune.json, figures/},
        chosen reservoir in DIR/build/esn/reservoir.npz (leakx also writes seed_spread.csv)
    python rc/esn/esn.py diag  --out DIR   # val-only diagnostics of DIR's selected model (never touches test)
    python rc/esn/esn.py fxval --out DIR   # val-only fixed-point accuracy (fixedpoint.HW_CONFIG) of DIR's model
    python rc/esn/esn.py final --out DIR   # refit the readout on fit, evaluate the test split ONCE, parity
                                           #   check, export DIR/artifacts/esn/, timing, diagnostics

Experiments (Q8, one variable at a time vs run A; each re-tunes rho x sigma_in x lambda):
    A     the spec model on the Q2 grid (default)
    leak  as A, for each leak a in {1, 1/2, 1/4, 1/8, 1/16, 1/32}
    mean  as A, with the mean-state readout
    wide  the spec model on a wider grid: rho up to 2.0, sigma_in up to 1.9, lambda up to 1e4
    leakx (Q10, 2026-11-26) x[T] readout, leak a in {1 ... 1/128}, sigma_in up to 1.9, lambda up to 1e4;
          then seed spread: each leak's best rho / sigma_in / lambda rerun with the next 9 seeds (val only).
          The pick and the saved reservoir stay on --seed.
`final` (export, golden vectors) supports the x[T] readout with leak a = 2^-k (export_model(leak=),
metrics.forward_batch / forward_window(leak=)). The mean readout was cancelled (Q10a) and is refused.

--out is required and must be outside the repo. `final` refuses to run a second time unless --force.

Reservoir (Q1-Q3): dense 64x64. One seed draws, in this order, W_res, W_in and b_res from
uniform[-1, 1] in float64. W_res is normalized to spectral radius 1; the grid only rescales these base
draws: W_res = rho * W_res_unit, W_in = sigma_in * W_in_base, b_res = 0.1 * b_base, cast to float32 once.

Ridge (Q2, Q5c): min ||X W + b - Y||^2 + lambda ||W||^2 (sum over windows, sklearn's `alpha`
convention), intercept not penalized (centred data), solved in float64, stored float32. Selection on
val: accuracy, then macro-F1, then larger lambda, smaller rho, smaller sigma_in, larger leak a.

Fixed point (Q4): if W_out or b_out saturates its type (ap_fixed<20,6>, +-32, since 53a62ad), both are
divided by the same 2^k (argmax is unchanged; the exported weights and golden logits are the scaled ones).

Parity (Q5b): NumPy float32 vs float64 forward on the exported weights. Fails on any test-set class
change, or on max |dz| > 1e-4 over the golden windows; the whole-split max is reported only.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

import data  # noqa: E402
import export  # noqa: E402
import fixedpoint  # noqa: E402
import metrics  # noqa: E402

N_H = 64
SEED = 0
SIGMA_B = 0.1
RHO_GRID = (0.5, 0.7, 0.9, 1.0, 1.1)
SIGMA_IN_GRID = (0.1, 0.3, 0.5, 1.0)
LAMBDA_GRID = tuple(float(10.0 ** k) for k in range(-6, 3))   # 1e-6 ... 1e2
LEAK_GRID = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)          # powers of two (shifts in HLS)
RHO_WIDE = (0.9, 1.0, 1.1, 1.3, 1.5, 2.0)
SIGMA_IN_WIDE = (0.5, 1.0, 1.5, 1.9)                          # < 2 so W_in fits ap_fixed<16,2>
LAMBDA_WIDE = tuple(float(10.0 ** k) for k in range(-6, 5))   # 1e-6 ... 1e4
LEAK_GRID_X = LEAK_GRID + (0.015625, 0.0078125)               # ... 1/64, 1/128 (shifts 6, 7)
SIGMA_IN_X = (0.1, 0.3, 0.5, 1.0, 1.5, 1.9)                   # < 2 so W_in fits ap_fixed<16,2>
N_SPREAD_SEEDS = 10                                           # seed spread: --seed and the next 9

READOUTS = ("last", "mean")            # x[T], or the mean of x[1..T]
READOUT_LEGACY = {"final": "last"}     # the name used in tune.json files before 2026-11-25

EXPERIMENTS = {
    "A": {"leak": (1.0,), "readout": "last", "rho": RHO_GRID, "sigma_in": SIGMA_IN_GRID, "lambda": LAMBDA_GRID},
    "leak": {"leak": LEAK_GRID, "readout": "last", "rho": RHO_GRID, "sigma_in": SIGMA_IN_GRID,
             "lambda": LAMBDA_GRID},
    "mean": {"leak": (1.0,), "readout": "mean", "rho": RHO_GRID, "sigma_in": SIGMA_IN_GRID, "lambda": LAMBDA_GRID},
    "wide": {"leak": (1.0,), "readout": "last", "rho": RHO_WIDE, "sigma_in": SIGMA_IN_WIDE,
             "lambda": LAMBDA_WIDE},
    "leakx": {"leak": LEAK_GRID_X, "readout": "last", "rho": RHO_GRID, "sigma_in": SIGMA_IN_X,
              "lambda": LAMBDA_WIDE, "seed_spread": True},
}

PARITY_GOLDEN_LIMIT = 1e-4
EXPECTED_PARAMS = {"trainable": 390, "total": 4934}
EXPECTED_MACS_PER_STEP = 4480
PROBE_STEPS = (32, 64, 96, 128)
N_JACOBIAN_WINDOWS = 16
N_ESP_WINDOWS = 64


# ---------------------------------------------------------------- reservoir


def spectral_radius(W: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(W, dtype=np.float64)))))


def reservoir_base(seed: int) -> dict[str, np.ndarray]:
    """Base draws in float64 (order: W_res, W_in, b). Drawn once; the grid only rescales them."""
    rng = np.random.default_rng(seed)
    W_res = rng.uniform(-1.0, 1.0, size=(N_H, N_H))
    W_in = rng.uniform(-1.0, 1.0, size=(N_H, data.N_IN))
    b = rng.uniform(-1.0, 1.0, size=N_H)
    return {"W_res_unit": W_res / spectral_radius(W_res), "W_in": W_in, "b": b}


def make_reservoir(base: dict, rho: float, sigma_in: float, sigma_b: float = SIGMA_B) -> dict[str, np.ndarray]:
    """Scaled reservoir in spec names, cast to float32 once."""
    return {
        "W_in": (sigma_in * base["W_in"]).astype(np.float32),
        "W_res": (rho * base["W_res_unit"]).astype(np.float32),
        "b_res": (sigma_b * base["b"]).astype(np.float32),
    }


def final_states(res: dict, U: np.ndarray) -> np.ndarray:
    """x[T] of the spec model for U [N][T][N_in] through the shared loop (metrics.forward_batch)."""
    zW = np.zeros((data.N_CLASSES, N_H), dtype=res["W_res"].dtype)
    zb = np.zeros(data.N_CLASSES, dtype=res["W_res"].dtype)
    X, _ = metrics.forward_batch(res["W_in"], res["W_res"], res["b_res"], zW, zb, U)
    return X


def run_states(res: dict, U: np.ndarray, leak: float = 1.0, x0: np.ndarray | None = None,
               keep: tuple[int, ...] = (), keep_all: bool = False) -> dict:
    """The recurrence with an optional leak and initial state, in the dtype of res / U.

    With leak 1 and x0 = None the update is the same expression as metrics.forward_batch.
    Returns {"xT", "mean" (1/T sum_{t=1..T} x[t]), "kept" {t: x[t]}, and with keep_all
    "X" [N][T+1][N_h] (x[0..T]) and "H" [N][T][N_h] (tanh outputs at t = 1..T)}.
    """
    W_in, W_res, b_res = res["W_in"], res["W_res"], res["b_res"]
    dt = np.result_type(W_res, U)
    X = np.zeros((U.shape[0], N_H), dtype=dt)
    if x0 is not None:
        X = X + x0.astype(dt)
    a, c = dt.type(leak), dt.type(1.0 - leak)
    S = np.zeros_like(X)
    kept, xs, hs = {}, ([X] if keep_all else None), ([] if keep_all else None)
    for t in range(U.shape[1]):
        H = np.tanh(X @ W_res.T + U[:, t] @ W_in.T + b_res)
        X = H if leak == 1.0 else c * X + a * H
        S = S + X
        if t + 1 in keep:
            kept[t + 1] = X
        if keep_all:
            xs.append(X)
            hs.append(H)
    out = {"xT": X, "mean": S / dt.type(U.shape[1]), "kept": kept}
    if keep_all:
        out["X"], out["H"] = np.stack(xs, axis=1), np.stack(hs, axis=1)
    return out


def features(res: dict, U: np.ndarray, leak: float, readout: str) -> np.ndarray:
    """Readout input: x[T] ("last") or the mean state ("mean"). The spec model goes through metrics.forward_batch."""
    if readout not in READOUTS:
        raise ValueError(f"unknown readout {readout!r}; expected one of {READOUTS}")
    if leak == 1.0 and readout == "last":
        return final_states(res, U)
    r = run_states(res, U, leak=leak)
    return r["xT"] if readout == "last" else r["mean"]


# ---------------------------------------------------------------- ridge readout


def ridge_prepare(X_fit: np.ndarray, y_fit: np.ndarray) -> dict:
    X = np.asarray(X_fit, dtype=np.float64)
    Y = np.eye(data.N_CLASSES)[y_fit]
    x_mean, y_mean = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - x_mean, Y - y_mean
    return {"G": Xc.T @ Xc, "C": Xc.T @ Yc, "x_mean": x_mean, "y_mean": y_mean}


def ridge_solve(prep: dict, lam: float) -> tuple[np.ndarray, np.ndarray, float]:
    """W_out [N_out][N_h], b_out [N_out] as float32, and cond(G + lambda I)."""
    A = prep["G"] + lam * np.eye(N_H)
    W = np.linalg.solve(A, prep["C"])  # [N_h][N_out]
    b = prep["y_mean"] - prep["x_mean"] @ W
    return W.T.astype(np.float32), b.astype(np.float32), float(np.linalg.cond(A))


def evaluate(y: np.ndarray, z: np.ndarray) -> dict:
    return metrics.classification_metrics(y, metrics.predict(z), data.N_CLASSES)


def select_key(m: dict, lam: float, rho: float, sigma_in: float, leak: float) -> tuple:
    """Higher is better: val accuracy, macro-F1, larger lambda, smaller rho, smaller sigma_in, larger leak."""
    return (m["accuracy"], m["macro_f1"], lam, -rho, -sigma_in, leak)


# ---------------------------------------------------------------- fixed-point range (Q4)


def readout_scale(arrays: dict) -> tuple[int, dict, dict]:
    """Smallest k >= 0 such that W_out / 2^k and b_out / 2^k do not saturate (export.quantize_weights).

    Dividing float32 by a power of two is exact, so the logits scale exactly and argmax is unchanged.
    """
    for k in range(0, 17):
        s = np.float32(2.0 ** -k)
        scaled = {**arrays, "W_out": arrays["W_out"] * s, "b_out": arrays["b_out"] * s}
        _, _, clipped = export.quantize_weights("esn", scaled)
        if clipped["refit_W_out"] == 0 and clipped["refit_b_out"] == 0:
            return k, scaled, clipped
    raise RuntimeError("readout still saturates after dividing by 2^16")


# ---------------------------------------------------------------- helpers


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _environment(threads: int | None) -> dict:
    return {**metrics.machine_info(threads), "device": "cpu"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _rel(path: Path) -> str:
    """A path as recorded in JSON and printed: relative to the repo root, forward slashes (no user directories).
    main() has already checked that --out is on the repo's drive, so relpath cannot fail."""
    return Path(os.path.relpath(path, REPO_ROOT)).as_posix()


def _paths(out_root: Path) -> dict[str, Path]:
    results = out_root / "results" / "esn"
    return {"results": results, "figures": results / "figures", "build": out_root / "build" / "esn",
            "artifacts": out_root / "artifacts"}


def _load_selection(p: dict) -> tuple[dict, dict, dict]:
    """tune.json, its selection (run A's file predates leak/readout: defaults 1.0 / last), reservoir.

    tune.json files written before 2026-11-25 call the x[T] readout "final"; it is read as "last".
    """
    summary = json.loads((p["results"] / "tune.json").read_text(encoding="utf-8"))
    sel = {"leak": 1.0, "readout": "last", **summary["selected"]}
    sel["readout"] = READOUT_LEGACY.get(sel["readout"], sel["readout"])
    if sel["readout"] not in READOUTS:
        raise SystemExit(f"{_rel(p['results'] / 'tune.json')}: unknown readout {sel['readout']!r}")
    with np.load(p["build"] / "reservoir.npz") as z:
        res = {k: z[k] for k in ("W_in", "W_res", "b_res")}
    return summary, sel, res


# ---------------------------------------------------------------- stage: tune


def tune(experiment: str, seed: int, out_root: Path, threads: int | None) -> dict:
    """Grid search on validation only. Never touches the test split."""
    g = EXPERIMENTS[experiment]
    p = _paths(out_root)
    splits, _ = data.load_splits()
    fit, val = splits["fit"], splits["val"]
    base = reservoir_base(seed)

    rows, best, cells, best_per_leak = [], None, {}, {}
    t_grid = time.perf_counter()
    for leak, rho, sigma_in in itertools.product(g["leak"], g["rho"], g["sigma_in"]):
        res = make_reservoir(base, rho, sigma_in)
        t0 = time.perf_counter()
        Xf = features(res, fit.X, leak, g["readout"])
        Xv = features(res, val.X, leak, g["readout"])
        state_time = time.perf_counter() - t0
        prep = ridge_prepare(Xf, fit.y)
        rho_achieved = spectral_radius(res["W_res"])
        norm2 = float(np.linalg.norm(res["W_res"].astype(np.float64), 2))
        cell_best = None
        for lam in g["lambda"]:
            W_out, b_out, cond = ridge_solve(prep, lam)
            m = evaluate(val.y, Xv @ W_out.T + b_out)
            row = {"experiment": experiment, "leak": leak, "readout": g["readout"], "rho": rho,
                   "sigma_in": sigma_in, "sigma_b": SIGMA_B, "lambda": lam,
                   "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"],
                   "max_abs_W_out": float(np.abs(W_out).max()), "max_abs_b_out": float(np.abs(b_out).max()),
                   "W_out_fro": float(np.linalg.norm(W_out)), "cond": cond,
                   "rho_achieved": rho_achieved, "W_res_norm2": norm2,
                   "max_abs_W_in": float(np.abs(res["W_in"]).max()),
                   "max_abs_feature_fit": float(np.abs(Xf).max()), "state_time_s": round(state_time, 3)}
            rows.append(row)
            key = select_key(m, lam, rho, sigma_in, leak)
            if cell_best is None or key > cell_best[0]:
                cell_best = (key, row)
            if leak not in best_per_leak or key > best_per_leak[leak][0]:
                best_per_leak[leak] = (key, row)
            if best is None or key > best[0]:
                best = (key, row, m)
        cells[(leak, rho, sigma_in)] = cell_best[1]
        r = cell_best[1]
        print(f"leak {leak:g} rho {rho:g} sigma_in {sigma_in:g}: best lambda {r['lambda']:.0e}  "
              f"val acc {r['val_accuracy']:.4f}  F1 {r['val_macro_f1']:.4f}  "
              f"max|W_out| {r['max_abs_W_out']:.2f}  ({state_time:.1f} s)")
    grid_time = time.perf_counter() - t_grid
    _write_csv(p["results"] / "grid.csv", rows)

    _, sel, val_m = best
    res = make_reservoir(base, sel["rho"], sel["sigma_in"])
    p["build"].mkdir(parents=True, exist_ok=True)
    np.savez(p["build"] / "reservoir.npz", **res)
    meta = {"seed": seed, "rho": sel["rho"], "sigma_in": sel["sigma_in"], "sigma_b": SIGMA_B,
            "leak": sel["leak"], "readout": sel["readout"],
            "generator": "numpy.random.default_rng(seed).uniform(-1, 1), float64, draw order W_res, W_in, b",
            "scaling": "W_res = rho * W_res / max|eig(W_res)|, W_in = sigma_in * W_in, b_res = sigma_b * b; "
                       "cast to float32 once",
            "rho_achieved_float32": sel["rho_achieved"], "W_res_norm2": sel["W_res_norm2"]}
    (p["build"] / "reservoir.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    edges = [name for name, key in (("lambda", "lambda"), ("rho", "rho"), ("sigma_in", "sigma_in"),
                                    ("leak", "leak"))
             if len(g[key]) > 1 and sel[key] in (min(g[key]), max(g[key]))]

    summary = {
        "model": "esn",
        "experiment": experiment,
        "channels": list(data.CHANNELS),
        "architecture": f"ESN dense {N_H}x{N_H} tanh reservoir, leak {sel['leak']:g}, {data.N_IN} inputs; "
                        f"ridge readout {N_H}->{data.N_CLASSES} on "
                        f"{'x[T]' if sel['readout'] == 'last' else 'mean_t x[t]'}",
        "selected": {"seed": seed, "rho": sel["rho"], "sigma_in": sel["sigma_in"], "sigma_b": SIGMA_B,
                     "lambda": sel["lambda"], "leak": sel["leak"], "readout": sel["readout"]},
        "selected_row": sel,
        "best_per_leak": [best_per_leak[a][1] for a in g["leak"]],
        "selection": "max val accuracy, then val macro-F1, then larger lambda, smaller rho, smaller sigma_in, "
                     "larger leak",
        "ridge": "min ||X W + b - Y||^2 + lambda ||W||^2 on one-hot Y, intercept unpenalized, float64 solve",
        "grid": {**g, "sigma_b": SIGMA_B},
        "selected_on_grid_edge": edges,
        "val": val_m,
        "grid_time_s": grid_time,
        "environment": _environment(threads),
    }
    (p["results"] / "tune.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for leak in g["leak"]:
        name = "tune_heatmaps.png" if len(g["leak"]) == 1 else f"tune_heatmaps_leak{leak:g}.png"
        _plot_heatmaps({(r, s): cells[(leak, r, s)] for r in g["rho"] for s in g["sigma_in"]},
                       g["rho"], g["sigma_in"], f"leak {leak:g}, readout {g['readout']}", p["figures"] / name)
    if len(g["leak"]) > 1:
        print("best per leak:")
        for a in g["leak"]:
            r = best_per_leak[a][1]
            print(f"  leak {a:g}: rho {r['rho']:g} sigma_in {r['sigma_in']:g} lambda {r['lambda']:.0e}  "
                  f"val acc {r['val_accuracy']:.4f}  F1 {r['val_macro_f1']:.4f}")
    print(f"[{experiment}] selected leak {sel['leak']:g} readout {sel['readout']} rho {sel['rho']:g} "
          f"sigma_in {sel['sigma_in']:g} lambda {sel['lambda']:.0e}: val acc {val_m['accuracy']:.4f} "
          f"macro-F1 {val_m['macro_f1']:.4f}  max|W_out| {sel['max_abs_W_out']:.3f}  grid {grid_time:.0f} s")
    print("val per-class F1: " + "  ".join(f"{n[:8]} {f:.2f}" for n, f in zip(data.CLASS_NAMES,
                                                                             val_m["per_class_f1"])))
    if edges:
        print(f"NOTE: selected value on the grid edge for {', '.join(edges)}")

    if g.get("seed_spread"):
        t0 = time.perf_counter()
        spread, spread_rows = seed_spread(best_per_leak, g["leak"], seed, fit, val, experiment)
        summary["seed_spread"] = {
            "what": f"each leak's best rho / sigma_in / lambda on seed {seed}, rerun with seeds "
                    f"{seed + 1}..{seed + N_SPREAD_SEEDS - 1} (val only); the pick stays on seed {seed}",
            "per_leak": spread, "time_s": time.perf_counter() - t0}
        _write_csv(p["results"] / "seed_spread.csv", spread_rows)
        (p["results"] / "tune.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"seed spread ({N_SPREAD_SEEDS} seeds, val acc; seed {seed} is the grid's own value):")
        for s in spread:
            print(f"  leak {s['leak']:g}: seed {seed} {s['val_accuracy'][0]:.4f}  mean {s['acc_mean']:.4f} "
                  f"+- {s['acc_std']:.4f}  min {s['acc_min']:.4f}  max {s['acc_max']:.4f}  "
                  f"(F1 mean {s['f1_mean']:.4f} +- {s['f1_std']:.4f})")
        print(f"seed spread {summary['seed_spread']['time_s']:.0f} s")
    return summary


def seed_spread(best_per_leak: dict, leaks, seed: int, fit: data.Split, val: data.Split,
                experiment: str) -> tuple[list[dict], list[dict]]:
    """Val accuracy of each leak's best setting on N_SPREAD_SEEDS reservoir seeds (Q10e). Val only."""
    per_leak, rows = [], []
    for a in leaks:
        r = best_per_leak[a][1]
        runs = [(seed, r["val_accuracy"], r["val_macro_f1"])]
        for s in range(seed + 1, seed + N_SPREAD_SEEDS):
            res = make_reservoir(reservoir_base(s), r["rho"], r["sigma_in"])
            W_out, b_out, _ = ridge_solve(ridge_prepare(features(res, fit.X, a, r["readout"]), fit.y), r["lambda"])
            m = evaluate(val.y, features(res, val.X, a, r["readout"]) @ W_out.T + b_out)
            runs.append((s, m["accuracy"], m["macro_f1"]))
        for s, acc, f1 in runs:
            rows.append({"experiment": experiment, "leak": a, "readout": r["readout"], "rho": r["rho"],
                         "sigma_in": r["sigma_in"], "lambda": r["lambda"], "seed": s,
                         "val_accuracy": acc, "val_macro_f1": f1})
        acc = np.array([x[1] for x in runs])
        f1 = np.array([x[2] for x in runs])
        per_leak.append({"leak": a, "rho": r["rho"], "sigma_in": r["sigma_in"], "lambda": r["lambda"],
                         "seeds": [x[0] for x in runs], "val_accuracy": acc.tolist(), "val_macro_f1": f1.tolist(),
                         "acc_mean": float(acc.mean()), "acc_std": float(acc.std(ddof=1)),
                         "acc_min": float(acc.min()), "acc_max": float(acc.max()),
                         "f1_mean": float(f1.mean()), "f1_std": float(f1.std(ddof=1))})
    return per_leak, rows


def _plot_heatmaps(cells: dict, rhos, sigmas, label: str, path: Path) -> None:
    plt = _plt()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ("val_accuracy", "val_macro_f1"), ("val accuracy", "val macro-F1")):
        M = np.array([[cells[(r, s)][key] for s in sigmas] for r in rhos])
        im = ax.imshow(M, origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(sigmas)), [f"{s:g}" for s in sigmas])
        ax.set_yticks(range(len(rhos)), [f"{r:g}" for r in rhos])
        ax.set_xlabel(r"$\sigma_{in}$")
        ax.set_ylabel(r"$\rho$")
        ax.set_title(f"{title} (best $\\lambda$ per cell)\n{label}", fontsize=9)
        for i, j in itertools.product(range(M.shape[0]), range(M.shape[1])):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", color="w", fontsize=8)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- stage: diag (val only)


def diag(out_root: Path) -> dict:
    """Diagnostics of DIR's selected model on fit/val only (Q8d). Never touches the test split."""
    p = _paths(out_root)
    summary, sel, res = _load_selection(p)
    splits, _ = data.load_splits()
    fit, val = splits["fit"], splits["val"]
    W_out, b_out, _ = ridge_solve(ridge_prepare(features(res, fit.X, sel["leak"], sel["readout"]), fit.y),
                                  sel["lambda"])
    val_acc = evaluate(val.y, features(res, val.X, sel["leak"], sel["readout"]) @ W_out.T + b_out)["accuracy"]
    if val_acc != summary["val"]["accuracy"]:
        raise SystemExit(f"refit val accuracy {val_acc} != tune.json {summary['val']['accuracy']}")
    arrays = {**res, "W_out": W_out, "b_out": b_out}
    out = diagnostics(arrays, W_out, fit, val, sel, p)
    (p["results"] / "diagnostics.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _print_diag(out)
    print(f"diagnostics -> {_rel(p['results'] / 'diagnostics.json')} and {_rel(p['figures'])}")
    return out


def _print_diag(d: dict) -> None:
    r = d["reservoir"]
    print(f"rho achieved {r['rho_achieved']:.3f}  ||W_res||_2 {r['W_res_norm2']:.3f}  leak {r['leak']:g}")
    print("linear probes (val acc): " + "  ".join(f"t={q['t']} {q['val_accuracy']:.4f}"
                                                  for q in d["linear_probes_val"]))
    print("||dx[T]/dx[t]||_2 median: " + "  ".join(f"t={t} {v:.1e}"
                                                  for t, v in d["jacobian_norm_dxT_dxt"]["median_at_t"].items()))
    e = d["esp_empirical"]
    print(f"ESP: max ||x_a[T] - x_b[T]|| {e['max_dist_at_T']:.1e}, first t with max < 1e-6: "
          f"{e['first_t_max_dist_below_1e-6']}")


# ---------------------------------------------------------------- stage: fxval (val only)


def fxval(out_root: Path) -> dict:
    """Fixed-point accuracy of DIR's selected model on val (2026-11-26). Never touches the test split.

    Same readout refit and power-of-2 rescale as `final`, then fixedpoint.run_fixed with HW_CONFIG (the
    refit_common.h types) against fixedpoint.run_float (float64), both on the scaled weights.
    """
    p = _paths(out_root)
    summary, sel, res = _load_selection(p)
    if sel["readout"] != "last":
        raise SystemExit(f"fxval supports only the x[T] readout ('last'); this run selected {sel['readout']!r}")
    leak = float(sel["leak"])
    leak_shift = fixedpoint.leak_shift(leak)
    splits, _ = data.load_splits()
    fit, val = splits["fit"], splits["val"]

    W_out, b_out, _ = ridge_solve(ridge_prepare(features(res, fit.X, leak, "last"), fit.y), sel["lambda"])
    arrays = {**res, "W_out": W_out, "b_out": b_out}
    _, z_val = metrics.forward_batch(*export.as_roles("esn", arrays), val.X, leak=leak)
    val_check = evaluate(val.y, z_val)["accuracy"]
    if val_check != summary["val"]["accuracy"]:
        raise SystemExit(f"refit val accuracy {val_check} != tune.json {summary['val']['accuracy']}")
    k, arrays_hw, clipped = readout_scale(arrays)
    roles = export.as_roles("esn", arrays_hw)

    t0 = time.perf_counter()
    ref = fixedpoint.run_float(roles, val.X, leak=leak)
    fx = fixedpoint.run_fixed(roles, val.X, fixedpoint.HW_CONFIG, leak=leak)
    cmp = fixedpoint.compare(fx, ref, val.y)
    m_fx = evaluate(val.y, fx["z"])
    st = fx["stats"]
    out = {
        "model": {k_: sel[k_] for k_ in ("seed", "rho", "sigma_in", "sigma_b", "lambda", "leak", "readout")},
        "leak_shift": leak_shift,
        "split": "val",
        "config": fixedpoint.HW_CONFIG.describe(),
        "readout_scale_k": k,
        "weights_clipped": clipped,
        "val_float32_accuracy": val_check,
        "compare_fixed_vs_float64": cmp,
        "val_fixed_per_class_f1": m_fx["per_class_f1"],
        "overflows": {n: st[n] for n in ("acc_overflow", "state_overflow", "logit_overflow")},
        "inputs_clipped": st["input_clipped"],
        "max_abs_preact": st["max_abs_preact"],
        "max_abs_logit": st["max_abs_logit"],
        "time_s": time.perf_counter() - t0,
    }
    p["results"].mkdir(parents=True, exist_ok=True)
    (p["results"] / "fxval.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"leak {leak:g} (shift {leak_shift})  rho {sel['rho']:g}  sigma_in {sel['sigma_in']:g}  "
          f"lambda {sel['lambda']:.0e}  readout scale k={k}")
    print(f"VAL float64 acc {cmp['acc_float']:.4f}  fixed acc {cmp['acc']:.4f}  "
          f"drop {cmp['acc_drop_pp']:+.2f} pp  agreement {cmp['agreement']:.4f} ({cmp['n_disagree']} windows)")
    print(f"macro-F1 float64 {cmp['f1_float']:.4f}  fixed {cmp['f1']:.4f}  "
          f"max|dx[T]| {cmp['max_dx']:.2e}  mean|dx[T]| {cmp['mean_dx']:.2e}  max|dz| {cmp['max_dz']:.2e}")
    print("fixed per-class F1: " + "  ".join(f"{n[:8]} {f:.2f}" for n, f in zip(data.CLASS_NAMES,
                                                                               m_fx["per_class_f1"])))
    print(f"overflows {out['overflows']}  inputs clipped {out['inputs_clipped']}  "
          f"weights clipped {sum(clipped.values())}  ({out['time_s']:.0f} s)")
    print(f"-> {_rel(p['results'] / 'fxval.json')}")
    return out


# ---------------------------------------------------------------- stage: final


def final(out_root: Path, force: bool, timing_windows: int, threads: int | None) -> dict:
    """Refit the readout on fit, evaluate the test split once, parity check, export, timing, diagnostics."""
    p = _paths(out_root)
    out = p["results"] / "final.json"
    if out.exists() and not force:
        raise SystemExit(f"{_rel(out)} exists: the test set was already evaluated. Use --force to redo it.")
    summary, sel, res = _load_selection(p)
    if sel["readout"] != "last":
        raise SystemExit(f"final/export supports only the x[T] readout ('last'); this run selected readout "
                         f"{sel['readout']!r} (the mean readout was cancelled, Q10a).")
    leak = float(sel["leak"])
    leak_shift = fixedpoint.leak_shift(leak)  # refuse a leak the hardware can't shift, before touching test
    regen = make_reservoir(reservoir_base(sel["seed"]), sel["rho"], sel["sigma_in"], sel["sigma_b"])
    regen_identical = all(np.array_equal(regen[k], res[k]) for k in res)

    splits, _ = data.load_splits()
    fit, val, test = splits["fit"], splits["val"], splits["test"]

    # Q5a: refit the readout on the fit split only, with the selected lambda.
    W_out, b_out, cond = ridge_solve(ridge_prepare(features(res, fit.X, leak, "last"), fit.y), sel["lambda"])
    arrays = {**res, "W_out": W_out, "b_out": b_out}
    _, z_val = metrics.forward_batch(*export.as_roles("esn", arrays), val.X, leak=leak)
    val_check = evaluate(val.y, z_val)["accuracy"]
    if val_check != summary["val"]["accuracy"]:
        raise SystemExit(f"refit val accuracy {val_check} != tune.json {summary['val']['accuracy']}")

    # Q4: power-of-2 readout rescale if W_out / b_out would saturate.
    k, arrays_hw, clipped = readout_scale(arrays)
    if any(clipped[n] for n in ("refit_W_in", "refit_W_res", "refit_b_res")):
        raise RuntimeError(f"reservoir weights saturate their fixed-point types: {clipped}")
    roles32 = export.as_roles("esn", arrays_hw)
    roles64 = tuple(a.astype(np.float64) for a in roles32)

    # Q5b: parity, NumPy float32 vs float64 on the exported (scaled) weights.
    parity, z32 = {}, {}
    for name, split in (("val", val), ("test", test)):
        _, z32[name] = metrics.forward_batch(*roles32, split.X, leak=leak)
        _, z64 = metrics.forward_batch(*roles64, split.X.astype(np.float64), leak=leak)
        d = np.abs(z32[name] - z64).max(axis=1)
        parity[name] = {"max_abs_logit_diff": float(d.max()), "median_abs_logit_diff": float(np.median(d)),
                        "n_windows_over_1e-4": int(np.sum(d > 1e-4)),
                        "class_changes": int(np.sum(metrics.predict(z32[name]) != metrics.predict(z64)))}
        if name == "test":
            parity["golden_max_abs_logit_diff"] = float(d[:export.GOLDEN_N].max())
    if parity["test"]["class_changes"]:
        raise RuntimeError(f"float32 vs float64: {parity['test']['class_changes']} test class changes")
    if parity["golden_max_abs_logit_diff"] > PARITY_GOLDEN_LIMIT:
        raise RuntimeError(f"float32 vs float64 golden-window logit mismatch "
                           f"{parity['golden_max_abs_logit_diff']:.2e} > {PARITY_GOLDEN_LIMIT:g}")

    _, z_test_unscaled = metrics.forward_batch(*export.as_roles("esn", arrays), test.X, leak=leak)
    if not np.array_equal(metrics.predict(z_test_unscaled), metrics.predict(z32["test"])):
        raise RuntimeError("readout rescale changed a test class")
    test_m = evaluate(test.y, z32["test"])

    params = metrics.param_counts(arrays_hw, trainable=("W_out", "b_out"))
    macs = metrics.mac_counts(data.N_IN, N_H, data.N_CLASSES, data.T)
    if params != EXPECTED_PARAMS or macs["recurrent_path_per_step"] != EXPECTED_MACS_PER_STEP:
        raise RuntimeError(f"params {params} / MACs per step {macs['recurrent_path_per_step']} differ from the spec")

    d = export.export_model("esn", arrays_hw, test.X, out_root=p["artifacts"], leak=leak)
    reservoir_meta = json.loads((p["build"] / "reservoir.json").read_text(encoding="utf-8"))
    # tune-time reservoir.json files written before 2026-11-25 say "final"; the export always uses the current name
    readout_name = READOUT_LEGACY.get(reservoir_meta["readout"], reservoir_meta["readout"])
    (d / "reservoir.json").write_text(
        json.dumps({**reservoir_meta, "readout": readout_name, "readout_scale_k": k}, indent=2) + "\n",
        encoding="utf-8")

    timing = metrics.time_per_window(lambda u: metrics.forward_window(*roles32, u, leak=leak),
                                     test.X[:timing_windows])
    np.savez(p["results"] / "timing_samples.npz", samples_us=timing.pop("samples_us"))

    result = {
        **summary,
        "selected": {**summary["selected"], "leak": leak, "readout": sel["readout"]},
        "leak": leak,
        "leak_shift": leak_shift,
        "params": params,
        "macs": macs,
        "test": test_m,
        "test_metrics_from": "NumPy float32 forward_batch with the exported (scaled) weights",
        "val_refit_accuracy": val_check,
        "readout": {"lambda": sel["lambda"], "cond": cond, "scale_k": k, "scale": 2.0 ** -k,
                    "max_abs_W_out_unscaled": float(np.abs(W_out).max()),
                    "max_abs_b_out_unscaled": float(np.abs(b_out).max()),
                    "max_abs_W_out_exported": float(np.abs(arrays_hw["W_out"]).max()),
                    "max_abs_b_out_exported": float(np.abs(arrays_hw["b_out"]).max()),
                    "saturated_after_scale": clipped},
        "parity": {**parity, "rule": f"fail on any test class change or golden max > {PARITY_GOLDEN_LIMIT:g}; "
                                     "whole-split max reported only"},
        "reservoir_regenerates_identically": regen_identical,
        "timing_forward_window": timing,
        "export_dir": _rel(d),
        "environment": _environment(threads),
    }
    p["results"].mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"leak {leak:g} (shift {leak_shift})  rho {sel['rho']:g}  sigma_in {sel['sigma_in']:g}  "
          f"lambda {sel['lambda']:.0e}")
    print(f"TEST acc {test_m['accuracy']:.4f} macro-F1 {test_m['macro_f1']:.4f}  "
          f"(parity test max {parity['test']['max_abs_logit_diff']:.1e}, golden max "
          f"{parity['golden_max_abs_logit_diff']:.1e}, class changes 0)")
    print(f"readout scale k={k}  max|W_out| {result['readout']['max_abs_W_out_unscaled']:.3f} -> "
          f"{result['readout']['max_abs_W_out_exported']:.3f}  timing median {timing['median']:.1f} us/window")
    print(f"exported {_rel(d)}")

    diag_out = diagnostics(arrays_hw, W_out, fit, val, sel, p)
    (p["results"] / "diagnostics.json").write_text(json.dumps(diag_out, indent=2) + "\n", encoding="utf-8")
    _print_diag(diag_out)
    print(f"diagnostics -> {_rel(p['results'] / 'diagnostics.json')} and {_rel(p['figures'])}")
    return result


# ---------------------------------------------------------------- diagnostics (Q6; fit and val only)


def diagnostics(arrays: dict, W_out_unscaled: np.ndarray, fit: data.Split, val: data.Split, sel: dict,
                p: dict) -> dict:
    plt = _plt()
    fig_dir = p["figures"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    leak, readout = float(sel["leak"]), sel["readout"]
    res = {k: arrays[k] for k in ("W_in", "W_res", "b_res")}
    res64 = {k: v.astype(np.float64) for k, v in res.items()}
    out = {"model": {k: sel[k] for k in ("seed", "rho", "sigma_in", "sigma_b", "lambda", "leak", "readout")}}

    # Weight stats and histograms.
    out["weights"] = {name: {"max_abs": float(np.abs(a).max()), "mean": float(a.mean()), "std": float(a.std())}
                      for name, a in {**arrays, "W_out_unscaled": W_out_unscaled}.items()}
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.2))
    for ax, name in zip(axes, ("W_in", "W_res", "b_res", "W_out")):
        ax.hist(arrays[name].ravel(), bins=50)
        ax.set_title(f"{name} (max |.| {np.abs(arrays[name]).max():.3f})")
    fig.tight_layout()
    fig.savefig(fig_dir / "weight_histograms.png", dpi=120)
    plt.close(fig)

    # W_out norm and val accuracy against lambda, for the selected reservoir (from grid.csv).
    rows = [r for r in _read_csv(p["results"] / "grid.csv")
            if float(r["rho"]) == sel["rho"] and float(r["sigma_in"]) == sel["sigma_in"]
            and float(r.get("leak", 1.0)) == leak]
    lam = np.array([float(r["lambda"]) for r in rows])
    out["readout_vs_lambda"] = [{k: float(r[k]) for k in ("lambda", "val_accuracy", "W_out_fro", "max_abs_W_out",
                                                         "cond")} for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(lam, [float(r["W_out_fro"]) for r in rows], "o-", label="||W_out||_F")
    ax.loglog(lam, [float(r["max_abs_W_out"]) for r in rows], "s-", label="max |W_out|")
    ax.axhline(2.0, color="r", ls=":", label="ap_fixed<16,2> limit")
    ax.set_xlabel(r"$\lambda$")
    ax2 = ax.twinx()
    ax2.semilogx(lam, [float(r["val_accuracy"]) for r in rows], "k^--", label="val acc")
    ax2.set_ylabel("val accuracy")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"rho {sel['rho']:g}, sigma_in {sel['sigma_in']:g}, leak {leak:g}", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "readout_vs_lambda.png", dpi=120)
    plt.close(fig)

    # Spectral radius, ||W_res||_2, eigenvalues. With a leak, the linearized step is (1-a) I + a W_res.
    eig = np.linalg.eigvals(res64["W_res"])
    norm2 = float(np.linalg.norm(res64["W_res"], 2))
    out["reservoir"] = {"rho_target": sel["rho"], "rho_achieved": float(np.abs(eig).max()), "W_res_norm2": norm2,
                        "leak": leak, "rho_effective_leaky": float(np.abs((1 - leak) + leak * eig).max()),
                        "esp_sufficient_norm2_lt_1": bool(norm2 < 1.0)}
    fig, ax = plt.subplots(figsize=(5, 5))
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), "k-", lw=0.8, label="unit circle")
    ax.plot(sel["rho"] * np.cos(th), sel["rho"] * np.sin(th), "r:", lw=0.8, label=r"$\rho$ target")
    ax.scatter(eig.real, eig.imag, s=10, label="W_res")
    if leak != 1.0:
        e2 = (1 - leak) + leak * eig
        ax.scatter(e2.real, e2.imag, s=10, marker="x", label="(1-a) + a W_res")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    ax.set_title("eigenvalues")
    fig.tight_layout()
    fig.savefig(fig_dir / "eigenvalues.png", dpi=120)
    plt.close(fig)

    # States: traces and the readout features on val.
    rv = run_states(res, val.X, leak=leak, keep_all=True)
    if leak == 1.0:
        out["run_states_matches_forward_batch"] = bool(np.array_equal(rv["xT"], final_states(res, val.X)))
    feat = rv["xT"] if readout == "last" else rv["mean"]
    out["readout_features_val"] = {"readout": readout, "max_abs": float(np.abs(feat).max()),
                                   "frac_abs_gt_0.95": float(np.mean(np.abs(feat) > 0.95)),
                                   "mean_abs": float(np.abs(feat).mean())}
    first_of_class = [int(np.flatnonzero(val.y == c)[0]) for c in range(data.N_CLASSES)]
    fig, axes = plt.subplots(2, 3, figsize=(14, 6), sharex=True, sharey=True)
    for ax, c, i in zip(axes.ravel(), range(data.N_CLASSES), first_of_class):
        ax.plot(rv["X"][i], lw=0.5)
        ax.set_title(f"{data.CLASS_NAMES[c]} (val window {i})", fontsize=9)
    fig.supxlabel("t")
    fig.supylabel("x[t]")
    fig.tight_layout()
    fig.savefig(fig_dir / "state_traces.png", dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(feat.ravel(), bins=80)
    ax.set_title(f"readout features ({'x[T]' if readout == 'last' else 'mean x[t]'}) over val, all neurons")
    fig.tight_layout()
    fig.savefig(fig_dir / "readout_features_hist.png", dpi=120)
    plt.close(fig)
    del rv

    # Linear probes: ridge on x[t] at earlier steps, lambda chosen on val per step.
    kf = run_states(res, fit.X, leak=leak, keep=PROBE_STEPS)["kept"]
    kv = run_states(res, val.X, leak=leak, keep=PROBE_STEPS)["kept"]
    probes = []
    for t in PROBE_STEPS:
        prep = ridge_prepare(kf[t], fit.y)
        best = None
        for lam_ in LAMBDA_WIDE:
            Wp, bp, _ = ridge_solve(prep, lam_)
            m = evaluate(val.y, kv[t] @ Wp.T + bp)
            key = (m["accuracy"], m["macro_f1"], lam_)
            if best is None or key > best[0]:
                best = (key, {"t": t, "lambda": lam_, "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"]})
        probes.append(best[1])
    out["linear_probes_val"] = probes
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([q["t"] for q in probes], [q["val_accuracy"] for q in probes], "o-")
    ax.set_xlabel("probe step t")
    ax.set_ylabel("val accuracy")
    ax.set_title("linear probes on x[t]")
    fig.tight_layout()
    fig.savefig(fig_dir / "linear_probes.png", dpi=120)
    plt.close(fig)

    # State Jacobian ||dx[T]/dx[t]||_2, float64: dx[s]/dx[s-1] = (1-a) I + a diag(1 - h[s]^2) W_res.
    T = data.T
    rj = run_states(res64, val.X[:N_JACOBIAN_WINDOWS].astype(np.float64), leak=leak, keep_all=True)
    Hs = rj["H"]
    norms = np.empty((len(Hs), T))
    I = np.eye(N_H)
    for w in range(len(Hs)):
        G = np.eye(N_H)
        for t in range(T - 1, -1, -1):  # G = dx[T]/dx[t]; step t+1 uses h[t+1] = Hs[w, t]
            G = G @ ((1.0 - leak) * I + leak * (1.0 - Hs[w, t] ** 2)[:, None] * res64["W_res"])
            norms[w, t] = np.linalg.norm(G, 2)
    med = np.median(norms, axis=0)
    out["jacobian_norm_dxT_dxt"] = {"windows": len(Hs),
                                    "median_at_t": {str(t): float(med[t]) for t in (0, 32, 64, 96, T - 1)}}
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(range(T), med, label="median")
    ax.fill_between(range(T), np.percentile(norms, 10, axis=0), np.percentile(norms, 90, axis=0), alpha=0.3,
                    label="10-90 %")
    ax.set_xlabel("t")
    ax.set_ylabel(r"$\|\partial x[T] / \partial x[t]\|_2$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "jacobian_norm.png", dpi=120)
    plt.close(fig)

    # Empirical echo state property: same windows from x[0] = 0 and from a random x[0], float64.
    U = val.X[:N_ESP_WINDOWS].astype(np.float64)
    x0 = np.random.default_rng(sel["seed"] + 1).uniform(-1.0, 1.0, size=(len(U), N_H))
    Sa = run_states(res64, U, leak=leak, keep_all=True)["X"]
    Sb = run_states(res64, U, leak=leak, x0=x0, keep_all=True)["X"]
    dist = np.linalg.norm(Sa - Sb, axis=2)  # [N][T+1]
    below = np.flatnonzero(dist.max(axis=0) < 1e-6)
    out["esp_empirical"] = {"windows": len(U), "x0_random": "uniform(-1, 1), default_rng(seed + 1)",
                            "max_dist_at_T": float(dist[:, -1].max()),
                            "median_dist_at_T": float(np.median(dist[:, -1])),
                            "first_t_max_dist_below_1e-6": int(below[0]) if below.size else None}
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(range(T + 1), np.median(dist, axis=0), label="median")
    ax.semilogy(range(T + 1), dist.max(axis=0), label="max")
    ax.set_xlabel("t")
    ax.set_ylabel(r"$\|x_a[t] - x_b[t]\|_2$")
    ax.set_title("ESP test: x[0] = 0 vs random x[0]")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "esp_state_forgetting.png", dpi=120)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- CLI


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tune", "diag", "fxval", "final"])
    ap.add_argument("--out", type=Path, required=True,
                    help="write results/, build/ and artifacts/ under this directory (must be outside the repo "
                         "and on the same drive)")
    ap.add_argument("--experiment", choices=sorted(EXPERIMENTS), default="A", help="tune: which grid (default A)")
    ap.add_argument("--seed", type=int, default=SEED, help="tune: reservoir seed (default 0)")
    ap.add_argument("--threads", type=int, default=None, help="BLAS threads (default: the library's choice)")
    ap.add_argument("--timing-windows", type=int, default=256, help="final: test windows to time (batch 1)")
    ap.add_argument("--force", action="store_true", help="final: allow re-evaluating the test set")
    args = ap.parse_args()
    out_root = args.out.resolve()
    if out_root.is_relative_to(REPO_ROOT):
        raise SystemExit(f"--out {out_root} is inside the repo; use e.g. ..\\refit-runs\\esn-A")
    try:
        os.path.relpath(out_root, REPO_ROOT)
    except ValueError:  # Windows: a different drive has no path relative to the repo
        raise SystemExit(f"--out {out_root} is not on the same drive as the repo ({REPO_ROOT}); paths are "
                         f"recorded relative to the repo root, so use e.g. ..\\refit-runs\\esn-A") from None
    limit = threadpool_limits(limits=args.threads, user_api="blas") if args.threads else None
    try:
        if args.stage == "tune":
            tune(args.experiment, args.seed, out_root, args.threads)
        elif args.stage == "diag":
            diag(out_root)
        elif args.stage == "fxval":
            fxval(out_root)
        else:
            final(out_root, args.force, args.timing_windows, args.threads)
    finally:
        if limit is not None:
            limit.restore_original_limits()


if __name__ == "__main__":
    main()
