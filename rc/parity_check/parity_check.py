"""Why does `python/rnn.py final` fail its NumPy/PyTorch logit check (max diff > 1e-4)?

Loads a trained RNN from a `rnn.py tune --out <run>` folder and computes its logits three ways:

    torch32  PyTorch float32, rnn.torch_logits (what `final` uses)
    np32     NumPy float32, metrics.forward_batch on the exported arrays (what `final` uses)
    np64     the same NumPy loop in float64 (the reference; export.py's golden vectors use float64 too)

For each pair it reports per-window logit and final-state differences, how many windows exceed the
1e-4 threshold, and how many windows change predicted class. It also traces the worst window step
by step (np32 vs np64), and prints the spectral radius of W_rec. The same checks run on Ronnie's
committed artifacts/rnn/weights.npz for comparison.

Test labels are never used: on the test split only the predictions of the three versions are
compared with each other. Validation accuracy is printed.

Changes nothing in python/ or artifacts/. Writes <run>/diag/parity.json.

Usage (from the repo root, venv active):
    python -X utf8 -u rc/parity_check/parity_check.py --run ..\\refit-runs\\ronnie-rnn-A
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

import data  # noqa: E402
import export  # noqa: E402
import metrics  # noqa: E402
import rnn  # noqa: E402

THRESHOLD = 1e-4  # rnn.py final's limit
PAIRS = (("torch32", "np32"), ("torch32", "np64"), ("np32", "np64"))
TRACE_STEPS = (1, 2, 4, 8, 16, 32, 64, 96, 128)


# ---------------------------------------------------------------- models


def model_from_checkpoint(path: Path) -> rnn.RNNClassifier:
    state = torch.load(path, weights_only=True)
    model = rnn.RNNClassifier()
    model.load_state_dict(state["state_dict"])
    model.eval()
    return model


def model_from_arrays(arrays: dict) -> rnn.RNNClassifier:
    """PyTorch model from spec arrays. The merged bias goes into bias_ih; bias_hh is zero."""
    model = rnn.RNNClassifier()
    with torch.no_grad():
        r = model.rnn
        r.weight_ih_l0.copy_(torch.from_numpy(arrays["W_x"]))
        r.weight_hh_l0.copy_(torch.from_numpy(arrays["W_rec"]))
        r.bias_ih_l0.copy_(torch.from_numpy(arrays["b"]))
        r.bias_hh_l0.zero_()
        model.readout.weight.copy_(torch.from_numpy(arrays["W_out"]))
        model.readout.bias.copy_(torch.from_numpy(arrays["b_out"]))
    model.eval()
    return model


# ---------------------------------------------------------------- forward passes


@torch.no_grad()
def torch_states(model: rnn.RNNClassifier, X: np.ndarray, batch: int = 1024) -> np.ndarray:
    out = [model.rnn(torch.from_numpy(X[i:i + batch]))[1][0] for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


def numpy_forward(arrays: dict, X: np.ndarray, dtype) -> tuple[np.ndarray, np.ndarray]:
    roles = [a.astype(dtype) for a in export.as_roles("rnn", arrays)]
    return metrics.forward_batch(*roles, X.astype(dtype))


def all_versions(model: rnn.RNNClassifier, arrays: dict, X: np.ndarray) -> dict:
    """{version: (final states, logits)}"""
    x64, z64 = numpy_forward(arrays, X, np.float64)
    x32, z32 = numpy_forward(arrays, X, np.float32)
    return {
        "torch32": (torch_states(model, X), rnn.torch_logits(model, X)),
        "np32": (x32, z32),
        "np64": (x64, z64),
    }


# ---------------------------------------------------------------- comparisons


def per_window_max(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(a.astype(np.float64) - b.astype(np.float64)).max(axis=1)


def pair_stats(va: tuple, vb: tuple) -> dict:
    dx = per_window_max(va[0], vb[0])
    dz = per_window_max(va[1], vb[1])
    return {
        "logit_max": float(dz.max()),
        "logit_max_window": int(dz.argmax()),
        "logit_median": float(np.median(dz)),
        "logit_p99": float(np.percentile(dz, 99)),
        "windows_over_threshold": int((dz > THRESHOLD).sum()),
        "state_max": float(dx.max()),
        "state_median": float(np.median(dx)),
        "class_changes": int((metrics.predict(va[1]) != metrics.predict(vb[1])).sum()),
    }


def trace_window(arrays: dict, u: np.ndarray) -> dict:
    """Step-by-step max |x32 - x64| for one window (matrix x vector loop, as metrics.forward_window)."""
    W32 = [a.astype(np.float32) for a in export.as_roles("rnn", arrays)]
    W64 = [a.astype(np.float64) for a in export.as_roles("rnn", arrays)]
    u32, u64 = u.astype(np.float32), u.astype(np.float64)
    x32 = np.zeros(W32[1].shape[0], dtype=np.float32)
    x64 = np.zeros(W64[1].shape[0], dtype=np.float64)
    diffs = []
    for t in range(u.shape[0]):
        x32 = np.tanh(W32[1] @ x32 + W32[0] @ u32[t] + W32[2])
        x64 = np.tanh(W64[1] @ x64 + W64[0] @ u64[t] + W64[2])
        diffs.append(float(np.abs(x32.astype(np.float64) - x64).max()))
    first = lambda lim: next((t + 1 for t, d in enumerate(diffs) if d > lim), None)
    return {
        "state_diff_at_step": {str(s): diffs[s - 1] for s in TRACE_STEPS if s <= len(diffs)},
        "first_step_over_1e-6": first(1e-6),
        "first_step_over_1e-4": first(1e-4),
    }


def model_report(name: str, model: rnn.RNNClassifier, arrays: dict, splits: dict) -> dict:
    W_rec = arrays["W_rec"].astype(np.float64)
    report = {
        "model": name,
        "spectral_radius_W_rec": float(np.max(np.abs(np.linalg.eigvals(W_rec)))),
        "max_abs_weight": {k: float(np.abs(v).max()) for k, v in arrays.items()},
    }
    for split_name in ("val", "test"):
        s = splits[split_name]
        v = all_versions(model, arrays, s.X)
        r = {
            "n": len(s),
            "max_abs_logit_np64": float(np.abs(v["np64"][1]).max()),
            "saturated_state_fraction_np64": float(np.mean(np.abs(v["np64"][0]) > 0.99)),
            "pairs": {f"{a}-{b}": pair_stats(v[a], v[b]) for a, b in PAIRS},
        }
        if split_name == "val":  # labels used on validation only
            r["accuracy"] = {k: float(np.mean(metrics.predict(z) == s.y)) for k, (_, z) in v.items()}
        worst = r["pairs"]["torch32-np32"]["logit_max_window"]
        r["worst_window"] = {"index": worst, **trace_window(arrays, s.X[worst])}
        report[split_name] = r
    return report


# ---------------------------------------------------------------- printing


def print_report(rep: dict) -> None:
    print(f"\n=== {rep['model']} ===")
    print(f"spectral radius of W_rec: {rep['spectral_radius_W_rec']:.4f}")
    print("max |weight|: " + ", ".join(f"{k} {v:.3f}" for k, v in rep["max_abs_weight"].items()))
    for split_name in ("val", "test"):
        r = rep[split_name]
        print(f"\n[{split_name}] {r['n']} windows, max |logit| {r['max_abs_logit_np64']:.2f}, "
              f"states with |x| > 0.99: {100 * r['saturated_state_fraction_np64']:.1f}%")
        if "accuracy" in r:
            print("  val accuracy: " + ", ".join(f"{k} {v:.4f}" for k, v in r["accuracy"].items()))
        print(f"  {'pair':16s} {'logit max':>10s} {'@window':>8s} {'median':>10s} {'p99':>10s} "
              f"{'>1e-4':>6s} {'state max':>10s} {'class chg':>9s}")
        for pair, p in r["pairs"].items():
            print(f"  {pair:16s} {p['logit_max']:10.2e} {p['logit_max_window']:8d} {p['logit_median']:10.2e} "
                  f"{p['logit_p99']:10.2e} {p['windows_over_threshold']:6d} {p['state_max']:10.2e} "
                  f"{p['class_changes']:9d}")
        w = r["worst_window"]
        steps = ", ".join(f"t{k} {v:.1e}" for k, v in w["state_diff_at_step"].items())
        print(f"  worst window {w['index']} (torch32-np32), np32 vs np64 state diff by step: {steps}")
        print(f"    first step > 1e-6: {w['first_step_over_1e-6']}, first step > 1e-4: {w['first_step_over_1e-4']}")


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="the --out folder of `rnn.py tune`")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    ap.add_argument("--no-ref", action="store_true", help="skip Ronnie's artifacts/rnn/weights.npz")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    ckpt = args.run / "build" / "rnn" / "selected.pt"
    tune = json.loads((args.run / "results" / "rnn" / "tune.json").read_text(encoding="utf-8"))
    channels = tuple(tune["channels"])
    split_cache: dict[tuple, dict] = {}

    def splits_for(ch: tuple) -> dict:
        if ch not in split_cache:
            split_cache[ch], _ = data.load_splits(channels=ch)
        return split_cache[ch]

    model = model_from_checkpoint(ckpt)
    reports = [model_report(f"your run ({args.run})", model, rnn.to_spec_arrays(model), splits_for(channels))]

    ref_npz = export.model_dir("rnn") / "weights.npz"
    if not args.no_ref and ref_npz.is_file():
        ref_arrays = export.load_weights("rnn")
        reports.append(model_report("Ronnie's committed model (artifacts/rnn/weights.npz)",
                                    model_from_arrays(ref_arrays), ref_arrays, splits_for(data.CHANNELS)))

    env = {**metrics.machine_info(), "torch": torch.__version__, "torch_threads": torch.get_num_threads()}
    print(f"threshold {THRESHOLD:g}; torch {env['torch']}, {env['torch_threads']} threads; "
          f"processor {env['processor']}")
    for rep in reports:
        print_report(rep)

    out_dir = args.run / "diag"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "parity.json"
    out.write_text(json.dumps({"threshold": THRESHOLD, "environment": env, "channels": list(channels),
                               "reports": reports}, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
