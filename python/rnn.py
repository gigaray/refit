"""RNN-x86 baseline (spec/model_spec.md sections 2-4): vanilla tanh RNN, 64 hidden, readout on h[T].

    h[t] = tanh(W_rec h[t-1] + W_x u[t] + b),  z = W_out h[T] + b_out,  b = b_ih + b_hh

Trained in PyTorch on CPU with cross-entropy. Two stages keep the test split untouched while tuning:

    python python/rnn.py tune     # grid on validation only -> results/rnn/{grid,history}.csv, tune.json,
                                  #   selected checkpoint in build/rnn/selected.pt
    python python/rnn.py final    # evaluate the test split ONCE -> results/rnn/final.json, and export
                                  #   artifacts/rnn/ (weights.npz, weights.h, golden/)

`final` refuses to run a second time unless --force. Use --out DIR for scratch runs.
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

import data
import export
import metrics

N_H = 64
RESULTS_DIR = data.REPO_ROOT / "results" / "rnn"

GRID = {
    "lr": [1e-3, 3e-3],
    "weight_decay": [0.0, 1e-4],
    "grad_clip": [1.0, None],
}


@dataclass(frozen=True)
class Config:
    lr: float
    weight_decay: float
    grad_clip: float | None
    batch_size: int = 64
    max_epochs: int = 300
    patience: int = 40
    seed: int = 0

    @property
    def name(self) -> str:
        clip = "none" if self.grad_clip is None else f"{self.grad_clip:g}"
        return f"lr{self.lr:g}_wd{self.weight_decay:g}_clip{clip}_s{self.seed}"


class RNNClassifier(nn.Module):
    def __init__(self, n_in: int = data.N_IN, n_h: int = N_H, n_out: int = data.N_CLASSES):
        super().__init__()
        self.rnn = nn.RNN(n_in, n_h, num_layers=1, nonlinearity="tanh", batch_first=True)
        self.readout = nn.Linear(n_h, n_out)

    def forward(self, u: torch.Tensor) -> torch.Tensor:  # u: [B][T][N_in], h[0] = 0
        _, h_T = self.rnn(u)
        return self.readout(h_T[0])


def to_spec_arrays(model: RNNClassifier) -> dict[str, np.ndarray]:
    """PyTorch parameters -> spec names (export.ARRAY_NAMES['rnn']), float32, b = b_ih + b_hh."""
    r = model.rnn
    get = lambda p: p.detach().cpu().numpy().astype(np.float32)
    return {
        "W_x": get(r.weight_ih_l0),
        "W_rec": get(r.weight_hh_l0),
        "b": get(r.bias_ih_l0) + get(r.bias_hh_l0),
        "W_out": get(model.readout.weight),
        "b_out": get(model.readout.bias),
    }


@torch.no_grad()
def torch_logits(model: RNNClassifier, X: np.ndarray, batch: int = 1024) -> np.ndarray:
    model.eval()
    out = [model(torch.from_numpy(X[i:i + batch])) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


def train_one(cfg: Config, fit: data.Split, val: data.Split, log=print) -> dict:
    """Train one config on fit, early-stop on val accuracy; returns best state and history."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = RNNClassifier()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    Xf, yf = torch.from_numpy(fit.X), torch.from_numpy(fit.y)
    Xv, yv = torch.from_numpy(val.X), torch.from_numpy(val.y)

    best = {"val_acc": -1.0, "val_loss": np.inf, "epoch": 0, "state": None}
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xf), generator=gen)
        total, n_seen = 0.0, 0
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xf[idx]), yf[idx])
            loss.backward()
            if cfg.grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            total += loss.item() * len(idx)
            n_seen += len(idx)

        model.eval()
        with torch.no_grad():
            zv = model(Xv)
            val_loss = loss_fn(zv, yv).item()
            val_acc = (zv.argmax(1) == yv).float().mean().item()
        train_loss = total / n_seen
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})
        if not np.isfinite(train_loss):
            log(f"  {cfg.name}: loss diverged at epoch {epoch}")
            break
        # Best = highest val accuracy; ties go to the lower val loss.
        if val_acc > best["val_acc"] or (val_acc == best["val_acc"] and val_loss < best["val_loss"]):
            best = {"val_acc": val_acc, "val_loss": val_loss, "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict())}
        if epoch % 10 == 0:
            log(f"  {cfg.name} ep {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f} / {val_acc:.4f}"
                f"  (best {best['val_acc']:.4f} @ {best['epoch']})")
        if epoch - best["epoch"] >= cfg.patience:
            break
    train_time = time.perf_counter() - t0
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return {"model": model, "best_epoch": best["epoch"], "epochs_run": len(history),
            "train_time_s": train_time, "history": history}


def evaluate(model: RNNClassifier, split: data.Split) -> dict:
    return metrics.classification_metrics(split.y, metrics.predict(torch_logits(model, split.X)), data.N_CLASSES)


def numpy_logits(arrays: dict, X: np.ndarray) -> np.ndarray:
    _, Z = metrics.forward_batch(*export.as_roles("rnn", arrays), X)
    return Z


def grid_configs(max_epochs: int, patience: int, seed: int) -> list[Config]:
    keys = list(GRID)
    return [Config(**dict(zip(keys, vals)), max_epochs=max_epochs, patience=patience, seed=seed)
            for vals in itertools.product(*(GRID[k] for k in keys))]


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _environment() -> dict:
    """Machine and thread settings recorded with every result: training on another CPU gives slightly
    different weights (float summation order), so results are only comparable with this attached."""
    return {**metrics.machine_info(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(), "device": "cpu"}


PARITY_GOLDEN_LIMIT = 1e-4  # max |logit_torch - logit_numpy| on the golden windows


def parity_check(z_torch: np.ndarray, z_np: np.ndarray, n_golden: int = export.GOLDEN_N,
                 limit: float = PARITY_GOLDEN_LIMIT) -> dict:
    """PyTorch vs. the shared NumPy float32 loop on the test split, the same way spec section 6 treats
    hardware: no predicted class may change on any window; the max logit difference is limited on the
    golden windows (the first `n_golden` test windows) only; the whole-split maximum is reported.
    float32 roundoff grows over 128 steps in a few sensitive windows (Abhijit's rc/parity_check,
    2026-11-23: 2 of 2947 test windows above 1e-4, no class change), so a whole-split max limit fails
    on correct exports. An export bug moves every window, so the golden limit still catches it."""
    diff = np.abs(np.asarray(z_torch, np.float64) - np.asarray(z_np, np.float64))
    per_window = diff.max(axis=1)
    flips = np.flatnonzero(metrics.predict(z_torch) != metrics.predict(z_np))
    report = {
        "rule": "no class change on any test window; max |dz| <= limit on golden windows; whole-split max reported",
        "class_changes": [int(i) for i in flips],
        "golden_windows": int(min(n_golden, len(per_window))),
        "golden_max_abs_logit_diff": float(per_window[:n_golden].max()),
        "golden_limit": limit,
        "max_abs_logit_diff": float(per_window.max()),
        "median_abs_logit_diff": float(np.median(diff)),
        "windows_over_limit": [int(i) for i in np.flatnonzero(per_window > limit)],
    }
    if flips.size:
        raise RuntimeError(f"NumPy/PyTorch predicted class differs on test windows {flips.tolist()}")
    if report["golden_max_abs_logit_diff"] > limit:
        raise RuntimeError(f"NumPy/PyTorch logit mismatch {report['golden_max_abs_logit_diff']:.2e} on the "
                           f"golden windows (limit {limit:.0e})")
    return report


def tune(max_epochs: int, patience: int, seed: int, results_dir: Path, ckpt: Path,
         channels: tuple[str, ...] = data.CHANNELS) -> dict:
    """Stage 1: grid search on validation only. Never touches the test split.

    Writes results/rnn/{grid.csv, history.csv, tune.json} and the selected model to `ckpt`.
    """
    torch.use_deterministic_algorithms(True)
    splits, _ = data.load_splits(channels=channels)
    fit, val = splits["fit"], splits["val"]

    grid_rows, hist_rows, trained = [], [], []
    t_grid = time.perf_counter()
    for cfg in grid_configs(max_epochs, patience, seed):
        print(f"config {cfg.name}")
        r = train_one(cfg, fit, val)
        m = evaluate(r["model"], val)
        trained.append((cfg, r, m))
        grid_rows.append({"config": cfg.name, **asdict(cfg),
                          "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                          "train_time_s": round(r["train_time_s"], 2),
                          "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"]})
        hist_rows += [{"config": cfg.name, **h} for h in r["history"]]
        print(f"  -> val acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}  "
              f"best epoch {r['best_epoch']}  {r['train_time_s']:.0f} s")
    grid_time = time.perf_counter() - t_grid
    _write_csv(results_dir / "grid.csv", grid_rows)
    _write_csv(results_dir / "history.csv", hist_rows)

    # Select on validation only: accuracy, then macro-F1, then grid order.
    best_i = max(range(len(trained)), key=lambda i: (trained[i][2]["accuracy"], trained[i][2]["macro_f1"], -i))
    cfg, r, val_m = trained[best_i]
    summary = {
        "model": "rnn",
        "channels": list(channels),
        "architecture": f"nn.RNN(tanh, {data.N_IN}->{N_H}, 1 layer) + Linear({N_H}->{data.N_CLASSES}) on h[T]",
        "selected_config": cfg.name,
        "hyperparameters": {**asdict(cfg), "optimizer": "Adam", "loss": "cross-entropy",
                            "selection": "max val accuracy, then val macro-F1, then grid order",
                            "early_stopping": "val accuracy (ties: lower val loss), best epoch restored"},
        "grid": GRID,
        "seed": seed,
        "best_epoch": r["best_epoch"],
        "epochs_run": r["epochs_run"],
        "train_time_s": r["train_time_s"],
        "grid_time_s": grid_time,
        "val": val_m,
        "environment": _environment(),
    }
    (results_dir / "tune.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": r["model"].state_dict(), "config": asdict(cfg)}, ckpt)
    print(f"selected {cfg.name}: val acc {val_m['accuracy']:.4f} macro-F1 {val_m['macro_f1']:.4f} "
          f"(checkpoint {ckpt})")
    return summary


def final(results_dir: Path, ckpt: Path, artifacts_root: Path, force: bool = False) -> dict:
    """Stage 2: the single test evaluation of the selected model, then export (spec section 4)."""
    out = results_dir / "final.json"
    if out.exists() and not force:
        raise SystemExit(f"{out} exists: the test set was already evaluated. Use --force to redo it.")
    summary = json.loads((results_dir / "tune.json").read_text(encoding="utf-8"))
    state = torch.load(ckpt, weights_only=True)
    if state["config"] != {k: summary["hyperparameters"].get(k) for k in state["config"]}:
        raise SystemExit(f"{ckpt} does not match {results_dir / 'tune.json'}; rerun tune")
    model = RNNClassifier()
    model.load_state_dict(state["state_dict"])
    arrays = to_spec_arrays(model)

    channels = tuple(summary["channels"])
    if channels != data.CHANNELS and artifacts_root == data.ARTIFACTS_DIR:
        raise SystemExit(f"tune used non-spec channels {channels}; use --out so artifacts/ is not overwritten")
    splits, _ = data.load_splits(channels=channels)
    val, test = splits["val"], splits["test"]
    val_check = evaluate(model, val)["accuracy"]
    if val_check != summary["val"]["accuracy"]:
        raise SystemExit(f"checkpoint val accuracy {val_check} != tune.json {summary['val']['accuracy']}")

    # NumPy forward (float32, shared loop) must match PyTorch (rule in parity_check).
    z_torch = torch_logits(model, test.X)
    z_np = numpy_logits(arrays, test.X)
    par = parity_check(z_torch, z_np)
    parity = par["max_abs_logit_diff"]

    test_m = metrics.classification_metrics(test.y, metrics.predict(z_np), data.N_CLASSES)
    test_torch_acc = float(np.mean(metrics.predict(z_torch) == test.y))

    d = export.export_model("rnn", arrays, test.X, out_root=artifacts_root)
    result = {
        **summary,
        "params": metrics.param_counts(arrays, trainable=arrays.keys()),
        "macs": metrics.mac_counts(data.N_IN, N_H, data.N_CLASSES, data.T),
        "test": test_m,
        "test_metrics_from": "NumPy float32 forward_batch with exported weights",
        "test_pytorch_accuracy": test_torch_acc,
        "numpy_vs_pytorch_max_abs_logit_diff": parity,
        "numpy_vs_pytorch_parity": par,
        "export_dir": d.relative_to(data.REPO_ROOT).as_posix() if d.is_relative_to(data.REPO_ROOT) else str(d),
        "environment": _environment(),
    }
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"TEST acc {test_m['accuracy']:.4f} macro-F1 {test_m['macro_f1']:.4f} "
          f"(PyTorch acc {test_torch_acc:.4f}, logit parity: golden {par['golden_max_abs_logit_diff']:.1e}, "
          f"all {parity:.1e}, {len(par['windows_over_limit'])} windows > {PARITY_GOLDEN_LIMIT:.0e}); exported {d}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tune", "final"])
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--channels", default=",".join(data.CHANNELS),
                    help="tune: comma-separated input channels (default: the spec's; others are ablations, use with --out)")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    ap.add_argument("--force", action="store_true", help="final: allow re-evaluating the test set")
    ap.add_argument("--out", type=Path, default=None,
                    help="write results/, artifacts/ and build/ under this directory instead of the repo")
    args = ap.parse_args()
    root = data.REPO_ROOT if args.out is None else args.out
    results_dir = root / "results" / "rnn"
    ckpt = root / "build" / "rnn" / "selected.pt"
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.stage == "tune":
        tune(args.max_epochs, args.patience, args.seed, results_dir, ckpt, tuple(args.channels.split(",")))
    else:
        final(results_dir, ckpt, root / "artifacts", args.force)


if __name__ == "__main__":
    main()
