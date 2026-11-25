"""Shared MC metrics (spec/model_spec.md section 2, context doc section 9).

Model-agnostic: everything takes predictions, weight arrays, or a NumPy forward function.

- classification_metrics: accuracy, macro-F1, per-class F1, confusion matrix.
- param_counts, mac_counts: parameter and MAC counts (mac_counts reproduces the spec section 2 table).
- forward_window / forward_batch: the shared float NumPy recurrent loop used by BOTH the ESN and the RNN
  for timing and golden vectors: x[t] = tanh(W_rec x[t-1] + W_in u[t] + b), z = W_out x[T] + b_out.
  With leak rate a < 1 (leaky ESN): x[t] = (1 - a) x[t-1] + a tanh(...). a = 1 runs the plain update.
- time_per_window: per-window latency harness (warm-up, repeats, median and spread).
"""

from __future__ import annotations

import os
import platform
import sys
import time
from typing import Callable, Iterable, Mapping

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_info, threadpool_limits


# ---------------------------------------------------------------- classification


def predict(logits: np.ndarray) -> np.ndarray:
    """argmax over the last axis; on a tie the lower index wins (spec section 3)."""
    return np.argmax(logits, axis=-1)


def classification_metrics(y_true, y_pred, n_classes: int = 6) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(n_classes))
    return {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class_f1": f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist(),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),  # rows = true, cols = pred
    }


# ---------------------------------------------------------------- model size and cost


def param_counts(arrays: Mapping[str, np.ndarray], trainable: Iterable[str]) -> dict:
    trainable = set(trainable)
    unknown = trainable - set(arrays)
    if unknown:
        raise KeyError(f"trainable names not in arrays: {sorted(unknown)}")
    return {
        "trainable": int(sum(np.size(a) for k, a in arrays.items() if k in trainable)),
        "total": int(sum(np.size(a) for a in arrays.values())),
    }


def mac_counts(n_in: int = 6, n_h: int = 64, n_out: int = 6, T: int = 128) -> dict:
    """Inference MACs for a single-layer tanh recurrence with a readout on the final state only.

    Bias additions are not counted as MACs.
    """
    recurrent = n_h * n_h
    inp = n_h * n_in
    return {
        "recurrent_per_step": recurrent,
        "input_per_step": inp,
        "recurrent_path_per_step": recurrent + inp,
        "recurrent_path_per_window": (recurrent + inp) * T,
        "readout_per_window": n_out * n_h,
        "total_per_window": (recurrent + inp) * T + n_out * n_h,
        "tanh_per_step": n_h,
        "tanh_per_window": n_h * T,
    }


# ---------------------------------------------------------------- shared NumPy reference loop


def forward_window(W_in, W_rec, b, W_out, b_out, u, return_step1: bool = False, leak: float = 1.0):
    """Run one window u [T][N_in] from x[0] = 0. Returns (x[T], z) or (x[T], z, x[1]).

    Arithmetic happens in the dtype of the arrays passed in, so the same loop serves float32 timing
    and float64 golden-vector generation. leak = 1 is the plain (non-leaky) update, unchanged.
    """
    x = np.zeros(W_rec.shape[0], dtype=np.result_type(W_rec, u))
    x1 = None
    leaky = leak != 1.0
    a = x.dtype.type(leak)
    for t in range(u.shape[0]):
        y = np.tanh(W_rec @ x + W_in @ u[t] + b)
        x = (1 - a) * x + a * y if leaky else y
        if t == 0:
            x1 = x
    z = W_out @ x + b_out
    return (x, z, x1) if return_step1 else (x, z)


def forward_batch(W_in, W_rec, b, W_out, b_out, U, leak: float = 1.0):
    """Same math as forward_window for U [N][T][N_in] at once (for fast evaluation, not timing)."""
    X = np.zeros((U.shape[0], W_rec.shape[0]), dtype=np.result_type(W_rec, U))
    leaky = leak != 1.0
    a = X.dtype.type(leak)
    for t in range(U.shape[1]):
        Y = np.tanh(X @ W_rec.T + U[:, t] @ W_in.T + b)
        X = (1 - a) * X + a * Y if leaky else Y
    return X, X @ W_out.T + b_out


# ---------------------------------------------------------------- latency


def cpu_model() -> str:
    """Readable CPU name, e.g. "AMD Ryzen 7 9800X3D 8-Core Processor" (platform.processor() as fallback)."""
    try:
        if sys.platform == "win32":
            import winreg
            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            import subprocess
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, check=True).stdout.strip()
    except Exception:  # best effort: never fail a run over a label
        pass
    return platform.processor() or platform.machine()


def machine_info(blas_threads: int | None = None) -> dict:
    """Where a result was produced: CPU model, logical CPU count, BLAS threads, library versions."""
    blas = [
        {k: d.get(k) for k in ("internal_api", "version", "num_threads")}
        for d in threadpool_info()
        if d.get("user_api") == "blas"
    ]
    return {
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": blas,
        "blas_threads_limit": blas_threads,
    }


def time_per_window(
    forward: Callable[[np.ndarray], object],
    windows: np.ndarray,
    warmup: int = 50,
    repeats: int = 5,
    blas_threads: int | None = 1,
) -> dict:
    """Time forward(u) for each window in `windows`, `repeats` passes after `warmup` untimed calls.

    Every call is timed on its own with perf_counter_ns, so the result is per-window latency at batch
    size 1. BLAS is limited to `blas_threads` threads (default 1: tiny 64x64 matvecs gain nothing from
    threading and the numbers get noisier). Returns statistics in microseconds plus the raw samples.
    """
    limit = threadpool_limits(limits=blas_threads, user_api="blas") if blas_threads else None
    try:
        for i in range(warmup):
            forward(windows[i % len(windows)])
        samples = np.empty(repeats * len(windows), dtype=np.int64)
        k = 0
        for _ in range(repeats):
            for u in windows:
                t0 = time.perf_counter_ns()
                forward(u)
                samples[k] = time.perf_counter_ns() - t0
                k += 1
        info = machine_info(blas_threads)
    finally:
        if limit is not None:
            limit.restore_original_limits()
    us = samples / 1e3
    p5, p25, p50, p75, p95 = np.percentile(us, [5, 25, 50, 75, 95])
    return {
        "unit": "us per window (batch 1)",
        "n_windows": int(len(windows)),
        "repeats": int(repeats),
        "warmup": int(warmup),
        "median": float(p50),
        "p25": float(p25),
        "p75": float(p75),
        "iqr": float(p75 - p25),
        "p5": float(p5),
        "p95": float(p95),
        "min": float(us.min()),
        "mean": float(us.mean()),
        "std": float(us.std()),
        "machine": info,
        "samples_us": us,
    }
