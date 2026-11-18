#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ReFIT-RNN v1.3 numerical diagnostic (numdiag-v1).

Purpose
-------
Replay the first training epoch of ReFIT-RNN-v1.3 exactly (same data, split,
normalization, seed, initialization, DataLoader order, Adam and clipping), with
no validation, early stopping or plots. Dump RAW tensors so that two runs (e.g.
AMD vs Intel Colab, or two Windows runs) can be compared numerically, not only
by SHA-256.

Standalone: imports nothing from refit_rnn_v1_3_singlecell.py. The data and
model code below are copies of v1.3 and must stay equivalent in behaviour. The
script prints the same step-1 SHA-256 lines as the v1.3 log and labels each
one with the known trajectory it matches (TA / TB / C), so you can confirm the
replay is faithful.

Step 1 also gets a float64 reference (the same float32 initial weights and
inputs, computed in float64), so each run's own float32 rounding error can be
measured and compared with the A-vs-B difference.

Usage (run as a fresh process; MKL settings must be in place before torch loads)
--------------------------------------------------------------------------------
Capture (one run = one .npz + one .json in <root>/exp/numdiag/):
  python refit_rnn_v1_3_numdiag.py                      # 1 thread, MKLDNN on, MKL_CBWR unset
  python refit_rnn_v1_3_numdiag.py --threads 14         # Windows default thread count (trajectory C)
  python refit_rnn_v1_3_numdiag.py --mkldnn off
  python refit_rnn_v1_3_numdiag.py --cbwr COMPATIBLE    # sets MKL_CBWR before torch is imported
  python refit_rnn_v1_3_numdiag.py --mkl-verbose 2>&1 | tee numdiag_mklverbose.txt
  python refit_rnn_v1_3_numdiag.py --download           # fresh Colab VM without the dataset

Compare two captures (numpy only; torch is not imported):
  python refit_rnn_v1_3_numdiag.py --compare A.npz B.npz
"""

import argparse
import contextlib
import copy
import hashlib
import json
import os
import platform
import random
import re
import sys
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

NUMDIAG_VERSION = "numdiag-v1"


def parse_args():
    p = argparse.ArgumentParser(description="ReFIT-RNN v1.3 first-epoch numerical diagnostic")
    p.add_argument("--root", type=Path, default=None,
                   help="project root that contains data/UCI HAR Dataset "
                        "(default: /content/refit on Colab, else three levels above this script)")
    p.add_argument("--out", type=Path, default=None, help="output directory (default: <root>/exp/numdiag)")
    p.add_argument("--tag", default=None, help="label for output files (default: derived from CPU and settings)")
    p.add_argument("--threads", type=int, default=1,
                   help="intra-op and inter-op thread count (execution setting; Colab used 1)")
    p.add_argument("--mkldnn", choices=("on", "off"), default="on")
    p.add_argument("--cbwr", default=None,
                   help="value for MKL_CBWR (e.g. COMPATIBLE, AVX2, AUTO); set before torch is imported")
    p.add_argument("--aten-cpu-capability", default=None,
                   help="value for ATEN_CPU_CAPABILITY (e.g. default, avx2); set before torch is imported")
    p.add_argument("--mkl-verbose", action="store_true",
                   help="log MKL calls during the float32 step 1 only")
    p.add_argument("--steps", type=int, default=0,
                   help="optimizer steps to replay (default 0 = one full epoch, 87 batches)")
    p.add_argument("--download", action="store_true", help="download UCI-HAR if it is missing")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("A_NPZ", "B_NPZ"),
                   help="compare two capture files instead of running a capture")
    return p.parse_args()


ARGS = parse_args()

# Environment that MKL / ATen read at load time: set it BEFORE numpy/torch are imported.
if not ARGS.compare:
    if "torch" in sys.modules:
        sys.exit("ERROR: torch is already imported; MKL settings would not apply. Run as a fresh process.")
    if ARGS.cbwr is not None:
        os.environ["MKL_CBWR"] = ARGS.cbwr
    if ARGS.aten_cpu_capability is not None:
        os.environ["ATEN_CPU_CAPABILITY"] = ARGS.aten_cpu_capability
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # as in v1.3

import numpy as np

# ----------------------------------------------------------------------------
# Constants (copied from v1.3; do not change)
# ----------------------------------------------------------------------------
SEED = 42
INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, TIME_STEPS = 6, 64, 6, 128
BATCH_SIZE, LEARNING_RATE, GRAD_CLIP = 64, 0.001, 1.0
CHANNELS = ("body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z")
DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
EXPECTED_TRAIN_SUBJECTS = [5, 6, 7, 8, 11, 14, 16, 17, 19, 21, 22, 23, 26, 28, 29, 30]
EXPECTED_VAL_SUBJECTS = [1, 3, 15, 25, 27]
PARAMS = ("rnn.weight_ih_l0", "rnn.weight_hh_l0", "rnn.bias_ih_l0", "rnn.bias_hh_l0", "fc.weight", "fc.bias")
ENV_KEYS = ("MKL_CBWR", "MKL_ENABLE_INSTRUCTIONS", "MKL_DEBUG_CPU_TYPE", "MKL_NUM_THREADS",
            "OMP_NUM_THREADS", "ATEN_CPU_CAPABILITY", "KMP_AFFINITY", "KMP_DETERMINISTIC_REDUCTION",
            "DNNL_MAX_CPU_ISA", "ONEDNN_MAX_CPU_ISA")

# Fingerprints from the logs (v1.3 / v1.2a, seed 42).
KNOWN = {
    "input": {"974eb497c08e1d34523bb6fcdf06ca5939d1978a93f6608e55f0f5c4c197192e": "all known runs"},
    "labels": {"937b3e22967d8c82eb76fb9b463c46920d5f1e31817e2f13c81e93c4ebf370cc": "all known runs"},
    "init": {"4f9d7db12b7051d4c402e5fb02b735df00f94a2507d12e79ad6092af9452dd87": "all known runs"},
    "logits": {
        "f8984c7127e312dec9ff3af60f6fbcf54cd34c40a1a7af8e3d481d1f0a947add": "TA (AMD EPYC 7B12 Colab)",
        "7db2cd81e371869e2c04fb13b4581999da2956e1ec035ec9531e1a0c6ce99598": "TB (Intel Colab) and C (Windows)",
    },
    "grad_hh": {
        "08a049de77af0673ae76210746e7387136fba7d4d37465570988d3c3c2ec53ab": "TA",
        "3a443d31188a11ac22de7ef13a5e7da234b449955ec5b88a1324e53363ef02ef": "TB",
        "57d74a09ea1e5114f878cbb049e0644b555ff5ea0172cb06a522a5e254a23d56": "C",
    },
    "post": {
        "cdf1577e66a7cbd0551570643c27de65b95dca78df4eb0496125bc584181b21f": "TA",
        "470ce40ce373687d30dbfdb4bf41c3e1a6977f083b7cfd86cca7e1466fd707f0": "TB",
        "ef9527d3365fb251e30456db4c57c2714ba5e29f27b0578a94d19e9fa5764767": "C",
    },
    # Weights at the start of epoch 2 (= after the 87 steps of epoch 1).
    "epoch2_start": {
        "f7e05e5d6c9f06d46acd85ae32ae398d4390f2d6bd429873ac96574276e274f5": "TA",
        "bac01e9b1ae4f93b9ef955c87fc8b9fee62b8b7047697c23fa7e558be09be46a": "TB",
        "6215456b81e163e59f8e86a2cf1b2e6870ab2b47eb79a414c8dcb045c43c8675": "C",
    },
    # v1.3 epoch-1 table row: train loss | train acc | mean preclip norm
    "epoch1_row": {
        "1.67627 | 24.68% | 5.03407": "TA",
        "1.67191 | 24.52% | 1.03959": "TB",
    },
}


def known(kind, value):
    return KNOWN[kind].get(value, "no known match")


# ----------------------------------------------------------------------------
# Numerical comparison helpers (numpy only)
# ----------------------------------------------------------------------------
def err_metrics(a, b):
    """Error of a against reference b (arithmetic in float64)."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    d = np.abs(a64 - b64)
    ref_abs = np.abs(b64)
    ref_max = float(ref_abs.max()) if ref_abs.size else 0.0
    floor = 1e-3 * ref_max if ref_max > 0 else float(np.finfo(np.float32).tiny)
    ref_floored = np.maximum(ref_abs, floor)
    ref_norm = float(np.sqrt(np.sum(b64 * b64)))
    ulp32 = np.spacing(ref_floored.astype(np.float32)).astype(np.float64)
    out = {
        "n": int(a.size),
        "max_abs": float(d.max()) if d.size else 0.0,
        "rmse": float(np.sqrt(np.mean(d * d))) if d.size else 0.0,
        "rel_l2": float(np.sqrt(np.sum(d * d)) / ref_norm) if ref_norm > 0 else float("nan"),
        "max_rel_floored": float((d / ref_floored).max()) if d.size else 0.0,
        "max_ulp32": float((d / ulp32).max()) if d.size else 0.0,
        "n_bitdiff": None,
    }
    if a.dtype == b.dtype:
        ua = np.ascontiguousarray(a).view(f"u{a.itemsize}")
        ub = np.ascontiguousarray(b).view(f"u{b.itemsize}")
        out["n_bitdiff"] = int(np.count_nonzero(ua != ub))
    return out


HEADER = (f"{'quantity':<26} {'pair':<15} {'max_abs':>10} {'rmse':>10} {'rel_l2':>10} "
          f"{'max_rel*':>10} {'max_ulp32*':>10} {'bitdiff/n':>13}")
FOOTNOTE = ("* max_rel and max_ulp32 floor |ref| at 1e-3 * max|ref| so near-zero entries do not dominate;\n"
            "  max_ulp32 = error divided by the float32 spacing of the reference value.")


def fmt_row(label, pair, m):
    bd = "-" if m["n_bitdiff"] is None else f"{m['n_bitdiff']}/{m['n']}"
    return (f"{label:<26} {pair:<15} {m['max_abs']:10.3e} {m['rmse']:10.3e} {m['rel_l2']:10.3e} "
            f"{m['max_rel_floored']:10.3e} {m['max_ulp32']:10.3g} {bd:>13}")


def flat(d, prefix, k=None):
    parts = [d[prefix + p] if k is None else d[prefix + p][k] for p in PARAMS]
    return np.concatenate([np.asarray(x).ravel() for x in parts])


def step1_items(d):
    """(label, float32 value, float64 reference) for the step-1 quantities."""
    return [
        ("logits (step 1)", d["s1__logits"], d["f64__logits"]),
        ("hidden states (step 1)", d["s1__states"], d["f64__states"]),
        ("loss (step 1)", d["steps__loss"][0], d["f64__loss"]),
        ("preclip norm (step 1)", d["steps__preclip_norm"][0], d["f64__preclip_norm"]),
        ("grad W_hh pre-clip", d["steps__gradpre__rnn.weight_hh_l0"][0], d["f64__gradpre__rnn.weight_hh_l0"]),
        ("grad all params pre-clip", flat(d, "steps__gradpre__", 0), flat(d, "f64__gradpre__")),
        ("weights after step 1", flat(d, "steps__post__", 0), flat(d, "f64__post__")),
    ]


def timestep_profile(a, b, steps=(1, 2, 4, 8, 16, 32, 64, 96, 128)):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    rows = []
    for t in steps:
        d = np.abs(a[:, t - 1, :] - b[:, t - 1, :])
        ref = b[:, t - 1, :]
        ref_norm = float(np.sqrt(np.sum(ref * ref)))
        rows.append((t, float(d.max()), float(np.sqrt(np.sum(d * d)) / ref_norm) if ref_norm > 0 else float("nan")))
    return rows


def load_npz(path):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    meta = json.loads(d.pop("meta_json").item())
    return d, meta


def describe(meta):
    t = meta["torch"]
    return (f"{meta['cpu'].get('model_name') or meta['cpu'].get('platform_processor')} | "
            f"threads={t['num_threads']}/{t['num_interop_threads']} | mkldnn={t['mkldnn_enabled']} | "
            f"MKL_CBWR={meta['env'].get('MKL_CBWR')} | cap={t['cpu_capability']} | "
            f"torch={t['version']} | py={meta['python']} | {meta['timestamp']}")


def compare(a_path, b_path):
    A, ma = load_npz(a_path)
    B, mb = load_npz(b_path)
    print("=" * 72)
    print(f"NUMDIAG COMPARE ({NUMDIAG_VERSION})")
    print(f"A: {a_path}\n   {describe(ma)}")
    print(f"B: {b_path}\n   {describe(mb)}")
    print("=" * 72)

    same_inputs = True
    for key in ("batch__x", "batch__y") + tuple(f"init__{p}" for p in PARAMS):
        if A[key].dtype != B[key].dtype or not np.array_equal(A[key], B[key]):
            same_inputs = False
            print(f"WARNING: {key} differs between A and B; this is not a like-for-like comparison")
    if same_inputs:
        print("First-batch inputs, labels and initial weights: bitwise identical in A and B")

    fa, fb = ma["fingerprints"], mb["fingerprints"]
    print("\nSTEP-1 FINGERPRINTS (v1.3 log quantities)")
    for key in ("logits_sha", "loss", "preclip_norm", "grad_hh_sha", "post_sha"):
        mark = "same" if fa[key] == fb[key] else "DIFFERENT"
        print(f"  {key:<13} A {fa[key][:20]:<20}  B {fb[key][:20]:<20}  {mark}")

    print("\nSTEP-1 ERROR TABLE (reference is the second member of each pair)")
    print(HEADER)
    ratios = []
    for (label, a32, a64), (_, b32, b64) in zip(step1_items(A), step1_items(B)):
        ab = err_metrics(a32, b32)
        aa = err_metrics(a32, a64)
        bb = err_metrics(b32, b64)
        rr = err_metrics(a64, b64)
        print(fmt_row(label, "A vs B", ab))
        print(fmt_row("", "A vs A.f64", aa))
        print(fmt_row("", "B vs B.f64", bb))
        print(fmt_row("", "A.f64 vs B.f64", rr))
        own = max(aa["rel_l2"], bb["rel_l2"])
        ratios.append((label, ab["rel_l2"], own, ab["rel_l2"] / own if own > 0 else float("nan")))
    print(FOOTNOTE)

    print("\nROUNDOFF SCALE CHECK: rel_l2(A vs B) / max(rel_l2(A vs A.f64), rel_l2(B vs B.f64))")
    for label, ab, own, ratio in ratios:
        print(f"  {label:<26} A-vs-B {ab:10.3e}   own float32 error {own:10.3e}   ratio {ratio:8.3g}")
    print("  Ratio of order 1 (about 0.1 to 10): the A-B gap is the same size as each run's own float32")
    print("  rounding error. Ratio much larger than 10: the gap is bigger than rounding alone explains.")

    print("\nHIDDEN-STATE ERROR BY TIMESTEP (step 1; over 64 windows x 64 neurons)")
    print(f"{'t':>4} {'A vs B max_abs':>15} {'A vs B rel_l2':>14} {'A vs A.f64 max':>15} {'B vs B.f64 max':>15}")
    pab = timestep_profile(A["s1__states"], B["s1__states"])
    paa = timestep_profile(A["s1__states"], A["f64__states"])
    pbb = timestep_profile(B["s1__states"], B["f64__states"])
    for (t, m1, r1), (_, m2, _), (_, m3, _) in zip(pab, paa, pbb):
        print(f"{t:4d} {m1:15.3e} {r1:14.3e} {m2:15.3e} {m3:15.3e}")

    n = min(len(A["steps__loss"]), len(B["steps__loss"]))
    print(f"\nDIVERGENCE OVER {n} REPLAYED STEPS (float32; weights after each step)")
    print(f"{'step':>5} {'loss A':>11} {'loss B':>11} {'norm A':>10} {'norm B':>10} "
          f"{'W rel_l2 A-B':>13} {'W max_abs A-B':>14}")
    for k in sorted({1, 2, 3, 5, 10, 20, 40, 60, 80, n} & set(range(1, n + 1))):
        m = err_metrics(flat(A, "steps__post__", k - 1), flat(B, "steps__post__", k - 1))
        print(f"{k:5d} {float(A['steps__loss'][k - 1]):11.6f} {float(B['steps__loss'][k - 1]):11.6f} "
              f"{float(A['steps__preclip_norm'][k - 1]):10.4f} {float(B['steps__preclip_norm'][k - 1]):10.4f} "
              f"{m['rel_l2']:13.3e} {m['max_abs']:14.3e}")
    for name, meta in (("A", ma), ("B", mb)):
        s = meta.get("epoch_summary")
        if s:
            print(f"Epoch-1 summary {name}: train loss {s['train_loss']:.5f}, "
                  f"train acc {100 * s['train_accuracy']:.2f}%, mean preclip norm {s['mean_preclip_norm']:.5f}")
    return 0


if ARGS.compare:
    sys.exit(compare(*ARGS.compare))

# ----------------------------------------------------------------------------
# Capture mode. Import order follows v1.3 (numpy, sklearn, then torch).
# ----------------------------------------------------------------------------
import sklearn
from sklearn.model_selection import GroupShuffleSplit
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def configure_torch(args):
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(args.threads)
    except RuntimeError as exc:
        print(f"WARNING: could not set inter-op threads: {exc}")
    torch.backends.mkldnn.enabled = (args.mkldnn == "on")


def reproducibility():  # copy of v1.3
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception as exc:
        print(f"WARNING: deterministic algorithms unavailable: {exc}")


def default_root():
    if Path("/content").is_dir():
        return Path("/content/refit")
    here = Path(__file__).resolve()
    return here.parents[2] if len(here.parents) > 2 else Path.cwd()


def cpu_info():
    info = {"platform_processor": platform.processor() or None, "machine": platform.machine(),
            "model_name": None, "vendor_id": None, "flags_of_interest": None, "logical_cpus": os.cpu_count()}
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        text = cpuinfo.read_text(errors="replace")
        for key, field in (("model_name", "model name"), ("vendor_id", "vendor_id")):
            m = re.search(rf"^{field}\s*:\s*(.+)$", text, re.M)
            if m:
                info[key] = m.group(1).strip()
        m = re.search(r"^flags\s*:\s*(.+)$", text, re.M)
        if m:
            flags = set(m.group(1).split())
            info["flags_of_interest"] = sorted(flags & {"sse4_2", "avx", "avx2", "fma", "f16c", "avx512f",
                                                        "avx512bw", "avx512vl", "avx512_vnni", "avx_vnni",
                                                        "amx_tile"})
    elif sys.platform == "win32":
        try:
            import winreg  # read-only lookup of the CPU name
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                info["model_name"] = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
                info["vendor_id"] = str(winreg.QueryValueEx(key, "VendorIdentifier")[0]).strip()
        except OSError:
            pass
    return info


def cpu_capability():
    try:
        return torch.backends.cpu.get_cpu_capability()
    except Exception as exc:
        return f"unavailable ({exc})"


def default_tag(args, cpu):
    name = cpu.get("model_name") or cpu.get("platform_processor") or "cpu"
    name = re.sub(r"\(R\)|\(TM\)|\bCPU\b|@.*$", "", name)
    name = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-")[:40] or "cpu"
    cbwr = re.sub(r"[^A-Za-z0-9]+", "-", os.environ.get("MKL_CBWR") or "unset")
    return f"{name}_t{args.threads}_dnn-{args.mkldnn}_cbwr-{cbwr}"


def mkl_verbose_ctx():
    try:
        return torch.backends.mkl.verbose(torch.backends.mkl.VERBOSE_ON)
    except Exception as exc:
        print(f"WARNING: MKL verbose unavailable: {exc}")
        return contextlib.nullcontext()


# --- data: copies of v1.3 ----------------------------------------------------
def ensure_dataset(data_dir: Path, allow_download: bool):
    if (data_dir / "train" / "Inertial Signals").is_dir() and (data_dir / "test" / "Inertial Signals").is_dir():
        print(f"Dataset: existing directory {data_dir}")
        return
    if not allow_download:
        raise FileNotFoundError(f"Dataset not found at {data_dir} (pass --download or --root)")
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    archive = data_dir.parent / "UCI_HAR_Dataset.zip"
    print(f"Downloading official UCI-HAR dataset to {archive} ...", flush=True)
    urllib.request.urlretrieve(DATASET_URL, archive)
    try:
        with zipfile.ZipFile(archive) as zf:
            expected = "UCI HAR Dataset/"
            valid_members = []
            for member in zf.infolist():
                name = member.filename
                if name.startswith("__MACOSX/") or name.endswith(".DS_Store"):
                    continue
                parts = Path(name).parts
                if (not parts or ".." in parts or Path(name).is_absolute()
                        or "\\" in name or not name.startswith(expected)):
                    raise ValueError(f"Unexpected archive member: {name}")
                valid_members.append(member)
            zf.extractall(path=data_dir.parent, members=valid_members)
    finally:
        archive.unlink(missing_ok=True)
    if not (data_dir / "train" / "Inertial Signals").is_dir():
        raise RuntimeError("UCI-HAR archive did not produce expected directory structure")


def load_partition(data_dir: Path, split: str):
    directory = data_dir / split / "Inertial Signals"
    arrays = []
    for channel in CHANNELS:
        path = directory / f"{channel}_{split}.txt"
        arr = np.loadtxt(path, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != TIME_STEPS:
            raise ValueError(f"Invalid signal shape {path}: {arr.shape}")
        arrays.append(arr)
    x = np.stack(arrays, axis=2).astype(np.float32)  # [samples,128,6]
    y = np.loadtxt(data_dir / split / f"y_{split}.txt", dtype=np.int64).reshape(-1) - 1
    subjects = np.loadtxt(data_dir / split / f"subject_{split}.txt", dtype=np.int64).reshape(-1)
    assert len(x) == len(y) == len(subjects)
    assert x.shape[1:] == (TIME_STEPS, INPUT_SIZE)
    assert np.isfinite(x).all()
    assert np.all((y >= 0) & (y < OUTPUT_SIZE))
    return x, y, subjects


def load_train_split(data_dir: Path):
    """Training partition exactly as v1.3 split_normalize() builds it."""
    x_off, y_off, s_off = load_partition(data_dir, "train")
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, val_idx = next(split.split(x_off, y_off, groups=s_off))
    train_subjects = sorted(set(s_off[train_idx].tolist()))
    val_subjects = sorted(set(s_off[val_idx].tolist()))
    if ((len(train_idx), len(val_idx)) != (5551, 1801) or train_subjects != EXPECTED_TRAIN_SUBJECTS
            or val_subjects != EXPECTED_VAL_SUBJECTS):
        raise RuntimeError(f"Split differs from the fixed ReFIT partition: {len(train_idx)}/{len(val_idx)} "
                           f"train={train_subjects} val={val_subjects}")
    x_train_raw = x_off[train_idx]
    means = np.mean(x_train_raw, axis=(0, 1), dtype=np.float64).astype(np.float32)
    stds = np.std(x_train_raw, axis=(0, 1), dtype=np.float64).astype(np.float32)
    safe_stds = np.maximum(stds, np.float32(1e-8))
    x_train = ((x_train_raw - means) / safe_stds).astype(np.float32)
    return x_train, y_off[train_idx], train_subjects, val_subjects


def make_train_loader(x_train, y_train):  # as v1.3 loaders(), training loader only
    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.int64)))
    g = torch.Generator().manual_seed(SEED)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, generator=g, num_workers=0)


# --- model and hashing: copies of v1.3 ----------------------------------------
class ReFIT_VanillaRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, num_layers=1,
                          nonlinearity="tanh", batch_first=True, bidirectional=False)
        self.fc = nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE)

    def forward(self, x, return_states=False):
        all_states, _ = self.rnn(x)
        logits = self.fc(all_states[:, -1, :])
        return (logits, all_states) if return_states else logits


def model_sha256(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def array_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def train_step(model, optimizer, criterion, x, y):
    """One v1.3 training step, same op order as run_epoch(). Returns detached copies."""
    optimizer.zero_grad(set_to_none=True)
    logits, states = model(x, return_states=True)
    loss = criterion(logits, y)
    loss.backward()
    grad_pre = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
    grad_post = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    weight_before_sha = model_sha256(model)
    optimizer.step()
    return {"logits": logits.detach().clone(), "states": states.detach().clone(),
            "loss": loss.detach().clone(), "norm": norm.detach().clone(),
            "grad_pre": grad_pre, "grad_post": grad_post, "weight_before_sha": weight_before_sha}


def capture(args):
    configure_torch(args)
    reproducibility()
    root = (args.root or default_root()).resolve()
    data_dir = root / "data" / "UCI HAR Dataset"
    out_dir = (args.out or (root / "exp" / "numdiag")).resolve()
    cpu = cpu_info()
    tag = args.tag or default_tag(args, cpu)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 72)
    print(f"ReFIT-RNN v1.3 numerical diagnostic ({NUMDIAG_VERSION})")
    print(f"CPU            : {cpu['model_name'] or cpu['platform_processor']} (vendor {cpu['vendor_id']})")
    if cpu["flags_of_interest"] is not None:
        print(f"CPU flags      : {' '.join(cpu['flags_of_interest'])}")
    print(f"Python/PyTorch : {platform.python_version()} / {torch.__version__}; NumPy {np.__version__}")
    print(f"Threads        : intra-op {torch.get_num_threads()}, inter-op {torch.get_num_interop_threads()}")
    print(f"MKLDNN enabled : {torch.backends.mkldnn.enabled}; MKL available: {torch.backends.mkl.is_available()}")
    print(f"CPU capability : {cpu_capability()}")
    print(f"MKL_CBWR       : {os.environ.get('MKL_CBWR')}; "
          f"ATEN_CPU_CAPABILITY: {os.environ.get('ATEN_CPU_CAPABILITY')}")
    print(f"Deterministic  : {torch.are_deterministic_algorithms_enabled()}; "
          f"default dtype {torch.get_default_dtype()}")
    print("=" * 72)

    ensure_dataset(data_dir, args.download)
    x_train, y_train, train_subjects, val_subjects = load_train_split(data_dir)
    print(f"Training windows: {len(x_train)}; train subjects {train_subjects}")

    model = ReFIT_VanillaRNN()
    init_sha = model_sha256(model)
    init_np = {n: p.detach().cpu().numpy().copy() for n, p in model.named_parameters()}
    ref_model = copy.deepcopy(model)  # float64 reference starts from the same float32 weights
    print(f"Initial model SHA256: {init_sha}  [{known('init', init_sha)}]")

    train_loader = make_train_loader(x_train, y_train)
    n_batches = len(train_loader)
    steps = n_batches if args.steps <= 0 else min(args.steps, n_batches)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    model.train(True)

    arrays = {}
    fp = {}
    loss_list, norm_list, correct_list, post_shas = [], [], [], []
    gradpre = {p: [] for p in PARAMS}
    gradpost = {p: [] for p in PARAMS}
    post = {p: [] for p in PARAMS}
    total_loss, correct, count, norm_sum = 0.0, 0, 0, 0.0
    first_x = first_y = None
    t0 = time.perf_counter()
    with torch.enable_grad():
        for k, (x, y) in enumerate(train_loader, start=1):
            if k > steps:
                break
            verbose = args.mkl_verbose and k == 1
            if verbose:
                print("----- MKL VERBOSE BEGIN: float32 step 1 (forward, backward, clip, Adam) -----", flush=True)
            with (mkl_verbose_ctx() if verbose else contextlib.nullcontext()):
                out = train_step(model, optimizer, criterion, x, y)
            if verbose:
                sys.stdout.flush()
                print("----- MKL VERBOSE END -----", flush=True)
            post_sha = model_sha256(model)
            post_shas.append(post_sha)
            if k == 1:
                first_x, first_y = x, y
                fp = {"input_sha": array_hash(x), "labels_sha": array_hash(y),
                      "logits_sha": array_hash(out["logits"]),
                      "loss": repr(float(out["loss"])), "preclip_norm": repr(float(out["norm"])),
                      "weight_before_sha": out["weight_before_sha"],
                      "grad_hh_sha": array_hash(out["grad_post"]["rnn.weight_hh_l0"]),
                      "post_sha": post_sha}
                arrays["batch__x"] = x.numpy().copy()
                arrays["batch__y"] = y.numpy().copy()
                arrays["s1__logits"] = out["logits"].numpy().copy()
                arrays["s1__states"] = out["states"].numpy().copy()
            loss_list.append(out["loss"].numpy().copy())
            norm_list.append(out["norm"].numpy().copy())
            batch_correct = int((out["logits"].argmax(dim=1) == y).sum())
            correct_list.append(batch_correct)
            for p in PARAMS:
                gradpre[p].append(out["grad_pre"][p].numpy().copy())
                gradpost[p].append(out["grad_post"][p].numpy().copy())
            for n, prm in model.named_parameters():
                post[n].append(prm.detach().numpy().copy())
            # Epoch accumulators exactly as v1.3 run_epoch().
            total_loss += float(out["loss"]) * len(y)
            correct += batch_correct
            count += len(y)
            norm_sum += float(out["norm"])
    elapsed = time.perf_counter() - t0

    arrays["steps__loss"] = np.stack(loss_list)
    arrays["steps__preclip_norm"] = np.stack(norm_list)
    arrays["steps__correct"] = np.array(correct_list, dtype=np.int64)
    for p in PARAMS:
        arrays[f"init__{p}"] = init_np[p]
        arrays[f"steps__gradpre__{p}"] = np.stack(gradpre[p])
        arrays[f"steps__gradpost__{p}"] = np.stack(gradpost[p])
        arrays[f"steps__post__{p}"] = np.stack(post[p])

    # Float64 reference of step 1: same initial weights and batch, float64 arithmetic.
    ref = ref_model.double()
    ref.train(True)
    ref_opt = torch.optim.Adam(ref.parameters(), lr=LEARNING_RATE)
    with torch.enable_grad():
        r = train_step(ref, ref_opt, criterion, first_x.double(), first_y)
    arrays["f64__logits"] = r["logits"].numpy().copy()
    arrays["f64__states"] = r["states"].numpy().copy()
    arrays["f64__loss"] = r["loss"].numpy().copy()
    arrays["f64__preclip_norm"] = r["norm"].numpy().copy()
    ref_params = dict(ref.named_parameters())
    for p in PARAMS:
        arrays[f"f64__gradpre__{p}"] = r["grad_pre"][p].numpy().copy()
        arrays[f"f64__post__{p}"] = ref_params[p].detach().numpy().copy()

    # --- console report ---------------------------------------------------------
    print("\nSTEP 1 FINGERPRINT (compare with the v1.3 'FIRST OPTIMIZER UPDATE' block of epoch 1)")
    print(f"Input SHA256   : {fp['input_sha']}  [{known('input', fp['input_sha'])}]")
    print(f"Labels SHA256  : {fp['labels_sha']}  [{known('labels', fp['labels_sha'])}]")
    print(f"Logits SHA256  : {fp['logits_sha']}  [{known('logits', fp['logits_sha'])}]")
    print(f"Batch loss     : {fp['loss']}")
    print(f"Preclip norm   : {fp['preclip_norm']}")
    print(f"Weight SHA256  : {fp['weight_before_sha']}  [{known('init', fp['weight_before_sha'])}]")
    print(f"Gradient SHA256: {fp['grad_hh_sha']}  [{known('grad_hh', fp['grad_hh_sha'])}]")
    print(f"After step 1   : {fp['post_sha']}  [{known('post', fp['post_sha'])}]")

    summary = None
    if steps == n_batches:
        summary = {"train_loss": total_loss / count, "train_accuracy": correct / count,
                   "mean_preclip_norm": norm_sum / steps, "epoch2_start_sha": post_shas[-1]}
        row = (f"{summary['train_loss']:.5f} | {summary['train_accuracy'] * 100:.2f}% | "
               f"{summary['mean_preclip_norm']:.5f}")
        print(f"\nEPOCH 1 REPLAY ({steps} steps, {elapsed:.2f} s)")
        print(f"Train loss | acc | mean preclip norm: {row}  [{known('epoch1_row', row)}]")
        print(f"Weights after epoch 1: {post_shas[-1]}  [{known('epoch2_start', post_shas[-1])}]")
    else:
        print(f"\nReplayed {steps} of {n_batches} steps ({elapsed:.2f} s); epoch summary needs the full epoch.")

    f64_metrics = {}
    print("\nSTEP-1 FLOAT32 vs FLOAT64 REFERENCE (this machine)")
    print(HEADER)
    for label, v32, v64 in step1_items(arrays):
        m = err_metrics(v32, v64)
        f64_metrics[label] = m
        print(fmt_row(label, "f32 vs f64", m))
    print(FOOTNOTE)
    print(f"\n{'t':>4} {'states f32 vs f64 max_abs':>26} {'rel_l2':>10}")
    for t, mx, rel in timestep_profile(arrays["s1__states"], arrays["f64__states"]):
        print(f"{t:4d} {mx:26.3e} {rel:10.3e}")

    meta = {
        "numdiag_version": NUMDIAG_VERSION,
        "timestamp": datetime.now().astimezone().isoformat(),
        "argv": sys.argv,
        "args": {k: (str(v) if v is not None else None) for k, v in vars(args).items()},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "cpu": cpu,
        "env": {k: os.environ.get(k) for k in ENV_KEYS},
        "torch": {
            "version": torch.__version__,
            "num_threads": torch.get_num_threads(),
            "num_interop_threads": torch.get_num_interop_threads(),
            "mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
            "mkl_available": bool(torch.backends.mkl.is_available()),
            "deterministic": bool(torch.are_deterministic_algorithms_enabled()),
            "default_dtype": str(torch.get_default_dtype()),
            "cpu_capability": cpu_capability(),
            "config": torch.__config__.show(),
        },
        "data": {"train_windows": int(len(x_train)), "train_subjects": train_subjects,
                 "val_subjects": val_subjects, "channels": list(CHANNELS)},
        "steps": steps,
        "n_batches": n_batches,
        "replay_seconds": elapsed,
        "init_sha": init_sha,
        "fingerprints": fp,
        "fingerprint_matches": {
            "logits": known("logits", fp["logits_sha"]),
            "grad_hh": known("grad_hh", fp["grad_hh_sha"]),
            "post": known("post", fp["post_sha"]),
            "epoch2_start": known("epoch2_start", post_shas[-1]) if summary else None,
        },
        "post_sha_per_step": post_shas,
        "epoch_summary": summary,
        "f32_vs_f64_step1": f64_metrics,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"{tag}_{stamp}"
    npz_path = Path(str(base) + ".npz")
    json_path = Path(str(base) + ".json")
    arrays["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(npz_path, **arrays)
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved: {npz_path}")
    print(f"Saved: {json_path}")
    print("Compare two captures with:  python refit_rnn_v1_3_numdiag.py --compare A.npz B.npz")
    return 0


sys.exit(capture(ARGS))
