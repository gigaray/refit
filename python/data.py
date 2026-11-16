"""Shared UCI-HAR data loader (spec/model_spec.md section 1).

Loads the six total_acc/body_gyro channels from `Inertial Signals/` as `[N][T][N_in]` float32 windows,
maps labels to `class = y - 1`, builds the subject-disjoint fit / validation / test splits, and
z-scores every split with per-channel statistics computed on the fit split only.

Usage (from the repo root):
    python python/data.py      # print split summary and write artifacts/norm.json

From code:
    from data import load_splits
    splits, norm = load_splits()
    X, y = splits["fit"].X, splits["fit"].y      # X: [6056][128][6] float32, y: int64 in 0..5
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "UCI HAR Dataset"
CACHE_DIR = REPO_ROOT / "data" / "cache"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
NORM_PATH = ARTIFACTS_DIR / "norm.json"

# Contract values (spec section 1 and 2). Channel order is fixed.
# total_acc keeps the gravity component, which is what separates SITTING / STANDING / LAYING;
# body_acc is total_acc with gravity filtered out (spec section 1 has the validation numbers).
CHANNELS = (
    "total_acc_x", "total_acc_y", "total_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
)
# Every raw inertial channel in the dataset (for ablations; the models use CHANNELS).
ALL_CHANNELS = (
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
)
BODY_ACC_CHANNELS = ALL_CHANNELS[:6]  # the original proposal's set (ablation only)
CLASS_NAMES = (
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING",
)
N_IN = len(CHANNELS)
N_CLASSES = len(CLASS_NAMES)
T = 128
TEST_SUBJECTS = (2, 4, 9, 10, 12, 13, 18, 20, 24)
VAL_SUBJECTS = (3, 5, 6, 15)  # sorted(np.random.default_rng(295).choice(train_subjects, 4, replace=False))


@dataclass
class Split:
    """One split, windows in dataset file order."""

    name: str
    X: np.ndarray        # [N][T][N_in] float32
    y: np.ndarray        # [N] int64, class = label - 1
    subject: np.ndarray  # [N] int64

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask: np.ndarray, name: str) -> "Split":
        return Split(name, self.X[mask], self.y[mask], self.subject[mask])


def _read_int_column(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.int64).reshape(-1)


def _load_all_channels(split: str, data_dir: Path, cache: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All 9 inertial channels as [N][T][9] float32 (ALL_CHANNELS order), labels - 1, subjects.

    Cached in data/cache/ (git-ignored) with the channel names stored alongside, and re-parsed only if
    the text files are newer than the cache.
    """
    split_dir = Path(data_dir) / split
    sources = [split_dir / "Inertial Signals" / f"{ch}_{split}.txt" for ch in ALL_CHANNELS]
    sources += [split_dir / f"y_{split}.txt", split_dir / f"subject_{split}.txt"]
    missing = [p for p in sources if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{missing[0]} not found; run `python scripts/get_data.py` first")

    use_cache = cache and Path(data_dir) == DATA_DIR
    cache_path = CACHE_DIR / f"{split}_all_channels.npz"
    if use_cache and cache_path.is_file() and cache_path.stat().st_mtime >= max(p.stat().st_mtime for p in sources):
        with np.load(cache_path) as z:
            if tuple(z["channels"].tolist()) == ALL_CHANNELS:
                return z["X"], z["y"], z["subject"]

    # Each channel file holds one window per row: [N][T]. Stack to [N][T][channels].
    n_ch = len(ALL_CHANNELS)
    X = np.stack([np.loadtxt(p, dtype=np.float64) for p in sources[:n_ch]], axis=-1).astype(np.float32)
    y = _read_int_column(sources[n_ch]) - 1
    subject = _read_int_column(sources[n_ch + 1])
    if X.shape[1:] != (T, n_ch) or not (len(X) == len(y) == len(subject)):
        raise ValueError(f"unexpected shapes in {split_dir}: X {X.shape}, y {y.shape}, subject {subject.shape}")
    if y.min() < 0 or y.max() >= N_CLASSES:
        raise ValueError(f"labels out of range in {split_dir}")
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, X=X, y=y, subject=subject, channels=np.array(ALL_CHANNELS))
    return X, y, subject


def load_raw(split: str, data_dir: Path = DATA_DIR, cache: bool = True,
             channels: tuple[str, ...] = CHANNELS) -> Split:
    """Load an official UCI-HAR split ("train" or "test") without normalization, as [N][T][len(channels)]."""
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    unknown = [c for c in channels if c not in ALL_CHANNELS]
    if unknown:
        raise ValueError(f"unknown channels {unknown}; choose from {ALL_CHANNELS}")
    X, y, subject = _load_all_channels(split, data_dir, cache)
    idx = [ALL_CHANNELS.index(c) for c in channels]
    return Split(split, np.ascontiguousarray(X[..., idx]), y, subject)


def compute_norm(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std over all windows and time steps (float64 math, float32 result)."""
    flat = np.asarray(X, dtype=np.float64).reshape(-1, X.shape[-1])
    return flat.mean(axis=0).astype(np.float32), flat.std(axis=0).astype(np.float32)


def normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """u = (raw - mean[c]) / std[c], in float32 with the float32 constants stored in norm.json.

    Using the stored float32 values (not the float64 ones) means any consumer of norm.json (Arm host,
    other scripts) reproduces exactly the same normalized inputs.
    """
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    return ((np.asarray(X, dtype=np.float32) - mean) / std).astype(np.float32)


def save_norm(mean: np.ndarray, std: np.ndarray, fit: Split, path: Path = NORM_PATH) -> None:
    doc = {
        "formula": "u = (raw - mean[c]) / std[c]",
        "channels": list(CHANNELS),
        # str(np.float32) is the shortest decimal that reads back to the same float32.
        "mean": [float(str(v)) for v in np.asarray(mean, dtype=np.float32)],
        "std": [float(str(v)) for v in np.asarray(std, dtype=np.float32)],
        "dtype": "float32",
        "computed_from": {
            "split": "fit",
            "subjects": sorted(int(s) for s in np.unique(fit.subject)),
            "n_windows": len(fit),
            "n_steps": T,
            "math": "float64, stored as float32",
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def load_norm(path: Path = NORM_PATH) -> tuple[np.ndarray, np.ndarray]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if tuple(doc["channels"]) != CHANNELS:
        raise ValueError(f"{path}: channel order {doc['channels']} differs from the spec")
    return np.array(doc["mean"], dtype=np.float32), np.array(doc["std"], dtype=np.float32)


def split_train(train: Split, val_subjects=VAL_SUBJECTS) -> tuple[Split, Split]:
    """Split the official training set into fit and validation by subject."""
    is_val = np.isin(train.subject, val_subjects)
    return train.subset(~is_val, "fit"), train.subset(is_val, "val")


def load_splits(normalize_inputs: bool = True, data_dir: Path = DATA_DIR,
                channels: tuple[str, ...] = CHANNELS) -> tuple[dict[str, Split], dict]:
    """Return ({"fit", "val", "test"} -> Split, norm) with norm = {"mean", "std"} (float32 arrays).

    Normalization statistics always come from the fit split. With normalize_inputs=False the windows
    are returned raw (the statistics are still computed and returned). `channels` other than the spec's
    CHANNELS are for ablations only.
    """
    fit, val = split_train(load_raw("train", data_dir, channels=channels))
    test = load_raw("test", data_dir, channels=channels)
    mean, std = compute_norm(fit.X)
    splits = {"fit": fit, "val": val, "test": test}
    if normalize_inputs:
        for s in splits.values():
            s.X = normalize(s.X, mean, std)
    return splits, {"mean": mean, "std": std}


def main() -> None:
    fit_raw, _ = split_train(load_raw("train"))
    splits, norm = load_splits()
    save_norm(norm["mean"], norm["std"], fit_raw)
    for name, s in splits.items():
        counts = np.bincount(s.y, minlength=N_CLASSES)
        print(f"{name:5s} {len(s):5d} windows, subjects {sorted(np.unique(s.subject).tolist())}")
        print(f"      per class {counts.tolist()}, |u| max {np.abs(s.X).max():.2f}")
    print("mean", np.array2string(norm["mean"], precision=6))
    print("std ", np.array2string(norm["std"], precision=6))
    print(f"wrote {NORM_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
