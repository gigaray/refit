"""Input-channel ablation behind the spec section 1 channel choice (fit / validation only).

A deliberately simple, model-independent check: per-window mean and std of each channel, a
standardized logistic regression trained on the fit split, scored on the validation split. The test
split is never loaded.

Usage (from the repo root):
    python python/channel_check.py      # writes results/ablations/channel_check.csv
"""

from __future__ import annotations

import csv

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import data

OUT = data.REPO_ROOT / "results" / "ablations" / "channel_check.csv"
STATIC = (3, 4, 5)  # SITTING, STANDING, LAYING

CHANNEL_SETS = {
    "body_acc+body_gyro (proposal)": data.BODY_ACC_CHANNELS,
    "total_acc+body_gyro (spec)": data.CHANNELS,
    "total_acc only": data.CHANNELS[:3],
    "all 9 channels": data.ALL_CHANNELS,
}


def window_features(X: np.ndarray) -> np.ndarray:
    return np.concatenate([X.mean(axis=1), X.std(axis=1)], axis=1)


def main() -> None:
    train = data.load_raw("train", channels=data.ALL_CHANNELS)
    fit, val = data.split_train(train)
    rows = []
    for name, channels in CHANNEL_SETS.items():
        idx = [data.ALL_CHANNELS.index(c) for c in channels]
        F_fit, F_val = window_features(fit.X[..., idx]), window_features(val.X[..., idx])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        clf.fit(F_fit, fit.y)
        pred = clf.predict(F_val)
        per_class_f1 = f1_score(val.y, pred, labels=list(range(data.N_CLASSES)), average=None)
        m = {"accuracy": float(np.mean(pred == val.y)), "macro_f1": float(per_class_f1.mean()),
             "per_class_f1": per_class_f1.tolist()}
        static = np.isin(val.y, STATIC)
        rows.append({
            "channels": name,
            "n_in": len(channels),
            "val_accuracy": round(m["accuracy"], 4),
            "val_macro_f1": round(m["macro_f1"], 4),
            "val_static_accuracy": round(float(np.mean(pred[static] == val.y[static])), 4),
            "val_dynamic_accuracy": round(float(np.mean(pred[~static] == val.y[~static])), 4),
            **{f"f1_{c}": round(f, 4) for c, f in zip(data.CLASS_NAMES, m["per_class_f1"])},
        })
        print(f"{name:32s} acc {m['accuracy']:.3f}  static {rows[-1]['val_static_accuracy']:.3f}  "
              f"dynamic {rows[-1]['val_dynamic_accuracy']:.3f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.relative_to(data.REPO_ROOT)} (features: per-window mean+std; logistic regression; "
          f"fit -> validation)")


if __name__ == "__main__":
    main()
