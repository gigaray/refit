"""Whole-test-set vectors for the hardware runs, and scoring of what the hardware predicted (task 4.7).

`write` puts, for each model, every test window (2,947) into build/testset/<id>/ in the same formats as
artifacts/<id>/ (spec section 4), so the existing tools read it unchanged:

    build/testset/<id>/weights.bin            copy of artifacts/<id>/weights.bin (arm/ loader)
    build/testset/<id>/golden/                float64 reference: inputs, states, logits, classes (+ manifest)
    build/testset/<id>/golden/labels.bin      int32 true classes (class = y - 1), test split in file order
    build/testset/<id>/golden/fixed/          bit-accurate hardware model (fixedpoint.run_fixed, HW_CONFIG)

    arm:  test_esn_arm golden build/testset/<id> <classes_out.bin>
    FPGA: sudo python3 board_golden.py <copy of golden/fixed> 2947 --save <dir>   (writes <dir>/classes.bin)

`score` reads the classes a platform predicted (int32 little-endian, one per test window) and writes
accuracy, macro-F1, the confusion matrix and the agreement with the float reference and with the emulation
to results/reports/board/testset/<platform>_<name>.json. build/ is gitignored (about 18 MB per model);
only the scores are committed.

    python python/export_testset.py write [rnn esn/a1-32 esn/a1-64]
    python python/export_testset.py score esn/a1-64 fpga <classes.bin> --label "KR260 FPGA, ..."
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import date
from pathlib import Path

import numpy as np

import data
import export
import metrics

MODELS = ["rnn", "esn/a1-32", "esn/a1-64"]
TESTSET_ROOT = data.REPO_ROOT / "build" / "testset"
SCORE_DIR = data.REPO_ROOT / "results" / "reports" / "board" / "testset"
LABELS = "labels.bin"


def write_testset(model: str, U: np.ndarray, y: np.ndarray, out_root: Path = TESTSET_ROOT,
                  artifacts: Path = data.ARTIFACTS_DIR, norm_path: Path = data.NORM_PATH) -> Path:
    """build/testset/<id>/ for all windows in U (normalized, spec section 1) with true classes y."""
    if len(U) != len(y):
        raise ValueError(f"{len(U)} windows but {len(y)} labels")
    src = export.model_dir(model, artifacts)
    arrays = export.load_weights(model, artifacts)
    leak = export.load_leak(model, artifacts)
    d = export.model_dir(model, out_root)
    d.mkdir(parents=True, exist_ok=True)
    for name in ("weights.bin", "weights_fixed.h"):  # write_golden records their hashes
        shutil.copy2(src / name, d / name)
    g = d / "golden"
    export.write_golden(model, arrays, U, g, n=len(U), norm_path=norm_path, leak=leak)
    export.write_golden_fixed(model, arrays, U, g / "fixed", n=len(U), leak=leak)
    np.ascontiguousarray(y, dtype="<i4").tofile(g / LABELS)
    m = json.loads((g / "manifest.json").read_text(encoding="utf-8"))
    m["windows"] = f"whole test split, {len(U)} windows in file order (task 4.7)"
    m["labels"] = {"file": LABELS, "dtype": "int32", "shape": [len(y)], "layout": "[N]",
                   "meaning": "true class = y - 1 (spec section 1)", "sha256": export._sha256(g / LABELS)}
    (g / "manifest.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    return d


def _read_i32(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<i4").astype(np.int64)


def score(model: str, platform: str, classes_path: Path, label: str = "", testset_root: Path = TESTSET_ROOT,
          out_dir: Path = SCORE_DIR) -> dict:
    """Score a platform's predicted classes against the labels, the float reference and the emulation."""
    g = export.model_dir(model, testset_root) / "golden"
    y = _read_i32(g / LABELS)
    pred = _read_i32(Path(classes_path))
    ref_float = _read_i32(g / "classes.bin")
    ref_fixed = _read_i32(g / "fixed" / "classes_q.bin")
    if not (len(pred) == len(y) == len(ref_float) == len(ref_fixed)):
        raise ValueError(f"{classes_path}: {len(pred)} classes, test set has {len(y)}")
    if pred.min() < 0 or pred.max() >= data.N_CLASSES:
        raise ValueError(f"{classes_path}: class out of range 0..{data.N_CLASSES - 1}")

    def agree(ref):
        diff = np.flatnonzero(pred != ref)
        return {"agree": int(len(pred) - len(diff)), "n": int(len(pred)),
                "fraction": float(1 - len(diff) / len(pred)), "differing_windows": diff.tolist()}

    m = metrics.classification_metrics(y, pred, n_classes=data.N_CLASSES)
    res = {
        "model": model,
        "platform": platform,
        "label": label,
        "date": date.today().isoformat(),
        "split": "test",
        "n_windows": int(len(y)),
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "per_class_f1": m["per_class_f1"],
        "confusion": m["confusion"],
        "vs_float_reference": agree(ref_float),
        "vs_fixedpoint_emulation": agree(ref_fixed),
        "reference_accuracy": {
            "float": float(np.mean(ref_float == y)),
            "fixedpoint_emulation": float(np.mean(ref_fixed == y)),
        },
        "sources": {"classes": Path(classes_path).name, "testset": "build/testset/<id> (python/export_testset.py write)",
                    "testset_source_commit": json.loads((g / "manifest.json").read_text(encoding="utf-8"))
                    .get("source_commit")},
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{platform}_{export.model_name(model)}.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    res["path"] = out
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="write build/testset/<id>/ for each model")
    w.add_argument("models", nargs="*", default=MODELS)
    s = sub.add_parser("score", help="score a platform's predicted classes")
    s.add_argument("model")
    s.add_argument("platform", help="short name used in the output file, e.g. fpga or arm")
    s.add_argument("classes", type=Path, help="int32 little-endian predicted classes, one per test window")
    s.add_argument("--label", default="", help="what ran where (board, bitstream, compiler, date ...)")
    args = ap.parse_args(argv)

    if args.cmd == "write":
        splits, _ = data.load_splits()
        test = splits["test"]
        for model in args.models:
            d = write_testset(model, test.X, test.y)
            g = export.model_dir(model, TESTSET_ROOT) / "golden"
            y = _read_i32(g / LABELS)
            acc_f = np.mean(_read_i32(g / "classes.bin") == y)
            acc_q = np.mean(_read_i32(g / "fixed" / "classes_q.bin") == y)
            print(f"{model}: wrote {d.relative_to(data.REPO_ROOT)} ({len(y)} windows; "
                  f"float acc {acc_f:.4f}, fixed-point emulation acc {acc_q:.4f})")
    else:
        r = score(args.model, args.platform, args.classes, label=args.label)
        vf, vq = r["vs_float_reference"], r["vs_fixedpoint_emulation"]
        print(f"{args.model} on {args.platform}: acc {r['accuracy']:.4f}, macro-F1 {r['macro_f1']:.4f}; "
              f"same class as float {vf['agree']}/{vf['n']}, as emulation {vq['agree']}/{vq['n']} "
              f"-> {r['path'].relative_to(data.REPO_ROOT)}")


if __name__ == "__main__":
    main()
