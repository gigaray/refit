"""Smoke test for python/mc_compare.py on random exported models (no dataset needed)."""

import csv
import json

import numpy as np

import data
import export
import mc_compare
import metrics
from test_export import _random_arrays


def test_run_writes_tables_and_figures(tmp_path):
    root, out = tmp_path / "artifacts", tmp_path / "mc"
    rng = np.random.default_rng(3)
    X = rng.standard_normal((20, data.T, data.N_IN)).astype(np.float32)
    y = rng.integers(0, data.N_CLASSES, 20)
    norm = tmp_path / "norm.json"
    norm.write_text("{}", encoding="utf-8")
    for i, model in enumerate(["esn", "rnn"]):
        export.export_model(model, _random_arrays(model, seed=i), X, out_root=root, n_golden=4, norm_path=norm)
    assert mc_compare.available_models(root) == ["esn", "rnn"]

    results = mc_compare.run(["esn", "rnn"], X, y, out_dir=out, root=root,
                             timing={"warmup": 2, "repeats": 1, "blas_threads": 1})

    for r, model in zip(results, ["esn", "rnn"]):
        W = export.as_roles(model, export.load_weights(model, root=root))
        _, Z = metrics.forward_batch(*W, X)
        assert r["test"]["accuracy"] == np.mean(metrics.predict(Z) == y)
        assert r["macs"]["total_per_window"] == 573_440 + 384
    assert results[0]["params"] == {"trainable": 6 * 64 + 6, "total": 4934}  # ESN: readout only
    assert results[1]["params"] == {"trainable": 4934, "total": 4934}

    rows = list(csv.DictReader(open(out / "summary.csv", encoding="utf-8")))
    assert [r["model"] for r in rows] == ["esn", "rnn"]
    assert json.loads((out / "summary.json").read_text())["models"][1]["model"] == "rnn"
    for f in ["per_class_f1.csv", "confusion_esn.csv", "confusion_rnn.csv", "figures/summary.png",
              "figures/confusion_esn.png", "figures/confusion_rnn.png"]:
        assert (out / f).stat().st_size > 0


def test_variants_are_found_named_and_colored(tmp_path):
    """artifacts/esn/<v>/ exports are models "esn/<v>": found, written as esn_<v> files, ESN-blue."""
    root, out = tmp_path / "artifacts", tmp_path / "mc"
    rng = np.random.default_rng(4)
    X = rng.standard_normal((8, data.T, data.N_IN)).astype(np.float32)
    y = rng.integers(0, data.N_CLASSES, 8)
    norm = tmp_path / "norm.json"
    norm.write_text("{}", encoding="utf-8")
    for i, model in enumerate(["esn/a1-64", "esn/a1-32", "rnn"]):
        export.export_model(model, _random_arrays(export.model_kind(model), seed=i), X, out_root=root,
                            n_golden=2, norm_path=norm, leak={"esn/a1-32": 2.0 ** -5, "esn/a1-64": 2.0 ** -6}.get(model, 1.0))
    (root / "esn" / "notes").mkdir()  # a dir without weights.npz is not a model
    assert mc_compare.available_models(root) == ["esn/a1-32", "esn/a1-64", "rnn"]
    assert [mc_compare.model_label(m) for m in ["esn/a1-32", "rnn"]] == ["ESN a1-32", "RNN"]
    assert mc_compare.model_color("esn/a1-32") != mc_compare.model_color("esn/a1-64")
    assert mc_compare.model_color("esn/other") == mc_compare.MODEL_COLORS["esn"]

    results = mc_compare.run(mc_compare.available_models(root), X, y, out_dir=out, root=root,
                             timing={"warmup": 1, "repeats": 1, "blas_threads": 1})
    assert [r["leak"] for r in results] == [2.0 ** -5, 2.0 ** -6, 1.0]
    assert results[0]["params"]["trainable"] == 6 * 64 + 6  # trainable set from the kind
    rows = list(csv.DictReader(open(out / "summary.csv", encoding="utf-8")))
    assert [r["model"] for r in rows] == ["esn/a1-32", "esn/a1-64", "rnn"]
    for f in ["confusion_esn_a1-32.csv", "confusion_esn_a1-64.csv", "figures/confusion_esn_a1-32.png"]:
        assert (out / f).stat().st_size > 0


def _fake_splits(n=12, T=data.T, seed=5):
    rng = np.random.default_rng(seed)
    out = {}
    for name in ("fit", "val", "test"):
        X = rng.standard_normal((n, T, data.N_IN)).astype(np.float32)
        out[name] = data.Split(name, X, rng.integers(0, data.N_CLASSES, n), np.ones(n, dtype=np.int64))
    return out, {}


def test_cli_artifacts_option_reads_and_writes_next_to_that_dir(tmp_path, monkeypatch):
    # A dry-run export under build/<x>/artifacts must land in build/<x>/results/mc, never in results/mc.
    root = tmp_path / "dryrun" / "artifacts"
    norm = tmp_path / "norm.json"
    norm.write_text("{}", encoding="utf-8")
    splits, _ = _fake_splits()
    export.export_model("esn", _random_arrays("esn", seed=7), splits["test"].X, out_root=root, n_golden=2,
                        norm_path=norm)
    monkeypatch.setattr(data, "load_splits", lambda *a, **k: _fake_splits())
    monkeypatch.setattr(mc_compare, "TIMING", {"warmup": 1, "repeats": 1, "blas_threads": 1})

    mc_compare.main(["--artifacts", str(root), "--repeats", "1"])

    out = tmp_path / "dryrun" / "results" / "mc"
    summary = json.loads((out / "summary.json").read_text())
    assert [m["model"] for m in summary["models"]] == ["esn"]  # found via available_models(root)
    assert summary["artifacts"] == root.resolve().as_posix()
    assert (out / "figures" / "confusion_esn.png").stat().st_size > 0
    assert mc_compare.out_dir_for(data.ARTIFACTS_DIR) == mc_compare.OUT_DIR  # default unchanged
