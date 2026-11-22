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
