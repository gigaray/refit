"""python/esn_landing.py: step runner, Python checks on a temp export, and the g++ testbench steps."""

import json
from pathlib import Path

import numpy as np
import pytest

import data
import esn_landing as el
import export
import fixedpoint as fp
import mc_compare
from test_export import _random_arrays


def _fake_splits(*a, **k):
    r = np.random.default_rng(21)
    return {s: data.Split(s, r.standard_normal((8, data.T, data.N_IN)).astype(np.float32),
                          r.integers(0, data.N_CLASSES, 8), np.ones(8, dtype=np.int64))
            for s in ("fit", "val", "test")}, {}


@pytest.fixture
def temp_export(tmp_path, monkeypatch):
    """Export a random ESN under tmp/dry/artifacts with fake splits; heavy settings shrunk."""
    monkeypatch.setattr(data, "load_splits", _fake_splits)
    monkeypatch.setattr(fp, "candidate_configs", lambda ranges: [fp.recommended_config(ranges)])
    monkeypatch.setattr(mc_compare, "TIMING", {"warmup": 1, "repeats": 1, "blas_threads": 1})
    monkeypatch.setattr(el, "BUILD_DIR", tmp_path / "build")
    norm = tmp_path / "norm.json"
    norm.write_text("{}", encoding="utf-8")
    root = tmp_path / "dry" / "artifacts"

    def do_export(arrays):
        export.export_model("esn", arrays, _fake_splits()[0]["test"].X, out_root=root, n_golden=4, norm_path=norm)
        return root
    return do_export


def test_runner_stops_at_first_failure_unless_keep_going():
    def ok(ctx):
        return {"status": "PASS", "detail": "fine"}

    def bad(ctx):
        return {"status": "FAIL", "detail": "broken"}

    def boom(ctx):
        raise RuntimeError("kaputt")

    ctx = el.Ctx("esn", Path("."), log=lambda *a: None)
    steps = [("a", ok), ("b", bad), ("c", ok)]
    assert [r["status"] for r in el.run_steps(ctx, steps)] == ["PASS", "FAIL", "SKIP"]
    assert [r["status"] for r in el.run_steps(ctx, steps, keep_going=True)] == ["PASS", "FAIL", "PASS"]
    r = el.run_steps(ctx, [("x", boom)])[0]
    assert r["status"] == "FAIL" and "kaputt" in r["detail"]


def test_python_steps_pass_on_a_clean_export(temp_export, monkeypatch):
    root = temp_export(_random_arrays("esn", seed=4))
    monkeypatch.setattr(el, "STEPS", el.STEPS[:5])  # files .. mc; the g++ steps are tested below
    assert el.main(["--artifacts", str(root)]) == 0
    summary = json.loads((el.BUILD_DIR / "dry-esn_summary.json").read_text())
    assert [s["status"] for s in summary["steps"]] == ["PASS"] * 5
    assert (root.parent / "results" / "numerics" / "quant_esn.json").is_file()
    assert (root.parent / "results" / "mc" / "summary.json").is_file()
    # --splits val leaves the test split alone: the mc step is skipped
    assert el.main(["--artifacts", str(root), "--splits", "val"]) == 0
    steps = json.loads((el.BUILD_DIR / "dry-esn_summary.json").read_text())["steps"]
    assert steps[4]["status"] == "SKIP" and list(steps[2]["splits"]) == ["val"]


def test_clipped_weights_and_stale_golden_fail(temp_export):
    arrays = _random_arrays("esn", seed=5)
    arrays["W_out"][0, 0] = 40.0  # outside readout_weight_t = ap_fixed<20,6> (+-32)
    root = temp_export(arrays)
    ctx = el.Ctx("esn", root, log=lambda *a: None)
    r = el.step_clipping(ctx)
    assert r["status"] == "FAIL" and r["ranges"]["W_out"]["clipped"] == 1

    arrays["W_out"][0, 0] = 1.0  # weights change after the export: golden/ is stale
    np.savez(root / "esn" / "weights.npz", **arrays)
    r = el.step_files(ctx)
    assert r["status"] == "FAIL" and "older weights.npz" in r["detail"]


_HAVE_TOOLS = el.find_gxx() is not None and Path(el.VITIS_INCLUDE).is_dir()


@pytest.mark.skipif(not _HAVE_TOOLS or not (data.ARTIFACTS_DIR / "rnn" / "golden" / "fixed").is_dir(),
                    reason="needs g++, the Vitis headers and artifacts/rnn")
def test_gxx_testbench_steps_pass_on_the_rnn(tmp_path, monkeypatch):
    monkeypatch.setattr(el, "BUILD_DIR", tmp_path)
    ctx = el.Ctx("rnn", data.ARTIFACTS_DIR, log=lambda *a: None)
    for step in (el.step_readout, el.step_golden):
        r = step(ctx)
        assert r["status"] == "PASS", r["detail"]
    assert "bit-exact 6/6 stages" in r["detail"]  # 7th stage (old status register) went with PR #9's ap_ctrl_hs


def test_files_step_checks_the_leak_rate(temp_export, monkeypatch):
    arrays = _random_arrays("esn", seed=6)
    real_export = export.export_model
    monkeypatch.setattr(export, "export_model", lambda *a, **k: real_export(*a, **{**k, "leak": 1 / 8}))
    root = temp_export(arrays)
    ctx = el.Ctx("esn", root, log=lambda *a: None)
    r = el.step_files(ctx)
    assert r["status"] == "PASS" and r["leak"] == 1 / 8
    assert el.step_hw_model(ctx)["status"] in ("PASS", "FAIL")  # runs the leaky model end to end
    # weights.npz now says non-leaky, golden/ was made leaky -> stale
    np.savez(root / "esn" / "weights.npz", **arrays)
    r = el.step_files(ctx)
    assert r["status"] == "FAIL" and "leak rate" in r["detail"]
