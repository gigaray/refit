"""Tests for python/export_testset.py (task 4.7): test-set vectors and scoring of hardware predictions."""

import json
import shutil
import subprocess

import numpy as np
import pytest

import data
import export
import export_testset


def _testset(tmp_path, model="rnn", n=5):
    if not (export.model_dir(model) / "weights.npz").is_file():
        pytest.skip(f"artifacts/{model} not exported")
    rng = np.random.default_rng(3)
    U = rng.standard_normal((n, data.T, data.N_IN)).astype(np.float32)
    y = rng.integers(0, data.N_CLASSES, n)
    norm = tmp_path / "norm.json"
    norm.write_text("{}", encoding="utf-8")
    d = export_testset.write_testset(model, U, y, out_root=tmp_path / "testset", norm_path=norm)
    return d, U, y


@pytest.mark.parametrize("model", ["rnn", "esn/a1-32"])
def test_write_testset_matches_export_formats(tmp_path, model):
    d, U, y = _testset(tmp_path, model)
    arrays, leak = export.load_weights(model), export.load_leak(model)
    g = export.load_golden(d / "golden")
    ref = export.compute_golden(model, arrays, U, leak=leak)
    for k in export.GOLDEN_FILES:
        np.testing.assert_array_equal(g[k], ref[k])
    q = export.load_golden(d / "golden" / "fixed")
    assert len(q["classes_q"]) == len(U)
    np.testing.assert_array_equal(np.fromfile(d / "golden" / "labels.bin", dtype="<i4"), y)
    m = json.loads((d / "golden" / "manifest.json").read_text())
    assert m["n_windows"] == len(U) and m["leak"] == leak and m["labels"]["shape"] == [len(U)]
    assert (d / "weights.bin").read_bytes() == (export.model_dir(model) / "weights.bin").read_bytes()


def test_score_counts_agreement_and_accuracy(tmp_path):
    d, U, y = _testset(tmp_path)
    ref = np.fromfile(d / "golden" / "classes.bin", dtype="<i4")
    pred = ref.copy()
    pred[1] = (pred[1] + 1) % data.N_CLASSES  # one window differs from the reference
    pred.astype("<i4").tofile(tmp_path / "pred.bin")
    r = export_testset.score("rnn", "fpga", tmp_path / "pred.bin", label="unit test",
                             testset_root=tmp_path / "testset", out_dir=tmp_path / "scores")
    assert r["vs_float_reference"]["agree"] == len(U) - 1
    assert r["vs_float_reference"]["differing_windows"] == [1]
    assert r["accuracy"] == pytest.approx(np.mean(pred == y))
    saved = json.loads((tmp_path / "scores" / "fpga_rnn.json").read_text())
    assert saved["n_windows"] == len(U) and saved["label"] == "unit test"


def test_score_refuses_wrong_length(tmp_path):
    _testset(tmp_path)
    np.zeros(3, dtype="<i4").tofile(tmp_path / "short.bin")
    with pytest.raises(ValueError):
        export_testset.score("rnn", "fpga", tmp_path / "short.bin", testset_root=tmp_path / "testset",
                             out_dir=tmp_path / "scores")


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not on PATH")
def test_arm_golden_writes_classes_and_accuracy(tmp_path):
    """arm/test_esn_arm golden <testset dir> <out>: classes file = float reference, accuracy from labels.bin."""
    d, U, y = _testset(tmp_path, n=70)  # > 64: the 1e-4 limit is checked on the first 64 only
    arm = data.REPO_ROOT / "arm"
    exe = tmp_path / "test_esn_arm_x86.exe"
    subprocess.run(["g++", "-std=c++11", "-O2", "-I", str(arm), str(arm / "esn_arm.cpp"),
                    str(arm / "test_esn_arm.cpp"), "-o", str(exe), "-lm"], check=True, capture_output=True)
    out = tmp_path / "arm_classes.bin"
    r = subprocess.run([str(exe), "golden", str(d), str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    pred = np.fromfile(out, dtype="<i4")
    np.testing.assert_array_equal(pred, np.fromfile(d / "golden" / "classes.bin", dtype="<i4"))
    assert f"Accuracy vs labels.bin: {int(np.sum(pred == y))} / 70" in r.stdout
    assert "first 64 windows" in r.stdout and "PASS" in r.stdout
