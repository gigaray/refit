"""Tests for python/rnn.py: export mapping and NumPy/PyTorch parity."""

import numpy as np
import pytest
import torch

import data
import export
import metrics
import rnn


def _model(seed=0):
    torch.manual_seed(seed)
    m = rnn.RNNClassifier()
    with torch.no_grad():  # make both biases non-trivial so the b_ih + b_hh sum is exercised
        m.rnn.bias_ih_l0.uniform_(-0.5, 0.5)
        m.rnn.bias_hh_l0.uniform_(-0.5, 0.5)
    return m


def test_spec_arrays_names_shapes_and_bias_sum():
    m = _model()
    a = rnn.to_spec_arrays(m)
    export.check_arrays("rnn", a)  # names and shapes per spec section 4
    b_ref = (m.rnn.bias_ih_l0 + m.rnn.bias_hh_l0).detach().numpy()
    np.testing.assert_allclose(a["b"], b_ref, atol=1e-7)
    assert metrics.param_counts(a, a.keys()) == {"trainable": 4934, "total": 4934}
    assert sum(p.numel() for p in m.parameters()) == 4934 + 64  # PyTorch keeps two biases


def test_numpy_forward_matches_pytorch():
    m = _model(1)
    a = rnn.to_spec_arrays(m)
    X = np.random.default_rng(0).standard_normal((32, data.T, data.N_IN)).astype(np.float32)
    z_torch = rnn.torch_logits(m, X)
    z_batch = rnn.numpy_logits(a, X)
    np.testing.assert_allclose(z_batch, z_torch, atol=1e-5)
    for i in range(4):  # the per-window timing loop too
        _, z = metrics.forward_window(*export.as_roles("rnn", a), X[i])
        np.testing.assert_allclose(z, z_torch[i], atol=1e-5)


def test_training_smoke():
    rng = np.random.default_rng(0)
    def split(n, name):
        return data.Split(name, rng.standard_normal((n, data.T, data.N_IN)).astype(np.float32),
                          rng.integers(0, data.N_CLASSES, n), np.zeros(n, dtype=np.int64))
    cfg = rnn.Config(lr=1e-3, weight_decay=0.0, grad_clip=1.0, max_epochs=2, patience=5)
    r = rnn.train_one(cfg, split(64, "fit"), split(32, "val"), log=lambda *_: None)
    assert r["epochs_run"] == 2 and 1 <= r["best_epoch"] <= 2
    assert np.isfinite(r["history"][-1]["train_loss"])


def test_grid_has_eight_configs():
    cfgs = rnn.grid_configs(max_epochs=10, patience=3, seed=0)
    assert len(cfgs) == 8 and len({c.name for c in cfgs}) == 8


def _logits(n=200, seed=0):
    z = np.random.default_rng(seed).standard_normal((n, data.N_CLASSES)).astype(np.float32)
    z[np.arange(n), np.argmax(z, axis=1)] += 1.0  # clear winner: small noise cannot flip a class
    return z


def test_parity_roundoff_outside_golden_is_reported_not_fatal():
    z = _logits()
    z_np = z + 1e-6
    z_np[95, 0] += 2e-3  # one sensitive window after the golden set, like test window 95
    r = rnn.parity_check(z, z_np, n_golden=64)
    assert r["class_changes"] == [] and r["windows_over_limit"] == [95]
    assert r["max_abs_logit_diff"] > 1e-3 and r["golden_max_abs_logit_diff"] < 1e-5


def test_parity_fails_on_golden_mismatch_or_class_change():
    z = _logits()
    bad = z.copy()
    bad[10, 0] += 2e-3  # inside the golden windows
    with pytest.raises(RuntimeError, match="golden"):
        rnn.parity_check(z, bad, n_golden=64)
    flip = z.copy()
    c = int(np.argmax(z[150]))
    flip[150, (c + 1) % data.N_CLASSES] = z[150, c] + 1.0  # outside golden, but the class changes
    with pytest.raises(RuntimeError, match=r"class differs on test windows \[150\]"):
        rnn.parity_check(z, flip, n_golden=64)


def test_environment_records_cpu_and_threads():
    env = rnn._environment()
    assert env["cpu_model"] and env["logical_cpus"] >= 1 and env["torch_threads"] >= 1
    assert {"torch_interop_threads", "blas", "processor", "python", "numpy", "torch"} <= set(env)
