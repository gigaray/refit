"""Tests for python/metrics.py."""

import numpy as np
import pytest

import metrics


def test_mac_counts_match_spec_table():
    m = metrics.mac_counts(n_in=6, n_h=64, n_out=6, T=128)
    assert m["recurrent_per_step"] == 4096
    assert m["input_per_step"] == 384
    assert m["recurrent_path_per_step"] == 4480
    assert m["recurrent_path_per_window"] == 573_440
    assert m["readout_per_window"] == 384
    assert m["tanh_per_step"] == 64
    assert m["tanh_per_window"] == 8192


def _random_model(rng, n_in=6, n_h=64, n_out=6, dtype=np.float32):
    return {
        "W_in": (0.3 * rng.standard_normal((n_h, n_in))).astype(dtype),
        "W_rec": (rng.standard_normal((n_h, n_h)) / np.sqrt(n_h)).astype(dtype),
        "b": (0.1 * rng.standard_normal(n_h)).astype(dtype),
        "W_out": rng.standard_normal((n_out, n_h)).astype(dtype),
        "b_out": rng.standard_normal(n_out).astype(dtype),
    }


def test_param_counts_match_spec_table():
    arrays = _random_model(np.random.default_rng(0))
    esn = metrics.param_counts(arrays, trainable=["W_out", "b_out"])
    rnn = metrics.param_counts(arrays, trainable=arrays.keys())
    assert esn == {"trainable": 390, "total": 4934}
    assert rnn == {"trainable": 4934, "total": 4934}
    with pytest.raises(KeyError):
        metrics.param_counts(arrays, trainable=["nope"])


def test_predict_tie_breaks_to_lower_index():
    logits = np.array([[1.0, 3.0, 3.0, 0.0], [2.0, 2.0, 2.0, 2.0]])
    np.testing.assert_array_equal(metrics.predict(logits), [1, 0])


def test_classification_metrics():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    m = metrics.classification_metrics(y_true, y_pred, n_classes=3)
    assert m["n"] == 6
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["confusion"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    # per-class F1: c0 p=1/2 r=1/2 -> .5; c1 p=2/3 r=1 -> .8; c2 p=1 r=1/2 -> 2/3
    assert m["per_class_f1"] == pytest.approx([0.5, 0.8, 2 / 3])
    assert m["macro_f1"] == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)


def test_forward_window_matches_explicit_loop_and_batch():
    rng = np.random.default_rng(1)
    p = _random_model(rng, dtype=np.float64)
    U = rng.standard_normal((5, 128, 6))
    X_b, Z_b = metrics.forward_batch(p["W_in"], p["W_rec"], p["b"], p["W_out"], p["b_out"], U)
    for i in range(len(U)):
        x = np.zeros(64)
        for t in range(128):
            x = np.tanh(p["W_rec"] @ x + p["W_in"] @ U[i, t] + p["b"])
            if t == 0:
                x1_ref = x.copy()
        xT, z, x1 = metrics.forward_window(
            p["W_in"], p["W_rec"], p["b"], p["W_out"], p["b_out"], U[i], return_step1=True
        )
        np.testing.assert_allclose(xT, x, rtol=0, atol=1e-12)
        np.testing.assert_allclose(x1, x1_ref, rtol=0, atol=1e-12)
        np.testing.assert_allclose(z, p["W_out"] @ x + p["b_out"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(X_b[i], xT, rtol=0, atol=1e-12)
        np.testing.assert_allclose(Z_b[i], z, rtol=0, atol=1e-12)


def test_leaky_forward_matches_explicit_loop_and_batch():
    rng = np.random.default_rng(3)
    p = _random_model(rng, dtype=np.float64)
    U = rng.standard_normal((4, 128, 6))
    W = (p["W_in"], p["W_rec"], p["b"], p["W_out"], p["b_out"])
    a = 1 / 16
    X_b, Z_b = metrics.forward_batch(*W, U, leak=a)
    for i in range(len(U)):
        x = np.zeros(64)
        for t in range(128):
            x = (1 - a) * x + a * np.tanh(p["W_rec"] @ x + p["W_in"] @ U[i, t] + p["b"])
            if t == 0:
                x1_ref = x.copy()
        xT, z, x1 = metrics.forward_window(*W, U[i], return_step1=True, leak=a)
        np.testing.assert_allclose(xT, x, rtol=0, atol=1e-12)
        np.testing.assert_allclose(x1, x1_ref, rtol=0, atol=1e-12)
        np.testing.assert_allclose(X_b[i], xT, rtol=0, atol=1e-12)
        np.testing.assert_allclose(Z_b[i], z, rtol=0, atol=1e-12)
    # leak 1 is exactly the plain update
    np.testing.assert_array_equal(metrics.forward_batch(*W, U, leak=1.0)[0], metrics.forward_batch(*W, U)[0])
    assert metrics.forward_window(*[w.astype(np.float32) for w in W], U[0].astype(np.float32),
                                  leak=a)[0].dtype == np.float32


def test_forward_window_keeps_float32():
    p = _random_model(np.random.default_rng(2))
    u = np.zeros((128, 6), dtype=np.float32)
    x, z = metrics.forward_window(p["W_in"], p["W_rec"], p["b"], p["W_out"], p["b_out"], u)
    assert x.dtype == np.float32 and z.dtype == np.float32


def test_time_per_window_reports_stats():
    p = _random_model(np.random.default_rng(3))
    U = np.random.default_rng(4).standard_normal((4, 128, 6)).astype(np.float32)
    fwd = lambda u: metrics.forward_window(p["W_in"], p["W_rec"], p["b"], p["W_out"], p["b_out"], u)
    r = metrics.time_per_window(fwd, U, warmup=2, repeats=3)
    assert r["n_windows"] == 4 and r["repeats"] == 3 and len(r["samples_us"]) == 12
    assert 0 < r["min"] <= r["median"] <= r["p95"]
    assert r["machine"]["numpy"] == np.__version__
    assert r["machine"]["blas_threads_limit"] == 1
