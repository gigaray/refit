"""Tests for python/data.py against spec/model_spec.md section 1."""

import numpy as np
import pytest

import data
from conftest import needs_data


def test_contract_constants():
    assert data.CHANNELS == (
        "total_acc_x", "total_acc_y", "total_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z",
    )
    assert set(data.CHANNELS) <= set(data.ALL_CHANNELS) and len(data.ALL_CHANNELS) == 9
    assert (data.N_IN, data.N_CLASSES, data.T) == (6, 6, 128)
    assert data.VAL_SUBJECTS == (3, 5, 6, 15)


def test_val_subjects_reproduce_from_seed():
    train_subjects = sorted(set(range(1, 31)) - set(data.TEST_SUBJECTS))
    chosen = sorted(int(s) for s in np.random.default_rng(295).choice(train_subjects, 4, replace=False))
    assert tuple(chosen) == data.VAL_SUBJECTS


def test_split_sizes_and_shapes(splits):
    s, _ = splits
    assert {k: len(v) for k, v in s.items()} == {"fit": 6056, "val": 1296, "test": 2947}
    for split in s.values():
        assert split.X.shape == (len(split), data.T, data.N_IN)
        assert split.X.dtype == np.float32
        assert split.y.min() == 0 and split.y.max() == data.N_CLASSES - 1


def test_subjects_disjoint(splits):
    s, _ = splits
    subj = {k: set(v.subject.tolist()) for k, v in s.items()}
    assert subj["val"] == set(data.VAL_SUBJECTS)
    assert subj["test"] == set(data.TEST_SUBJECTS)
    assert not (subj["fit"] & subj["val"] or subj["fit"] & subj["test"] or subj["val"] & subj["test"])
    assert len(subj["fit"]) == 17


def test_fit_set_is_normalized(splits):
    s, _ = splits
    flat = s["fit"].X.astype(np.float64).reshape(-1, data.N_IN)
    np.testing.assert_allclose(flat.mean(axis=0), 0.0, atol=1e-4)
    np.testing.assert_allclose(flat.std(axis=0), 1.0, atol=1e-4)


@needs_data
def test_channel_order_and_labels_match_files():
    raw = data.load_raw("test", cache=False)
    sig = data.DATA_DIR / "test" / "Inertial Signals"
    first_acc_x = np.loadtxt(sig / "total_acc_x_test.txt", max_rows=1)
    first_gyro_z = np.loadtxt(sig / "body_gyro_z_test.txt", max_rows=1)
    np.testing.assert_array_equal(raw.X[0, :, 0], first_acc_x.astype(np.float32))
    np.testing.assert_array_equal(raw.X[0, :, 5], first_gyro_z.astype(np.float32))
    body = data.load_raw("test", channels=data.BODY_ACC_CHANNELS)
    first_body_x = np.loadtxt(sig / "body_acc_x_test.txt", max_rows=1)
    np.testing.assert_array_equal(body.X[0, :, 0], first_body_x.astype(np.float32))
    np.testing.assert_array_equal(body.X[..., 3:], raw.X[..., 3:])  # gyro channels shared
    labels = np.loadtxt(data.DATA_DIR / "test" / "y_test.txt", dtype=int)
    np.testing.assert_array_equal(raw.y, labels - 1)


@needs_data
def test_cache_matches_text_files():
    a = data.load_raw("test", cache=False)
    b = data.load_raw("test", cache=True)
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.y, b.y)
    np.testing.assert_array_equal(a.subject, b.subject)


def test_norm_json_round_trip(splits, tmp_path):
    s, norm = splits
    path = tmp_path / "norm.json"
    data.save_norm(norm["mean"], norm["std"], s["fit"], path)
    mean, std = data.load_norm(path)
    np.testing.assert_array_equal(mean, norm["mean"])
    np.testing.assert_array_equal(std, norm["std"])


def test_compute_norm_uses_float64():
    # Large offset + small spread: float32 accumulation would lose the spread.
    rng = np.random.default_rng(0)
    X = (1000.0 + 1e-3 * rng.standard_normal((50, data.T, data.N_IN))).astype(np.float32)
    mean, std = data.compute_norm(X)
    ref = X.astype(np.float64).reshape(-1, data.N_IN)
    np.testing.assert_allclose(mean, ref.mean(axis=0), rtol=1e-7)
    np.testing.assert_allclose(std, ref.std(axis=0), rtol=1e-5)
    assert mean.dtype == std.dtype == np.float32


def test_load_raw_rejects_bad_split_and_channel():
    with pytest.raises(ValueError):
        data.load_raw("validation")
    with pytest.raises(ValueError):
        data.load_raw("test", channels=("gravity_x",))
