"""Tests for python/fixedpoint.py (ap_fixed emulation, tanh models, window model)."""

import json
import re
from dataclasses import replace

import numpy as np
import pytest

import data
import fixedpoint as fp

# ---------------------------------------------------------------- ap_fixed emulation

# v / 2 for v = 3, -3, 5, -5, 7 (ties at 1.5, -1.5, 2.5, -2.5, 3.5) under each mode
TIES = np.array([3, -3, 5, -5, 7])
EXPECTED = {
    "TRN": [1, -2, 2, -3, 3],
    "TRN_ZERO": [1, -1, 2, -2, 3],
    "RND": [2, -1, 3, -2, 4],
    "RND_ZERO": [1, -1, 2, -2, 3],
    "RND_INF": [2, -2, 3, -3, 4],
    "RND_MIN_INF": [1, -2, 2, -3, 3],
    "RND_CONV": [2, -2, 2, -2, 4],
}


@pytest.mark.parametrize("q", fp.QUANT_MODES)
def test_round_shift_ties(q):
    assert fp.round_shift(TIES, 1, q).tolist() == EXPECTED[q]


@pytest.mark.parametrize("q", fp.QUANT_MODES)
def test_from_float_matches_round_shift(q):
    rng = np.random.default_rng(0)
    v = rng.integers(-2 ** 20, 2 ** 20, size=5000)
    x = np.ldexp(v.astype(np.float64), -10)  # exact binary values with 10 fraction bits
    fmt = fp.Fmt(24, 18, q, "SAT")  # 6 fraction bits: drop 4
    assert np.array_equal(fp.from_float(x, fmt), fp.round_shift(v, 4, q))


def test_overflow_wrap_and_sat():
    w, s = fp.Fmt(8, 3), fp.Fmt(8, 3, "TRN", "SAT")
    v = np.array([130, -130, 127, -128, 256])
    assert fp.overflow(v, w).tolist() == [-126, 126, 127, -128, 0]
    assert fp.overflow(v, s).tolist() == [127, -128, 127, -128, 127]
    assert str(w) == "ap_fixed<8,3>" and str(s) == "ap_fixed<8,3,AP_TRN,AP_SAT>"
    assert str(fp.Fmt(16, 2, "RND")) == "ap_fixed<16,2,AP_RND>"


def _mac_reference(groups, b, bF, acc):
    """Plain-Python ints, one += at a time (the C semantics)."""
    N, M = groups[0][2].shape[0], groups[0][0].shape[0]
    out = np.zeros((N, M), dtype=np.int64)
    for n in range(N):
        for m in range(M):
            a = int(fp.requant(np.array([b[m]]), bF, acc)[0])
            for W, wF, X, xF in groups:
                pF = wF + xF
                for j in range(W.shape[1]):
                    p = int(W[m, j]) * int(X[n, j])
                    if pF >= acc.F:
                        v = (a << (pF - acc.F)) + p
                        a = int(fp.requant(np.array([v]), pF, acc)[0])
                    else:
                        a = int(fp.overflow(np.array([a + (p << (acc.F - pF))]), acc)[0])
            out[n, m] = a
    return out


@pytest.mark.parametrize("acc", [
    fp.Fmt(32, 10), fp.Fmt(32, 10, "RND"), fp.Fmt(32, 10, "RND_CONV"), fp.Fmt(32, 10, "TRN_ZERO", "SAT"),
    fp.Fmt(40, 12),                                   # exact accumulation
    fp.Fmt(14, 3), fp.Fmt(14, 3, "TRN", "SAT"),       # narrow: overflows happen
    fp.Fmt(14, 3, "RND_CONV", "SAT"),
])
def test_mac_fast_paths_match_sequential(acc):
    rng = np.random.default_rng(1)
    W1 = rng.integers(-2 ** 15, 2 ** 15, size=(5, 12))
    X1 = rng.integers(-2 ** 15, 2 ** 15, size=(4, 12))
    W2 = rng.integers(-2 ** 15, 2 ** 15, size=(5, 3))
    X2 = rng.integers(-2 ** 15, 2 ** 15, size=(4, 3))
    b = rng.integers(-2 ** 15, 2 ** 15, size=5)
    groups = [(W1, 14, X1, 14), (W2, 14, X2, 11)]
    got, _ = fp._mac(groups, b, 14, acc)
    assert np.array_equal(got, _mac_reference(groups, b, 14, acc))


# ---------------------------------------------------------------- tanh

STATE = fp.Fmt(16, 2)


def test_tanh_lut_properties():
    lut = fp.TANH_RECOMMENDED
    x = np.arange(-12 * 2 ** 12, 12 * 2 ** 12 + 1, dtype=np.int64) << 10  # accum_t raw, 2^-22
    y = lut.eval_int(x, 22, STATE)
    assert np.array_equal(lut.eval_int(-x, 22, STATE), -y)               # exactly odd
    assert np.all(np.diff(y) >= 0)                                      # monotonic
    big = np.abs(x) >= (8 << 22)
    assert np.all(y[big] == np.sign(x[big]) * (1 << 14))                # saturates to +-1
    err = np.abs(fp.to_float(y, 14) - np.tanh(fp.to_float(x, 22)))
    assert err.max() <= STATE.lsb                                       # <= 1 LSB


def test_tanh_exact_and_plan_bounds():
    x = np.arange(-8 * 2 ** 12, 8 * 2 ** 12, dtype=np.int64) << 10
    ref = np.tanh(fp.to_float(x, 22))
    exact = fp.to_float(fp.TanhExact("RND").eval_int(x, 22, STATE), 14)
    assert np.abs(exact - ref).max() <= STATE.lsb / 2 + 1e-12
    plan = fp.to_float(fp.TanhPLAN().eval_int(x, 22, STATE), 14)
    assert 0.03 < np.abs(plan - ref).max() < 0.04


@pytest.mark.skipif(not (data.REPO_ROOT / "hls" / "common" / "tanh_table.h").is_file(),
                    reason="hls/common/tanh_table.h not generated yet (task 3.1)")
def test_generated_c_headers_match_python_model():
    common = data.REPO_ROOT / "hls" / "common"
    text = (common / "tanh_table.h").read_text()
    lut = fp.TANH_RECOMMENDED
    for name, val in (("STEP_LOG2", lut.step_log2), ("SEGMENTS", lut.segments), ("ENTRY_F", lut.entry_F),
                      ("X_F", lut.x_F), ("ENTRY_BITS", lut.entry_bits)):
        assert re.search(rf"#define TANH_LUT_{name} {val}\b", text), name
    body = text[text.index("tanh_lut_rom[") :]
    body = body[body.index("{") + 1 : body.index("}")]
    assert [int(v) for v in body.replace("\n", " ").split(",")] == lut.table().tolist()

    vec = (common / "test" / "tanh_vectors.h").read_text()
    pairs = np.array([[int(a), int(b)] for a, b in re.findall(r"\{(-?\d+), (-?\d+)\}", vec)])
    assert len(pairs) > 200
    assert np.array_equal(lut.eval_int(pairs[:, 0], 22, STATE), pairs[:, 1])


# ---------------------------------------------------------------- window model


def _random_roles(rng, n_in=6, n_h=64, n_out=6):
    return (0.3 * rng.standard_normal((n_h, n_in)), rng.standard_normal((n_h, n_h)) / np.sqrt(n_h),
            0.1 * rng.standard_normal(n_h), rng.standard_normal((n_out, n_h)), rng.standard_normal(n_out))


def test_wide_formats_match_float():
    rng = np.random.default_rng(2)
    roles = _random_roles(rng)
    U = rng.standard_normal((20, 128, 6)).astype(np.float32)
    wide = fp.Config("wide", input=fp.Fmt(28, 8, "RND"), weight=fp.Fmt(28, 4, "RND"), bias=fp.Fmt(28, 4, "RND"),
                     w_out=fp.Fmt(28, 4, "RND"), b_out=fp.Fmt(28, 4, "RND"), accum=fp.Fmt(56, 12),
                     state=fp.Fmt(28, 2), logit=fp.Fmt(56, 12), tanh=fp.TanhExact("RND"))
    fx, ref = fp.run_fixed(roles, U, wide), fp.run_float(roles, U)
    assert np.abs(fx["x_T"] - ref["x_T"]).max() < 1e-5
    assert np.abs(fx["z"] - ref["z"]).max() < 1e-4
    assert np.array_equal(fx["pred"], ref["pred"])
    with pytest.raises(ValueError):
        fp.run_fixed(roles, U[:1], replace(wide, weight=fp.Fmt(40, 4), state=fp.Fmt(40, 2)))


def test_chunking_does_not_change_results():
    rng = np.random.default_rng(3)
    roles = _random_roles(rng)
    U = rng.standard_normal((10, 16, 6)).astype(np.float32)
    cfg = fp.Config("pr5", tanh=fp.PR5_LUT)
    a, b = fp.run_fixed(roles, U, cfg, chunk=3), fp.run_fixed(roles, U, cfg, chunk=256)
    assert np.array_equal(a["z"], b["z"]) and np.array_equal(a["x_T"], b["x_T"])


def test_recommended_config_sizes_integer_bits_from_ranges():
    small = {"W_in": 0.9, "W_rec": 0.6, "b": 0.6, "W_out": 1.05, "b_out": 0.8, "u": 15.2,
             "preact": 9.6, "partial_sum_bound": 13.6, "logit": 14.5}
    rec = fp.recommended_config(small)
    assert (rec.weight.I, rec.w_out.I, rec.input.I, rec.accum.I) == (2, 2, 5, 10)
    big = dict(small, W_out=20.0, logit=300.0, u=40.0)
    rec = fp.recommended_config(big)
    assert (rec.w_out.I, rec.input.I, rec.accum.I) == (6, 7, 12)


@pytest.mark.skipif(not (data.ARTIFACTS_DIR / "rnn" / "golden" / "inputs.bin").is_file(), reason="no RNN golden")
def test_float_reference_reproduces_golden_vectors():
    import export
    roles = export.as_roles("rnn", export.load_weights("rnn"))
    g = export.load_golden(data.ARTIFACTS_DIR / "rnn" / "golden")
    ref = fp.run_float(roles, g["inputs"])
    assert np.abs(ref["x_T"] - g["final_state"]).max() < 1e-6
    assert np.abs(ref["z"] - g["logits"]).max() < 1e-5


@pytest.mark.parametrize("model", ["esn", "esn/a1-32"])
def test_cli_artifacts_option_reads_and_writes_next_to_that_dir(model, tmp_path, monkeypatch):
    # fixedpoint.py --model esn --artifacts <dir>: weights from <dir>/esn, outputs in <dir>/../results/numerics.
    # A variant id esn/a1-32 reads <dir>/esn/a1-32 and writes quant_esn_a1-32.*.
    import export
    rng = np.random.default_rng(11)
    names = export.ARRAY_NAMES["esn"]
    arrays = {n: (0.5 * a).astype(np.float32) for n, a in zip(names, _random_roles(rng))}
    root = tmp_path / "dryrun" / "artifacts"
    norm = tmp_path / "norm.json"
    norm.write_text("{}", encoding="utf-8")

    def fake_splits(*a, **k):
        r = np.random.default_rng(12)
        return {s: data.Split(s, r.standard_normal((6, 12, 6)).astype(np.float32), r.integers(0, 6, 6),
                              np.ones(6, dtype=np.int64)) for s in ("fit", "val", "test")}, {}

    export.export_model(model, arrays, fake_splits()[0]["test"].X, out_root=root, n_golden=2, norm_path=norm)
    monkeypatch.setattr(data, "load_splits", fake_splits)
    monkeypatch.setattr(fp, "candidate_configs", lambda ranges: [fp.recommended_config(ranges)])

    fp.main(["--model", model, "--artifacts", str(root)])

    out = tmp_path / "dryrun" / "results" / "numerics"
    meta = json.loads((out / f"quant_{export.model_name(model)}.json").read_text())
    assert meta["artifacts"] == root.resolve().as_posix()
    assert meta["ranges"]["W_out"] == pytest.approx(float(np.abs(arrays["W_out"]).max()))
    assert f"--artifacts {root.resolve().as_posix()}" in (out / f"quant_{export.model_name(model)}.md").read_text()
    fp.main(["--model", model, "--artifacts", str(root), "--report-only"])  # reads back from the same dir
    assert fp.out_dir_for(fp.ARTIFACTS_DIR) == fp.OUT_DIR == fp.out_dir_for(data.ARTIFACTS_DIR)


# ---------------------------------------------------------------- leaky update (plan task 2.5)


def test_leak_shift_accepts_powers_of_two_only():
    assert [fp.leak_shift(2.0 ** -k) for k in range(fp.LEAK_SHIFT_MAX + 1)] == list(range(fp.LEAK_SHIFT_MAX + 1))
    for bad in (0.1, 0.3, 0.0, -0.5, 1.5, 2.0 ** -(fp.LEAK_SHIFT_MAX + 1)):
        with pytest.raises(ValueError):
            fp.leak_shift(bad)


def _leaky_reference(roles, U, cfg, k):
    """Window loop with the blend written out in plain Python integers: x += floor((y - x + 2^(k-1)) / 2^k)
    (AP_RND = round half up). Reuses _mac and the tanh model, which have their own tests."""
    qw, _ = fp.quantize_model(roles, cfg)
    sF = cfg.state.F
    out = []
    for u in U:
        Ui = fp.from_float(np.asarray(u, np.float32).astype(np.float64)[None], cfg.input)  # as run_fixed
        x = np.zeros((1, qw["W_rec"].shape[0]), dtype=np.int64)
        for t in range(Ui.shape[1]):
            acc, _ = fp._mac([(qw["W_rec"], cfg.weight.F, x, sF), (qw["W_in"], cfg.weight.F, Ui[:, t], cfg.input.F)],
                             qw["b"], cfg.bias.F, cfg.accum)
            y = cfg.tanh.eval_int(acc, cfg.accum.F, replace(cfg.state, o="SAT", W=cfg.state.W + 2, I=cfg.state.I + 2))
            x = np.array([[int(xi) + ((int(yi) - int(xi) + (1 << (k - 1))) >> k)
                           for xi, yi in zip(x[0], y[0])]], dtype=np.int64)
        out.append(x[0])
    return np.array(out)


@pytest.mark.parametrize("k", [1, 4, 6])
def test_leaky_run_fixed_matches_integer_reference_and_float(k):
    rng = np.random.default_rng(40 + k)
    roles = _random_roles(rng)
    U = rng.standard_normal((3, 128, 6))
    cfg, a = fp.HW_CONFIG, 2.0 ** -k
    r = fp.run_fixed(roles, U, cfg, raw=True, leak=a)
    np.testing.assert_array_equal(r["int"]["x_T"], _leaky_reference(roles, U, cfg, k))
    assert r["stats"]["state_overflow"] == 0
    ref = fp.run_float(roles, U, leak=a)
    assert np.abs(r["x_T"] - ref["x_T"]).max() < 5e-3


def test_leak_one_is_the_plain_update():
    rng = np.random.default_rng(50)
    roles, U = _random_roles(rng), rng.standard_normal((4, 128, 6))
    a, b = fp.run_fixed(roles, U, fp.HW_CONFIG, raw=True), fp.run_fixed(roles, U, fp.HW_CONFIG, raw=True, leak=1.0)
    for key in ("x_1", "x_T", "z"):
        np.testing.assert_array_equal(a["int"][key], b["int"][key])
    np.testing.assert_array_equal(fp.run_float(roles, U)["x_T"], fp.run_float(roles, U, leak=1.0)["x_T"])
