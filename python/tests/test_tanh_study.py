"""Tests for python/tanh_study.py (task 2.1)."""

import numpy as np

import fixedpoint as fp
import tanh_study as ts


def test_input_grid_is_accum_raw_and_covers_range():
    x = ts.input_grid(np.random.default_rng(0))
    assert x.dtype == np.int64
    xf = fp.to_float(x, ts.ACCUM.F)
    assert xf.min() == -12 and xf.max() == 12
    assert len(x) == 24 * 2 ** 14 + 1 + 200_000


def test_evaluate_reports_floor_and_rom_size():
    x = ts.input_grid(np.random.default_rng(0))[::7]
    exact = ts.evaluate(fp.TanhExact("RND"), x, None)
    assert exact["max_err_lsb"] <= 0.5 + 1e-9 and exact["rom_bits"] == 0
    rec = ts.evaluate(fp.TANH_RECOMMENDED, x, None)
    assert rec["entries"] == 513 and rec["entry_bits"] == 17 and rec["rom_bytes"] == 1091
    assert rec["max_err_lsb"] <= 1.0
    short = ts.evaluate(fp.TanhLUT(step_log2=5, range=4.0, entry_F=16, x_F=20), x, None)
    assert short["max_err"] > 1 - np.tanh(4) - 1e-4  # dominated by saturating at 4


def test_candidates_include_recommended_and_unique_labels():
    c = ts.candidates()
    keys = [(x.label, x.out_q) for x in c]
    assert (fp.TANH_RECOMMENDED.label, "RND") in keys
    assert len(set(keys)) == len(keys)
