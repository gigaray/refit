"""Round-trip tests for python/export.py (spec/model_spec.md section 4)."""

import json
import shutil
import subprocess

import numpy as np
import pytest

import data
import export
import metrics


def _random_arrays(model, seed=0, n_h=64):
    rng = np.random.default_rng(seed)
    shapes = export.expected_shapes(n_h=n_h)
    arrays = {}
    for role, name in zip(export.ROLES, export.ARRAY_NAMES[model]):
        scale = 1 / np.sqrt(n_h) if role == "recurrent" else 0.5
        arrays[name] = (scale * rng.standard_normal(shapes[role])).astype(np.float32)
    return arrays


@pytest.fixture(params=["rnn", "esn"])
def exported(request, tmp_path):
    model = request.param
    arrays = _random_arrays(model)
    U = np.random.default_rng(1).standard_normal((70, data.T, data.N_IN)).astype(np.float32)
    norm = tmp_path / "norm.json"
    norm.write_text("{}", encoding="utf-8")
    d = export.export_model(model, arrays, U, out_root=tmp_path, n_golden=8, norm_path=norm)
    return model, arrays, U, d


def test_npz_round_trip(exported):
    model, arrays, _, d = exported
    back = export.load_weights(model, root=d.parent)
    assert list(back) == list(export.ARRAY_NAMES[model])
    for k, a in arrays.items():
        np.testing.assert_array_equal(back[k], a)
        assert back[k].dtype == np.float32


def test_header_values_are_exact(exported):
    model, arrays, _, d = exported
    parsed = export.parse_header(d / "weights.h")
    assert list(parsed) == list(export.ARRAY_NAMES[model])
    for k, a in arrays.items():
        np.testing.assert_array_equal(parsed[k], a)


def test_golden_files_and_recompute_from_header(exported):
    model, _, U, d = exported
    manifest = json.loads((d / "golden" / "manifest.json").read_text())
    assert manifest["n_windows"] == 8 and manifest["byte_order"] == "little"
    assert (d / "golden" / "inputs.bin").stat().st_size == 8 * data.T * data.N_IN * 4
    assert (d / "golden" / "classes.bin").stat().st_size == 8 * 4

    g = export.load_golden(d / "golden")
    assert g["classes"].dtype == np.int32 and g["logits"].dtype == np.float32
    np.testing.assert_array_equal(g["inputs"], U[:8])

    W = export.as_roles(model, export.parse_header(d / "weights.h"))
    W_in, W_rec, b, W_out, b_out = W
    for i in range(8):
        xT, z, x1 = metrics.forward_window(*W, g["inputs"][i], return_step1=True)  # float32 path
        np.testing.assert_allclose(x1, np.tanh(W_in @ g["inputs"][i, 0] + b), atol=1e-6)
        np.testing.assert_allclose(g["state_step1"][i], x1, atol=1e-5)
        np.testing.assert_allclose(g["final_state"][i], xT, atol=1e-4)
        np.testing.assert_allclose(g["logits"][i], z, atol=1e-4)
        np.testing.assert_allclose(g["logits"][i], W_out @ g["final_state"][i] + b_out, atol=1e-5)
    np.testing.assert_array_equal(g["classes"], metrics.predict(g["logits"]))


def test_bin_layout_and_recompute_logits(exported):
    model, arrays, _, d = exported
    raw = (d / "weights.bin").read_bytes()
    assert len(raw) == 4934 * 4  # 64*6 + 64*64 + 64 + 6*64 + 6 floats
    want = np.concatenate([a.ravel() for a in export.as_roles(model, arrays)])
    np.testing.assert_array_equal(np.frombuffer(raw, dtype="<f4"), want)

    back = export.read_bin(model, d / "weights.bin")
    assert list(back) == list(export.ARRAY_NAMES[model])
    for k, a in arrays.items():
        np.testing.assert_array_equal(back[k], a)
    g = export.load_golden(d / "golden")
    W = [a.astype(np.float64) for a in export.as_roles(model, back)]
    _, Z = metrics.forward_batch(*W, g["inputs"].astype(np.float64))
    np.testing.assert_allclose(g["logits"], Z, atol=1e-5)
    np.testing.assert_array_equal(g["classes"], metrics.predict(Z))


def test_bin_wrong_size_rejected(tmp_path):
    p = tmp_path / "weights.bin"
    np.zeros(4933, dtype="<f4").tofile(p)
    with pytest.raises(ValueError):
        export.read_bin("esn", p)


def test_bad_arrays_rejected():
    arrays = _random_arrays("rnn")
    with pytest.raises(KeyError):
        export.check_arrays("esn", arrays)
    bad = dict(arrays, W_x=arrays["W_x"].T)
    with pytest.raises(ValueError):
        export.check_arrays("rnn", bad)
    bad = dict(arrays, b=np.full(64, np.nan, dtype=np.float32))
    with pytest.raises(ValueError):
        export.check_arrays("rnn", bad)


CPP_DUMP = r"""
#include <cstdio>
#include "weights.h"
template <typename T> void dump(const T *p, int n) { for (int i = 0; i < n; ++i) std::printf("%a\n", (double)p[i]); }
int main() {
    dump(&%IN%[0][0], REFIT_N_H * REFIT_N_IN);
    dump(&%REC%[0][0], REFIT_N_H * REFIT_N_H);
    dump(%B%, REFIT_N_H);
    dump(&W_out[0][0], REFIT_N_OUT * REFIT_N_H);
    dump(b_out, REFIT_N_OUT);
    return 0;
}
"""


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not on PATH")
def test_header_compiles_and_matches_in_cpp(exported, tmp_path):
    model, arrays, _, d = exported
    w_in, w_rec, bias = export.ARRAY_NAMES[model][:3]
    src = tmp_path / "dump.cpp"
    src.write_text(CPP_DUMP.replace("%IN%", w_in).replace("%REC%", w_rec).replace("%B%", bias))
    exe = tmp_path / "dump.exe"
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Werror", "-I", str(d), str(src), "-o", str(exe)],
                   check=True, capture_output=True)
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.split()
    got = np.array([float.fromhex(s) for s in out], dtype=np.float64)
    want = np.concatenate([a.ravel() for a in export.as_roles(model, arrays)]).astype(np.float64)
    np.testing.assert_array_equal(got, want)


ARM_DUMP = r"""
#include <cstdio>
#include "esn_arm.h"
int main(int argc, char **argv) {
    static esn_weights_t w;
    if (load_weights_binary(&w, argv[1]) != 0) return 1;
    const float *p = &w.W_in[0][0];  // struct fields are contiguous float arrays, in file order
    for (size_t i = 0; i < sizeof(w) / sizeof(float); ++i) std::printf("%a\n", (double)p[i]);
    return 0;
}
"""


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not on PATH")
def test_arm_loader_reads_bin(exported, tmp_path):
    """arm/esn_arm.cpp load_weights_binary reads weights.bin into the right fields."""
    model, arrays, _, d = exported
    arm = data.REPO_ROOT / "arm"
    src = tmp_path / "arm_dump.cpp"
    src.write_text(ARM_DUMP)
    exe = tmp_path / "arm_dump.exe"
    subprocess.run(["g++", "-std=c++17", "-I", str(arm), str(src), str(arm / "esn_arm.cpp"), "-o", str(exe)],
                   check=True, capture_output=True)
    out = subprocess.run([str(exe), str(d / "weights.bin")], check=True, capture_output=True,
                         text=True).stdout.split()
    got = np.array([float.fromhex(s) for s in out], dtype=np.float32)
    want = np.concatenate([a.ravel() for a in export.as_roles(model, arrays)])
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("model", ["rnn", "esn"])
def test_committed_artifacts_consistent(model):
    d = export.model_dir(model)
    if not (d / "golden" / "manifest.json").is_file():
        pytest.skip(f"artifacts/{model} not exported yet")
    arrays = export.load_weights(model)
    parsed = export.parse_header(d / "weights.h")
    from_bin = export.read_bin(model, d / "weights.bin")
    for k, a in arrays.items():
        np.testing.assert_array_equal(parsed[k], a)
        np.testing.assert_array_equal(from_bin[k], a)
    g = export.load_golden(d / "golden")
    assert len(g["classes"]) == export.GOLDEN_N
    W = [a.astype(np.float64) for a in export.as_roles(model, arrays)]
    _, Z = metrics.forward_batch(*W, g["inputs"].astype(np.float64))
    np.testing.assert_allclose(g["logits"], Z, atol=1e-5)
    np.testing.assert_array_equal(g["classes"], metrics.predict(Z))
    if (data.DATA_DIR / "test" / "y_test.txt").is_file():
        splits, _ = data.load_splits()
        np.testing.assert_array_equal(g["inputs"], splits["test"].X[: export.GOLDEN_N])
