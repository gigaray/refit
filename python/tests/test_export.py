"""Round-trip tests for python/export.py (spec/model_spec.md section 4)."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import data
import export
import fixedpoint
import metrics


COMMITTED_MODELS = ["rnn", "esn", "esn/a1-32", "esn/a1-64"]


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
#include <cstddef>
#include "esn_arm.h"
int main(int argc, char **argv) {
    static esn_weights_t w;
    if (load_weights_binary(&w, argv[1]) != 0) return 1;
    const float *p = &w.W_in[0][0];  // the five arrays are contiguous floats, in file order, before leak
    for (size_t i = 0; i < offsetof(esn_weights_t, leak) / sizeof(float); ++i) std::printf("%a\n", (double)p[i]);
    std::printf("%a\n", (double)w.leak);  // not in weights.bin: the loader sets 1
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
    np.testing.assert_array_equal(got[:-1], want)
    assert got[-1] == 1.0


def _arm_golden_exe(tmp_path):
    """Build arm/test_esn_arm.cpp + esn_arm.cpp with g++ (x86) as in arm/Makefile."""
    arm = data.REPO_ROOT / "arm"
    exe = tmp_path / "test_esn_arm_x86.exe"
    subprocess.run(["g++", "-std=c++11", "-O2", "-I", str(arm), str(arm / "esn_arm.cpp"),
                    str(arm / "test_esn_arm.cpp"), "-o", str(exe), "-lm"], check=True, capture_output=True)
    return exe


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not on PATH")
@pytest.mark.parametrize("model_id", ["rnn", "esn/a1-32", "esn/a1-64"])
def test_arm_golden_passes_on_committed_models(model_id, tmp_path):
    """RC-ARM float32 (leak from golden/manifest.json) matches each committed model's golden windows."""
    d = export.model_dir(model_id)
    if not (d / "weights.bin").is_file():
        pytest.skip(f"{d} not exported")
    r = subprocess.run([str(_arm_golden_exe(tmp_path)), "golden", str(d)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Class agreement: 64 / 64" in r.stdout and "PASS" in r.stdout


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not on PATH")
def test_arm_golden_fails_if_the_leak_is_ignored(tmp_path):
    """The leak really comes from the manifest: ESN a = 1/32 run as non-leaky (manifest leak 1) must FAIL."""
    src = export.model_dir("esn/a1-32")
    if not (src / "weights.bin").is_file():
        pytest.skip(f"{src} not exported")
    d = tmp_path / "a1-32_as_nonleaky"
    shutil.copytree(src / "golden", d / "golden")
    shutil.copy(src / "weights.bin", d / "weights.bin")
    m = d / "golden" / "manifest.json"
    text = m.read_text(encoding="utf-8")
    assert '"leak": 0.03125,' in text
    m.write_text(text.replace('"leak": 0.03125,', '"leak": 1.0,'), encoding="utf-8")
    r = subprocess.run([str(_arm_golden_exe(tmp_path)), "golden", str(d)], capture_output=True, text=True)
    assert r.returncode == 1 and "FAIL" in r.stdout, r.stdout + r.stderr


def test_fixed_header_is_rounded_weights(exported):
    """weights_fixed.h holds exactly the HW_CONFIG-rounded weights, in role order, on the type's grid."""
    model, arrays, _, d = exported
    parsed = export.parse_fixed_header(d / "weights_fixed.h")
    assert list(parsed) == list(export.FIXED_NAMES)
    ints, fmts, clipped = export.quantize_weights(model, arrays)
    assert sum(clipped.values()) == 0
    for name, a, f, w in zip(export.FIXED_NAMES, ints, fmts, export.as_roles(model, arrays)):
        np.testing.assert_array_equal(parsed[name], fixedpoint.to_float(a, f.F))
        np.testing.assert_array_equal(parsed[name] * 2.0 ** f.F, np.round(parsed[name] * 2.0 ** f.F))
        assert np.abs(parsed[name] - w).max() <= 2.0 ** -(f.F + 1)  # round to nearest


def test_fixed_header_counts_saturation(tmp_path):
    arrays = _random_arrays("esn")
    arrays["W_out"][0, :3] = [40.0, -50.0, 14.8]  # readout_weight_t is +-32: two clip, 14.8 fits
    arrays["W_in"][0, 0] = 2.5                    # weight_t is +-2
    clipped = export.write_fixed_header("esn", arrays, tmp_path / "weights_fixed.h")
    assert clipped["refit_W_out"] == 2 and clipped["refit_W_in"] == 1 and sum(clipped.values()) == 3
    parsed = export.parse_fixed_header(tmp_path / "weights_fixed.h")
    f, fw = fixedpoint.HW_CONFIG.w_out, fixedpoint.HW_CONFIG.weight
    assert parsed["refit_W_out"][0, 0] == f.max_value and parsed["refit_W_out"][0, 1] == -32.0
    assert abs(parsed["refit_W_out"][0, 2] - 14.8) <= f.lsb / 2
    assert parsed["refit_W_in"][0, 0] == fw.max_value


def test_golden_fixed_matches_model(exported):
    model, arrays, U, d = exported
    g = export.load_golden(d / "golden" / "fixed")
    m = json.loads((d / "golden" / "fixed" / "manifest.json").read_text())
    assert set(g) == {"inputs_q", "state_step1_q", "final_state_q", "logits_q", "classes_q"}
    assert all(a.dtype == np.int32 for a in g.values()) and m["n_windows"] == 8
    cfg = fixedpoint.HW_CONFIG
    np.testing.assert_array_equal(g["inputs_q"], fixedpoint.from_float(U[:8], cfg.input))
    r = fixedpoint.run_fixed(export.as_roles(model, arrays), U[:8], cfg, raw=True)
    np.testing.assert_array_equal(g["state_step1_q"], r["int"]["x_1"])
    np.testing.assert_array_equal(g["final_state_q"], r["int"]["x_T"])
    np.testing.assert_array_equal(g["logits_q"], r["int"]["z"])
    np.testing.assert_array_equal(g["classes_q"], np.argmax(g["logits_q"], axis=1))
    assert m["files"]["logits_q"]["frac_bits"] == cfg.logit.F == 22
    # step 1 from x = 0 is tanh(W_in u + b) on the rounded operands: within a state LSB of float
    W_in, _, b, _, _ = (fixedpoint.to_float(a, f.F) for a, f in zip(*export.quantize_weights(model, arrays)[:2]))
    u0 = fixedpoint.to_float(g["inputs_q"][:, 0], cfg.input.F)
    x1 = fixedpoint.to_float(g["state_step1_q"], cfg.state.F)
    assert np.abs(x1 - np.tanh(u0 @ W_in.T + b)).max() <= 2 * cfg.state.lsb


def test_hw_config_matches_refit_common_h():
    """fixedpoint.HW_CONFIG must describe the typedefs the HLS code compiles with."""
    text = (data.REPO_ROOT / "hls" / "common" / "refit_common.h").read_text(encoding="utf-8")
    td = {name: (int(w), int(i)) for w, i, name in re.findall(r"typedef ap_fixed<(\d+),\s*(\d+)>\s+(\w+);", text)}
    cfg = fixedpoint.HW_CONFIG
    for name, f in [("input_t", cfg.input), ("weight_t", cfg.weight), ("bias_t", cfg.bias),
                    ("readout_weight_t", cfg.w_out), ("readout_bias_t", cfg.b_out), ("accum_t", cfg.accum),
                    ("state_t", cfg.state), ("logit_t", cfg.logit)]:
        assert td[name] == (f.W, f.I), name
    assert (cfg.accum.q, cfg.accum.o, cfg.logit.q, cfg.logit.o) == ("TRN", "WRAP", "TRN", "WRAP")
    assert cfg.input.q == "RND_CONV" and cfg.weight.q == "RND" and cfg.tanh == fixedpoint.TANH_RECOMMENDED
    assert (cfg.w_out.q, cfg.w_out.o, cfg.b_out.q, cfg.b_out.o) == ("RND", "SAT", "RND", "SAT")


def test_readout_type_keeps_small_readouts_bit_identical():
    """readout_weight_t has weight_t's fraction bits: a readout inside +-2 rounds to the same grid values
    (so the RNN's weights_fixed.h values and logits do not move), and the wider range does not clip."""
    cfg, old = fixedpoint.HW_CONFIG, fixedpoint.Fmt(16, 2, "RND", "SAT")
    assert cfg.w_out.F == cfg.weight.F == old.F and cfg.b_out.F == old.F
    rng = np.random.default_rng(7)
    small = rng.uniform(-1.999, 1.999, 5000)
    np.testing.assert_array_equal(fixedpoint.from_float(small, cfg.w_out), fixedpoint.from_float(small, old))
    big = np.array([-31.99, -14.8, 6.8, 23.0, 31.99])  # dry-run maxima (2.4 stress, 2.4 leaky) and the edges
    q = fixedpoint.from_float(big, cfg.w_out)
    assert np.abs(fixedpoint.to_float(q, cfg.w_out.F) - big).max() <= cfg.w_out.lsb / 2


@pytest.mark.parametrize("model", COMMITTED_MODELS)
def test_committed_fixed_artifacts(model):
    """Committed weights_fixed.h and golden/fixed/ are current and meet spec section 6 on the golden set."""
    d = export.model_dir(model)
    if not (d / "golden" / "fixed" / "manifest.json").is_file():
        pytest.skip(f"artifacts/{model}/golden/fixed not exported yet")
    arrays = export.load_weights(model)
    ints, fmts, _ = export.quantize_weights(model, arrays)
    parsed = export.parse_fixed_header(d / "weights_fixed.h")
    for name, a, f in zip(export.FIXED_NAMES, ints, fmts):
        np.testing.assert_array_equal(parsed[name], fixedpoint.to_float(a, f.F))
    g, gq = export.load_golden(d / "golden"), export.load_golden(d / "golden" / "fixed")
    r = fixedpoint.run_fixed(export.as_roles(model, arrays), g["inputs"], fixedpoint.HW_CONFIG, raw=True,
                             leak=export.load_leak(model))
    for key, src in [("inputs_q", "u"), ("state_step1_q", "x_1"), ("final_state_q", "x_T"), ("logits_q", "z")]:
        np.testing.assert_array_equal(gq[key], r["int"][src])
    cfg = fixedpoint.HW_CONFIG
    assert np.abs(fixedpoint.to_float(gq["final_state_q"], cfg.state.F) - g["final_state"]).max() <= 1e-2
    assert np.abs(fixedpoint.to_float(gq["logits_q"], cfg.logit.F) - g["logits"]).max() <= 2e-2
    assert np.mean(gq["classes_q"] == g["classes"]) >= 0.99


@pytest.mark.parametrize("model", COMMITTED_MODELS)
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
    _, Z = metrics.forward_batch(*W, g["inputs"].astype(np.float64), leak=export.load_leak(model))
    np.testing.assert_allclose(g["logits"], Z, atol=1e-5)
    np.testing.assert_array_equal(g["classes"], metrics.predict(Z))
    if (data.DATA_DIR / "test" / "y_test.txt").is_file():
        splits, _ = data.load_splits()
        np.testing.assert_array_equal(g["inputs"], splits["test"].X[: export.GOLDEN_N])


# ---------------------------------------------------------------- model ids (variants such as esn/a1-32)


def test_model_ids():
    assert export.model_kind("rnn") == "rnn" and export.model_kind("esn/a1-32") == "esn"
    assert export.model_name("esn/a1-32") == "esn_a1-32" and export.model_name("esn") == "esn"
    assert export.model_dir("esn/a1-32", root=Path("r")) == Path("r") / "esn" / "a1-32"
    for bad in ["lstm", "esn/", "esn/../rnn", "esn\a1", "/esn", "esn/a 1", ""]:
        with pytest.raises(ValueError):
            export.model_kind(bad)
    with pytest.raises(KeyError):
        export.check_arrays("esn/a1-32", _random_arrays("rnn"))  # variants keep their kind's array names


@pytest.mark.parametrize("variant", ["a1-32", "a1-64"])
def test_reexport_of_committed_variant_is_byte_identical(variant, tmp_path):
    """export_model("esn/<v>") rebuilds Abhijit's committed artifacts/esn/<v>/ files exactly (manifests
    up to source_commit), so the variant tooling writes the same files as a plain "esn" export."""
    model = f"esn/{variant}"
    src = export.model_dir(model)
    if not (src / "golden" / "manifest.json").is_file():
        pytest.skip(f"artifacts/{model} not exported")
    root = tmp_path / "artifacts"
    root.mkdir()
    shutil.copy(data.NORM_PATH, root / "norm.json")
    U = export.load_golden(src / "golden")["inputs"]
    d = export.export_model(model, export.load_weights(model), U, out_root=root, norm_path=root / "norm.json",
                            leak=export.load_leak(model))
    assert d == root / "esn" / variant
    files = sorted(p.relative_to(src) for p in src.rglob("*") if p.is_file() and p.name != "reservoir.json")
    assert files == sorted(p.relative_to(d) for p in d.rglob("*") if p.is_file())
    for f in files:
        if f.name == "manifest.json":
            a, b = (json.loads((x / f).read_text(encoding="utf-8")) for x in (src, d))
            a.pop("source_commit"), b.pop("source_commit")
            assert a == b, f
        else:
            assert (src / f).read_bytes() == (d / f).read_bytes(), f


# ---------------------------------------------------------------- leak rate (plan task 2.5)


def test_leaky_export_round_trip(tmp_path):
    arrays = _random_arrays("esn", seed=11)
    U = np.random.default_rng(12).standard_normal((10, data.T, data.N_IN)).astype(np.float32)
    norm = tmp_path / "norm.json"
    norm.write_text("{}", encoding="utf-8")
    a = 1 / 16
    d = export.export_model("esn", arrays, U, out_root=tmp_path, n_golden=6, norm_path=norm, leak=a)
    assert export.load_leak("esn", root=tmp_path) == a
    assert list(export.load_weights("esn", root=tmp_path)) == list(export.ARRAY_NAMES["esn"])
    for man in (d / "golden" / "manifest.json", d / "golden" / "fixed" / "manifest.json"):
        m = json.loads(man.read_text())
        assert m["leak"] == a and m["leak_shift"] == 4
    assert "#define REFIT_LEAK 6.25e-02f" in (d / "weights.h").read_text()
    assert "#define REFIT_LEAK_SHIFT 4" in (d / "weights_fixed.h").read_text()
    # golden/ is the leaky float loop, golden/fixed/ the leaky fixed-point model
    g, gq = export.load_golden(d / "golden"), export.load_golden(d / "golden" / "fixed")
    roles = export.as_roles("esn", arrays)
    for n in range(6):
        xT, z = metrics.forward_window(*[w.astype(np.float64) for w in roles], U[n].astype(np.float64), leak=a)
        np.testing.assert_allclose(g["final_state"][n], xT, rtol=0, atol=1e-6)
    r = fixedpoint.run_fixed(roles, U[:6], fixedpoint.HW_CONFIG, raw=True, leak=a)
    np.testing.assert_array_equal(gq["final_state_q"], r["int"]["x_T"])
    plain = fixedpoint.run_fixed(roles, U[:6], fixedpoint.HW_CONFIG, raw=True)
    assert not np.array_equal(gq["final_state_q"], plain["int"]["x_T"])  # the leak is really applied


def test_non_leaky_export_has_no_leak_entry_and_bad_leak_is_refused(tmp_path):
    arrays = _random_arrays("esn", seed=13)
    U = np.zeros((4, data.T, data.N_IN), dtype=np.float32)
    norm = tmp_path / "norm.json"
    norm.write_text("{}", encoding="utf-8")
    export.export_model("esn", arrays, U, out_root=tmp_path, n_golden=2, norm_path=norm)
    with np.load(tmp_path / "esn" / "weights.npz") as z:
        assert export.LEAK_KEY not in z.files
    assert export.load_leak("esn", root=tmp_path) == 1.0
    assert "#define REFIT_LEAK_SHIFT 0" in (tmp_path / "esn" / "weights_fixed.h").read_text()
    with pytest.raises(ValueError, match="not 2\^-k"):
        export.export_model("esn", arrays, U, out_root=tmp_path / "bad", n_golden=2, norm_path=norm, leak=0.1)
    assert not (tmp_path / "bad").exists()
