"""Export trained weights, a C header, and golden test vectors (spec/model_spec.md section 4).

Writes, for a model id such as "rnn", "esn" or "esn/a1-32" (see model_kind):

    artifacts/<model>/weights.npz         float32 arrays, spec names
    artifacts/<model>/weights.h           static const float arrays, same names and shapes
    artifacts/<model>/weights.bin         raw little-endian float32, all five arrays concatenated
    artifacts/<model>/weights_fixed.h     weight_t / bias_t / readout_* arrays already rounded to the hardware grid
    artifacts/<model>/golden/*.bin        little-endian float32 / int32, described by manifest.json
    artifacts/<model>/golden/manifest.json
    artifacts/<model>/golden/fixed/       the same windows through python/fixedpoint.py HW_CONFIG, as
                                          int32 LSB counts (bit-exact targets for HLS C simulation)

Leak rate (leaky ESN, spec section 2): export_model(..., leak=a) with a = 2^-k. It is stored in
weights.npz as a 0-d array `leak` only when a != 1 (load_leak returns 1 when it is absent), written to
both golden manifests, and to the headers as REFIT_LEAK (weights.h) and REFIT_LEAK_SHIFT (weights_fixed.h).

Normalization constants are shared by both models and live in artifacts/norm.json (written by
data.py); the manifest records its path and hash.

Golden vectors are produced by the shared NumPy loop (metrics.forward_window) with the float32 weights
promoted to float64, and the results are rounded to float32 for storage.

Usage (re-export from an existing weights.npz):
    python python/export.py rnn
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

import data
import fixedpoint
import metrics

# Array roles in spec order: input weights, recurrent weights, state bias, readout weights, readout bias.
ROLES = ("input", "recurrent", "bias", "readout", "readout_bias")
ARRAY_NAMES = {
    "rnn": ("W_x", "W_rec", "b", "W_out", "b_out"),
    "esn": ("W_in", "W_res", "b_res", "W_out", "b_out"),
}
GOLDEN_N = 64


def expected_shapes(n_in=data.N_IN, n_h=64, n_out=data.N_CLASSES) -> dict[str, tuple]:
    return dict(zip(ROLES, [(n_h, n_in), (n_h, n_h), (n_h,), (n_out, n_h), (n_out,)]))


_ID_PART = re.compile(r"[A-Za-z0-9_.-]+")


def model_kind(model: str) -> str:
    """Model id -> kind. An id is the path of the model's directory under artifacts/: the kind ("rnn",
    "esn"), optionally followed by variant directories, e.g. "esn/a1-32" for artifacts/esn/a1-32/.
    The kind picks the array names (ARRAY_NAMES) and what is trainable; variants share them."""
    parts = str(model).split("/")
    if parts[0] not in ARRAY_NAMES or any(p in ("", ".", "..") or not _ID_PART.fullmatch(p) for p in parts):
        raise ValueError(f"model id must be one of {sorted(ARRAY_NAMES)}, optionally followed by "
                         f"/<variant> (e.g. esn/a1-32), got {model!r}")
    return parts[0]


def model_name(model: str) -> str:
    """Model id as a file-name part and label: "esn/a1-32" -> "esn_a1-32"."""
    model_kind(model)
    return str(model).replace("/", "_")


def model_dir(model: str, root: Path = data.ARTIFACTS_DIR) -> Path:
    model_kind(model)
    return Path(root) / model


def check_arrays(model: str, arrays: dict) -> dict[str, np.ndarray]:
    """Validate names, shapes and values; return float32 copies in spec order."""
    names = ARRAY_NAMES[model_kind(model)]
    if set(arrays) != set(names):
        raise KeyError(f"{model} needs arrays {names}, got {sorted(arrays)}")
    out = {}
    n_h = np.shape(arrays[names[1]])[0]
    for role, name in zip(ROLES, names):
        a = np.asarray(arrays[name], dtype=np.float32)
        if a.shape != expected_shapes(n_h=n_h)[role]:
            raise ValueError(f"{name}: shape {a.shape}, expected {expected_shapes(n_h=n_h)[role]}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name} has non-finite values")
        out[name] = a
    return out


def as_roles(model: str, arrays: dict) -> tuple[np.ndarray, ...]:
    """Arrays in forward_window argument order (W_in, W_rec, b, W_out, b_out)."""
    return tuple(arrays[name] for name in ARRAY_NAMES[model_kind(model)])


# ---------------------------------------------------------------- C header


def _c_float(v: np.float32) -> str:
    # Shortest decimal that parses back to the same float32, e.g. "-1.2345678e-02f".
    return np.format_float_scientific(np.float32(v), unique=True, trim="0") + "f"


def _c_initializer(a: np.ndarray, indent: int = 1, fmt=_c_float) -> str:
    pad = "    " * indent
    if a.ndim == 1:
        items = [fmt(v) for v in a]
        if len(items) <= 8:
            return "{" + ", ".join(items) + "}"
        lines = [", ".join(items[i:i + 8]) for i in range(0, len(items), 8)]
        return "{\n" + ",\n".join(pad + line for line in lines) + "\n" + "    " * (indent - 1) + "}"
    rows = [pad + _c_initializer(row, indent + 1, fmt) for row in a]
    return "{\n" + ",\n".join(rows) + "\n" + "    " * (indent - 1) + "}"


def write_header(model: str, arrays: dict, path: Path, leak: float = 1.0) -> None:
    arrays = check_arrays(model, arrays)
    model = model_kind(model)  # header text names the kind, so a variant's header matches a plain export
    names = ARRAY_NAMES[model]
    n_h, n_in = arrays[names[0]].shape
    n_out = arrays[names[3]].shape[0]
    guard = f"REFIT_{model.upper()}_WEIGHTS_H"
    lines = [
        f"// Generated by python/export.py from artifacts/{model}/weights.npz. Do not edit.",
        f"// Model: {model}. Layout per spec/model_spec.md section 4:",
        "// row-major, matrix x column vector, float32 values written exactly.",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        f"#define REFIT_N_IN {n_in}",
        f"#define REFIT_N_H {n_h}",
        f"#define REFIT_N_OUT {n_out}",
        f"#define REFIT_T {data.T}",
        f"#define REFIT_LEAK {_c_float(np.float32(leak))}  // leak rate a: x = (1-a) x + a tanh(...); 1 = non-leaky",
        "",
    ]
    for name in names:
        a = arrays[name]
        dims = "".join(f"[{d}]" for d in a.shape)
        lines.append(f"static const float {name}{dims} = {_c_initializer(a)};")
        lines.append("")
    lines.append(f"#endif  // {guard}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


_DECL = re.compile(r"static const float (\w+)((?:\[\d+\])+)\s*=\s*(\{.*?\});", re.S)
_NUM = re.compile(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?f", re.I)


def parse_header(path: Path) -> dict[str, np.ndarray]:
    """Read the arrays back out of a header written by write_header (for round-trip tests)."""
    text = Path(path).read_text(encoding="utf-8")
    out = {}
    for name, dims, body in _DECL.findall(text):
        shape = tuple(int(d) for d in re.findall(r"\d+", dims))
        values = [np.float32(s[:-1]) for s in _NUM.findall(body)]
        out[name] = np.array(values, dtype=np.float32).reshape(shape)
    return out


# ---------------------------------------------------------------- fixed-point header (HLS)

# Hardware array names in role order, independent of the model's own names.
FIXED_NAMES = ("refit_W_in", "refit_W_res", "refit_b_res", "refit_W_out", "refit_b_out")
_FIXED_TYPES = ("weight_t", "weight_t", "bias_t", "readout_weight_t", "readout_bias_t")


def quantize_weights(model: str, arrays: dict, cfg=fixedpoint.HW_CONFIG) -> tuple[list, list, dict]:
    """Role-ordered integer arrays (LSB counts), their formats, and per-role saturation counts."""
    q, clipped = fixedpoint.quantize_model(as_roles(model, check_arrays(model, arrays)), cfg)
    keys = ("W_in", "W_rec", "b", "W_out", "b_out")
    fmts = [cfg.weight, cfg.weight, cfg.bias, cfg.w_out, cfg.b_out]
    return [q[k] for k in keys], fmts, dict(zip(FIXED_NAMES, (clipped[k] for k in keys)))


def _c_exact(v: float) -> str:
    # repr is the shortest decimal that parses back to the same double; grid values are exact doubles.
    s = repr(float(v))
    return s if ("." in s or "e" in s) else s + ".0"


def write_fixed_header(model: str, arrays: dict, path: Path, cfg=fixedpoint.HW_CONFIG, leak: float = 1.0) -> dict:
    """weights_fixed.h: the five arrays in their hardware types (weight_t, bias_t, readout_weight_t,
    readout_bias_t), rounded with AP_RND / AP_SAT (spec section 5).

    Every literal is exactly representable in its type, so the implicit double -> ap_fixed conversion
    in the initializer is exact whatever its rounding mode. Returns the saturation counts.
    """
    k = fixedpoint.leak_shift(leak)
    ints, fmts, clipped = quantize_weights(model, arrays, cfg)
    model = model_kind(model)
    guard = "REFIT_WEIGHTS_FIXED_H"
    lines = [
        f"// Generated by python/export.py from artifacts/{model}/weights.npz. Do not edit.",
        f"// Model: {model}. Weights rounded to the hardware grid by python/fixedpoint.py HW_CONFIG",
        "// (AP_RND, AP_SAT; spec/model_spec.md sections 4-5). Each literal is exactly representable,",
        "// so the double -> ap_fixed conversion below is exact. Role names, same for every model.",
        f"// Saturated values: {sum(clipped.values())} ({', '.join(f'{k} {v}' for k, v in clipped.items())})",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#ifndef REFIT_COMMON_H",
        '#error "include refit_common.h before weights_fixed.h"',
        "#endif",
    ]
    for t, f in sorted(set(zip(_FIXED_TYPES, fmts)), key=lambda p: p[0]):
        lines.append(f"static_assert({t}::width == {f.W} && {t}::iwidth == {f.I}, "
                     f'"weights_fixed.h was generated for {t} = ap_fixed<{f.W},{f.I}>; re-run python/export.py");')
    lines.append("")
    lines.append(f"// Leak rate a = 2^-REFIT_LEAK_SHIFT (0 = non-leaky): x += AP_{cfg.blend_q}((tanh(...) - x) >> shift)")
    lines.append(f"#define REFIT_LEAK_SHIFT {k}")
    lines.append("")
    for name, ctype, a, f in zip(FIXED_NAMES, _FIXED_TYPES, ints, fmts):
        vals = fixedpoint.to_float(a, f.F)
        dims = "".join(f"[{d}]" for d in vals.shape)
        lines.append(f"static const {ctype} {name}{dims} = {_c_initializer(vals, fmt=_c_exact)};")
        lines.append("")
    lines.append(f"#endif  // {guard}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return clipped


_FIXED_DECL = re.compile(r"static const \w+ (\w+)((?:\[\d+\])+)\s*=\s*(\{.*?\});", re.S)
_FIXED_NUM = re.compile(r"[-+]?\d+\.\d*(?:e[-+]?\d+)?|[-+]?\d+e[-+]?\d+", re.I)


def parse_fixed_header(path: Path) -> dict[str, np.ndarray]:
    """Read the float64 values back out of weights_fixed.h (for tests)."""
    out = {}
    for name, dims, body in _FIXED_DECL.findall(Path(path).read_text(encoding="utf-8")):
        shape = tuple(int(d) for d in re.findall(r"\d+", dims))
        out[name] = np.array([float(s) for s in _FIXED_NUM.findall(body)], dtype=np.float64).reshape(shape)
    return out


# ---------------------------------------------------------------- raw binary


def write_bin(model: str, arrays: dict, path: Path) -> None:
    """All five arrays as raw little-endian float32, concatenated in spec order, each row-major.

    Order (ESN names): W_in, W_res, b_res, W_out, b_out; 4,934 floats for N_h=64, N_in=6, N_out=6.
    No header: this is what arm/esn_arm.cpp load_weights_binary reads.
    """
    arrays = check_arrays(model, arrays)
    flat = np.concatenate([a.ravel(order="C") for a in as_roles(model, arrays)])
    np.ascontiguousarray(flat, dtype="<f4").tofile(path)


def read_bin(model: str, path: Path, n_in=data.N_IN, n_h=64, n_out=data.N_CLASSES) -> dict[str, np.ndarray]:
    """Inverse of write_bin; raises if the file size does not match the expected shapes."""
    flat = np.fromfile(path, dtype="<f4").astype(np.float32)
    shapes = expected_shapes(n_in=n_in, n_h=n_h, n_out=n_out)
    sizes = [int(np.prod(shapes[r])) for r in ROLES]
    if flat.size != sum(sizes):
        raise ValueError(f"{path}: {flat.size} floats, expected {sum(sizes)}")
    parts = np.split(flat, np.cumsum(sizes)[:-1])
    return {name: part.reshape(shapes[role])
            for name, role, part in zip(ARRAY_NAMES[model_kind(model)], ROLES, parts)}


# ---------------------------------------------------------------- golden vectors


def compute_golden(model: str, arrays: dict, U: np.ndarray, leak: float = 1.0) -> dict[str, np.ndarray]:
    """Reference outputs for windows U [N][T][N_in]: float64 math on float32 weights, stored float32."""
    W = [a.astype(np.float64) for a in as_roles(model, check_arrays(model, arrays))]
    U = np.asarray(U, dtype=np.float32)
    x1s, xTs, zs = [], [], []
    for u in U.astype(np.float64):
        xT, z, x1 = metrics.forward_window(*W, u, return_step1=True, leak=leak)
        x1s.append(x1), xTs.append(xT), zs.append(z)
    logits = np.array(zs)
    return {
        "inputs": U,
        "state_step1": np.array(x1s, dtype=np.float32),
        "final_state": np.array(xTs, dtype=np.float32),
        "logits": logits.astype(np.float32),
        "classes": metrics.predict(logits).astype(np.int32),  # argmax of the float64 logits
    }


GOLDEN_FILES = {  # name -> (file, dtype, shape description)
    "inputs": ("inputs.bin", "float32", "[N][T][N_in]"),
    "state_step1": ("state_step1.bin", "float32", "[N][N_h]"),
    "final_state": ("final_state.bin", "float32", "[N][N_h]"),
    "logits": ("logits.bin", "float32", "[N][N_out]"),
    "classes": ("classes.bin", "int32", "[N]"),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_commit() -> str | None:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=data.REPO_ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "python"], cwd=data.REPO_ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def write_golden(model: str, arrays: dict, U_test: np.ndarray, out_dir: Path,
                 n: int = GOLDEN_N, norm_path: Path = data.NORM_PATH, leak: float = 1.0) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    golden = compute_golden(model, arrays, U_test[:n], leak=leak)
    files = {}
    for key, (fname, dtype, layout) in GOLDEN_FILES.items():
        a = np.ascontiguousarray(golden[key], dtype=np.dtype(dtype).newbyteorder("<"))
        a.tofile(out_dir / fname)
        files[key] = {"file": fname, "dtype": dtype, "shape": list(a.shape), "layout": layout,
                      "sha256": _sha256(out_dir / fname)}
    manifest = {
        "model": model_kind(model),
        "spec": "spec/model_spec.md section 4",
        "n_windows": len(golden["classes"]),
        "windows": f"test split, first {len(golden['classes'])} windows in file order (indices 0..{len(golden['classes']) - 1})",
        "byte_order": "little",
        "array_order": "row-major (C order)",
        "inputs": "normalized with norm.json: u = (raw - mean[c]) / std[c]",
        "reference": "python/metrics.py forward_window (leak rate below); float32 weights promoted to float64, "
                     "results rounded to float32; classes = argmax of float64 logits (lower index wins ties)",
        "initial_state": "zeros",
        "leak": float(leak),
        "leak_shift": fixedpoint.leak_shift(leak),
        "files": files,
        "weights": {name: {"file": f"../{name}", "sha256": _sha256(out_dir.parent / name)}
                    for name in ("weights.npz", "weights.h", "weights.bin", "weights_fixed.h")
                    if (out_dir.parent / name).is_file()},
        "norm": {"file": Path(_relpath(norm_path, out_dir)).as_posix(),
                 "sha256": _sha256(norm_path) if Path(norm_path).is_file() else None},
        "source_commit": _git_commit(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return golden


FIXED_GOLDEN = {  # name -> (file, run_fixed "int" key, Config attribute of its format, layout)
    "inputs_q": ("inputs_q.bin", "u", "input", "[N][T][N_in]"),
    "state_step1_q": ("state_step1_q.bin", "x_1", "state", "[N][N_h]"),
    "final_state_q": ("final_state_q.bin", "x_T", "state", "[N][N_h]"),
    "logits_q": ("logits_q.bin", "z", "logit", "[N][N_out]"),
}


def write_golden_fixed(model: str, arrays: dict, U_test: np.ndarray, out_dir: Path, n: int = GOLDEN_N,
                       cfg=fixedpoint.HW_CONFIG, leak: float = 1.0) -> dict:
    """golden/fixed/: the golden windows through the bit-accurate model of the hardware.

    Each array is int32 LSB counts: value = int * 2^-F, F from the manifest. HLS C simulation of the
    same windows must reproduce these exactly (spec section 6, bit-exact check).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    roles = as_roles(model, check_arrays(model, arrays))
    r = fixedpoint.run_fixed(roles, np.asarray(U_test[:n], dtype=np.float32), cfg, raw=True, leak=leak)
    _, _, clipped = quantize_weights(model, arrays, cfg)
    files, out = {}, {}
    for key, (fname, src, attr, layout) in FIXED_GOLDEN.items():
        f = getattr(cfg, attr)
        a = np.ascontiguousarray(r["int"][src], dtype="<i4")
        a.tofile(out_dir / fname)
        out[key] = a
        files[key] = {"file": fname, "dtype": "int32", "shape": list(a.shape), "layout": layout,
                      "format": str(f), "frac_bits": f.F, "sha256": _sha256(out_dir / fname)}
    out["classes_q"] = np.ascontiguousarray(r["pred"], dtype="<i4")
    out["classes_q"].tofile(out_dir / "classes_q.bin")
    files["classes_q"] = {"file": "classes_q.bin", "dtype": "int32", "shape": [len(out["classes_q"])],
                          "layout": "[N]", "sha256": _sha256(out_dir / "classes_q.bin")}
    manifest = {
        "model": model_kind(model),
        "spec": "spec/model_spec.md sections 4-6",
        "n_windows": len(out["classes_q"]),
        "windows": "same as ../manifest.json (inputs are ../inputs.bin converted to input_t)",
        "byte_order": "little",
        "array_order": "row-major (C order)",
        "values": "int32 counts of the format's LSB: value = int * 2^-frac_bits",
        "reference": "python/fixedpoint.py run_fixed with HW_CONFIG (refit_common.h types, tanh_lut, "
                     "C semantics of acc += W * x); classes = argmax of the fixed logits, lower index wins ties",
        "config": cfg.describe(),
        "leak": float(leak),
        "leak_shift": fixedpoint.leak_shift(leak),
        "weights": {"file": "../../weights_fixed.h", "saturated": clipped},
        "stats": {k: v for k, v in r["stats"].items() if k != "weights_clipped"},
        "files": files,
        "source_commit": _git_commit(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def _relpath(target: Path, start: Path) -> str:
    import os
    try:
        return os.path.relpath(Path(target).resolve(), Path(start).resolve())
    except ValueError:  # different drives on Windows
        return str(Path(target).resolve())


def load_golden(golden_dir: Path) -> dict[str, np.ndarray]:
    """Read golden .bin files back using manifest.json (shapes and dtypes)."""
    golden_dir = Path(golden_dir)
    manifest = json.loads((golden_dir / "manifest.json").read_text(encoding="utf-8"))
    out = {}
    for key, f in manifest["files"].items():
        dt = np.dtype(f["dtype"]).newbyteorder("<")
        out[key] = np.fromfile(golden_dir / f["file"], dtype=dt).reshape(f["shape"]).astype(f["dtype"])
    return out


# ---------------------------------------------------------------- top level


def export_model(model: str, arrays: dict, U_test: np.ndarray, out_root: Path = data.ARTIFACTS_DIR,
                 n_golden: int = GOLDEN_N, norm_path: Path = data.NORM_PATH, leak: float = 1.0) -> Path:
    """Write weights.npz, weights.h, weights.bin, weights_fixed.h, golden/ and golden/fixed/ for `model`.
    leak is the leaky-ESN leak rate a = 2^-k (1 = non-leaky, the default). Returns the model directory."""
    arrays = check_arrays(model, arrays)
    leak = float(leak)
    fixedpoint.leak_shift(leak)  # refuse leak rates the hardware cannot do, before writing anything
    d = model_dir(model, out_root)
    d.mkdir(parents=True, exist_ok=True)
    extra = {} if leak == 1.0 else {LEAK_KEY: np.float64(leak)}
    np.savez(d / "weights.npz", **arrays, **extra)
    write_header(model, arrays, d / "weights.h", leak=leak)
    write_bin(model, arrays, d / "weights.bin")
    clipped = write_fixed_header(model, arrays, d / "weights_fixed.h", leak=leak)
    if sum(clipped.values()):
        print(f"WARNING: {model}: {clipped} weights saturate in their hardware type (spec section 5 "
              "says to widen that type)")
    write_golden(model, arrays, U_test, d / "golden", n=n_golden, norm_path=norm_path, leak=leak)
    write_golden_fixed(model, arrays, U_test, d / "golden" / "fixed", n=n_golden, leak=leak)
    return d


LEAK_KEY = "leak"  # optional 0-d entry in weights.npz; absent means 1 (non-leaky)


def load_weights(model: str, root: Path = data.ARTIFACTS_DIR) -> dict[str, np.ndarray]:
    """The five weight arrays (without the optional leak entry; see load_leak)."""
    with np.load(model_dir(model, root) / "weights.npz") as z:
        return check_arrays(model, {k: z[k] for k in z.files if k != LEAK_KEY})


def load_leak(model: str, root: Path = data.ARTIFACTS_DIR) -> float:
    """Leak rate stored in weights.npz, 1.0 (non-leaky) when there is none."""
    with np.load(model_dir(model, root) / "weights.npz") as z:
        return float(z[LEAK_KEY]) if LEAK_KEY in z.files else 1.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-export header, weights.bin and golden vectors from weights.npz")
    ap.add_argument("model", help="model id: rnn, esn or a variant such as esn/a1-32 (artifacts/<id>/weights.npz)")
    args = ap.parse_args()
    arrays = load_weights(args.model)
    splits, _ = data.load_splits()
    d = export_model(args.model, arrays, splits["test"].X, leak=load_leak(args.model))
    print(f"wrote {d.relative_to(data.REPO_ROOT)}")


if __name__ == "__main__":
    main()
