"""tanh approximation study (plan task 2.1, spec section 5).

Compares hardware tanh options against float64 tanh, all evaluated bit-accurately with fixedpoint.py
on accumulator inputs (accum_t, ap_fixed<32,10>, 22 fraction bits) and rounded to the state format
(ap_fixed<16,2>, 14 fraction bits, LSB = 2^-14 = 6.1e-5):

- TanhLUT: odd-symmetric table over [0, R) with step h = 2^-k, linear interpolation, |y| = 1 beyond R.
  Swept over R, k and the table entry width.
- TanhPLAN: shift-and-add piecewise linear (no ROM, no multiplier).
- TanhExact: float tanh rounded once to the state format (the error floor of any design with this
  output format).

Error metrics, on a dense input grid over [-12, 12] (all multiples of 2^-14 plus 200k random accum_t
values):
  max_err       max |y - tanh(x)|
  mean_err      mean |y - tanh(x)| over |x| <= 8 (uniform)
  bias          mean of (|y| - |tanh(x)|) over 0 < |x| <= 8 (systematic shrink (<0) or growth (>0))
  mean_err_rnn  mean |y - tanh(x)| over the RNN's float pre-activations on the validation split
                (1M samples), i.e. weighted by where the trained model actually operates

Writes results/numerics/tanh_study.csv and tanh_study.md. With --write-header, also generates
hls/common/tanh_table.h (the ROM for fixedpoint.TANH_RECOMMENDED) and hls/common/test/tanh_vectors.h
(bit-exact check vectors for the C++ unit test).

    python python/tanh_study.py [--write-header]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

import data
import fixedpoint as fp

SEED = 2101
OUT_DIR = data.REPO_ROOT / "results" / "numerics"
HLS_COMMON = data.REPO_ROOT / "hls" / "common"
ACCUM = fp.Fmt(32, 10)
STATE = fp.Fmt(16, 2)
LSB = STATE.lsb

RANGES = (2.0, 3.0, 4.0, 6.0, 8.0)
STEP_LOG2 = (2, 3, 4, 5, 6, 7, 8)
ENTRY_F = (12, 14, 16, 18)

# Vitis HLS 2026.1 csynth estimates, xck26-sfvc784-2LV-c, 10 ns clock, one tanh instance with an
# accum_t (ap_fixed<32,10>) input and state_t output. Filled in from build/hls_tanh/ reports
# (hls/common/test/run_hls.tcl, run 2026-11-21). tanh_lut also passed C/RTL co-simulation (XSIM) on the
# full tanh_test.cpp sweep, 986,695 calls.
CSYNTH = {
    "tanh_lut (this design)": {"latency": 4, "ii": 1, "lut": 318, "ff": 230, "dsp": 1, "bram18": 1,
                               "clock_ns": 3.489},
    "hls::tanh (CORDIC)": {"latency": 87, "ii": 1, "lut": 16680, "ff": 11535, "dsp": 8, "bram18": 0,
                           "clock_ns": 7.250},
}


def input_grid(rng: np.random.Generator) -> np.ndarray:
    """accum_t raw integers (2^-22): every multiple of 2^-14 in [-12, 12] plus 200k random values."""
    F = ACCUM.F
    dense = np.arange(-12 * 2 ** 14, 12 * 2 ** 14 + 1, dtype=np.int64) << (F - 14)
    rand = rng.integers(-12 << F, 12 << F, size=200_000, dtype=np.int64)
    return np.concatenate([dense, rand])


def rnn_preactivations(n: int, rng: np.random.Generator) -> np.ndarray | None:
    """Float pre-activations of the trained RNN on validation windows, n samples (None if unavailable)."""
    try:
        import export
        arrays = export.load_weights("rnn")
        splits, _ = data.load_splits()
    except (FileNotFoundError, OSError):
        return None
    W_in, W_rec, b, _, _ = (np.asarray(a, np.float64) for a in export.as_roles("rnn", arrays))
    U = splits["val"].X.astype(np.float64)
    x = np.zeros((U.shape[0], W_rec.shape[0]))
    pre = []
    for t in range(U.shape[1]):
        p = x @ W_rec.T + U[:, t] @ W_in.T + b
        pre.append(p.ravel())
        x = np.tanh(p)
    pre = np.concatenate(pre)
    return rng.choice(pre, size=min(n, pre.size), replace=False)


def evaluate(impl, x_raw: np.ndarray, pre_rnn: np.ndarray | None) -> dict:
    xf = fp.to_float(x_raw, ACCUM.F)
    y = fp.to_float(impl.eval_int(x_raw, ACCUM.F, STATE), STATE.F)
    err = y - np.tanh(xf)
    inner = np.abs(xf) <= 8
    pos = inner & (xf != 0)
    row = {
        "design": impl.label,
        "range": getattr(impl, "range", ""),
        "step": f"2^-{impl.step_log2}" if hasattr(impl, "step_log2") else "",
        "segments": getattr(impl, "segments", ""),
        "entries": getattr(impl, "entries", 0),
        "entry_bits": getattr(impl, "entry_bits", 0),
        "rom_bits": impl.rom_bits,
        "rom_bytes": math.ceil(impl.rom_bits / 8),
        "out_round": impl.out_q,
        "max_err": float(np.abs(err).max()),
        "max_err_lsb": float(np.abs(err).max() / LSB),
        "mean_err": float(np.abs(err[inner]).mean()),
        "bias": float(np.mean((np.abs(y) - np.abs(np.tanh(xf)))[pos])),
        "mean_err_rnn": "",
    }
    if pre_rnn is not None:
        p_raw = fp.from_float(pre_rnn, ACCUM)
        yp = fp.to_float(impl.eval_int(p_raw, ACCUM.F, STATE), STATE.F)
        row["mean_err_rnn"] = float(np.abs(yp - np.tanh(pre_rnn)).mean())
    return row


def candidates() -> list:
    out = [fp.TanhExact("RND"), fp.TanhExact("TRN"), fp.TanhPLAN()]
    for R in RANGES:
        for k in STEP_LOG2:
            for e in ENTRY_F:
                out.append(fp.TanhLUT(step_log2=k, range=R, entry_F=e, x_F=20))
    rec = fp.TANH_RECOMMENDED
    out += [replace(rec, out_q="TRN")] + [replace(rec, x_F=xf) for xf in (16, 18, 22)]
    return out


# ---------------------------------------------------------------- report


def _fmt(v, digits=2):
    if v == "" or v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{digits}e}"
    return str(v)


def write_markdown(rows: list[dict], path: Path, rnn_available: bool) -> None:
    rec = fp.TANH_RECOMMENDED
    by = {(r["design"], r["out_round"]): r for r in rows}
    lines = [
        "# tanh approximation study (task 2.1)",
        "",
        "Generated by `python python/tanh_study.py`; all numbers below are from the bit-accurate Python",
        "model (fixedpoint.py), which matches the C++ `tanh_lut()` bit for bit (hls/common/test/tanh_test.cpp).",
        f"Input: accum_t `{ACCUM}`. Output: state_t `{STATE}`, LSB = 2^-14 = {LSB:.3g}.",
        f"Grid: every multiple of 2^-14 in [-12, 12] plus 200k random accum_t values (seed {SEED}).",
        "`mean_err_rnn` weights the error by the trained RNN's float pre-activations on validation"
        + ("." if rnn_available else " (not available in this run)."),
        "",
        "## Max error (in state LSBs) vs. range R and step h, 17-bit entries (entry_F = 16), xF = 20, RND output",
        "",
        "| R \\ h | " + " | ".join(f"2^-{k}" for k in STEP_LOG2) + " |",
        "|---|" + "---|" * len(STEP_LOG2),
    ]
    for R in RANGES:
        cells = []
        for k in STEP_LOG2:
            r = by[(fp.TanhLUT(k, R, 16, 20).label, "RND")]
            cells.append(f"{r['max_err_lsb']:.2f} ({r['entries']})")
        lines.append(f"| {R:g} | " + " | ".join(cells) + " |")
    lines += ["", "Cell: max error in LSBs (table entries). Saturating at R costs 1 - tanh(R): "
              + ", ".join(f"R={R:g}: {1 - math.tanh(R):.2g}" for R in RANGES) + ".", ""]

    lines += ["## Entry width at R = 8, xF = 20", "",
              "| step | entry bits | entries | ROM bytes | max err | max err (LSB) | mean err | bias | mean err (RNN) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for k in (5, 6, 7):
        for e in ENTRY_F:
            r = by[(fp.TanhLUT(k, 8.0, e, 20).label, "RND")]
            lines.append(f"| 2^-{k} | {r['entry_bits']} | {r['entries']} | {r['rom_bytes']} | "
                         f"{_fmt(r['max_err'])} | {r['max_err_lsb']:.2f} | {_fmt(r['mean_err'])} | "
                         f"{_fmt(r['bias'])} | {_fmt(r['mean_err_rnn'])} |")

    lines += ["", "## Selected designs", "",
              "| design | output rounding | ROM bytes | max err | max err (LSB) | mean err | bias | mean err (RNN) |",
              "|---|---|---|---|---|---|---|---|"]
    picks = [
        (fp.TanhExact("RND").label, "RND"), (fp.TanhExact("TRN").label, "TRN"),
        (fp.TanhPLAN().label, "RND"),
        (fp.TanhLUT(5, 4.0, 14, 20).label, "RND"),  # closest to the PR #5 stub (256 entries over [-4,4])
        (fp.TanhLUT(5, 8.0, 16, 20).label, "RND"),
        (replace(rec, x_F=16).label, "RND"), (replace(rec, x_F=18).label, "RND"),
        (rec.label, "RND"), (rec.label, "TRN"), (replace(rec, x_F=22).label, "RND"),
        (fp.TanhLUT(7, 8.0, 16, 20).label, "RND"),
    ]
    for key in picks:
        r = by[key]
        lines.append(f"| {r['design']} | {r['out_round']} | {r['rom_bytes']} | {_fmt(r['max_err'])} | "
                     f"{r['max_err_lsb']:.2f} | {_fmt(r['mean_err'])} | {_fmt(r['bias'])} | "
                     f"{_fmt(r['mean_err_rnn'])} |")
    lines.append("")

    lines += ["## Hardware cost (estimates)", "",
              "ROM: one table per tanh instance, read twice per evaluation (T[idx], T[idx+1]; a dual-port ROM).",
              "A 1K x 18 BRAM18 holds any table here with <= 1,024 entries of <= 18 bits.", ""]
    if any(CSYNTH.values()):
        lines += ["Vitis HLS 2026.1 csynth **estimates** (xck26-sfvc784-2LV-c, 100 MHz target, one instance,",
                  "accum_t in, state_t out; hls/common/test/run_hls.tcl):", "",
                  "| implementation | latency (cycles) | II | LUT | FF | DSP | BRAM18 | est. clock (ns) |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, c in CSYNTH.items():
            if c:
                lines.append(f"| {name} | {c['latency']} | {c['ii']} | {c['lut']} | {c['ff']} | {c['dsp']} | "
                             f"{c['bram18']} | {c['clock_ns']} |")
        lines += ["", "tanh_lut passed C simulation and C/RTL co-simulation (XSIM) of the full unit test "
                  "(986,695 calls, bit-exact with the Python model). hls::tanh's accuracy was not measured here;",
                  "at about 50x the LUTs per instance it is not competitive when 64 tanh evaluations are needed per step.",
                  ""]
    else:
        lines += ["csynth numbers: not yet run.", ""]

    lines += ["## Recommendation", "",
              f"**{rec.label}**: odd-symmetric table over [0, {rec.range:g}) with step h = 2^-{rec.step_log2} "
              f"({rec.segments} segments, {rec.entries} entries x {rec.entry_bits} bits = "
              f"{math.ceil(rec.rom_bits / 8)} bytes), |x| truncated to {rec.x_F} fraction bits, linear",
              "interpolation computed exactly, one rounding (AP_RND, half up on the magnitude) to the state",
              "format, |y| = 1 for |x| >= R, sign restored (exactly odd: tanh_lut(-x) = -tanh_lut(x)).",
              "",
              "Why this one:",
              "",
              "- Range: the error floor of saturating at R is 1 - tanh(R). R = 4 (the PR #5 stub's range) costs",
              "  6.7e-4 = 11 LSB no matter how fine the table; R = 8 costs 2.3e-7. R = 8 is a power of two, so",
              "  the saturation test is a check of the upper bits of |x|. The trained RNN has pre-activations",
              "  beyond 4 often enough to matter (see results/numerics/quant_rnn.md).",
              "- Step: at R = 8, h = 2^-5 leaves 2.2 LSB max error (interpolation error h^2/8 * max|tanh''|).",
              "  h = 2^-6 brings it under 1 LSB (0.94), close to the 0.5 LSB floor of perfect rounding; h = 2^-7",
              "  buys only 0.27 LSB for double the ROM.",
              "  R = 6 reaches the same 0.94 LSB with 385 entries; R = 8 is kept for the power-of-two test, and",
              "  both fit one BRAM18.",
              "- Entries: 17 bits (16 fraction bits) is the knee; 15-bit entries add 0.33 LSB, 19-bit save 0.05.",
              "- |x| precision: truncating |x| to 16 fraction bits adds 0.16 LSB; 20 bits matches keeping all 22",
              "  (interpolation multiplier 14 x 11 bits, one DSP or a small LUT multiplier).",
              "- Output rounding: AP_RND instead of truncation halves the max error and removes a -0.42 LSB",
              "  systematic shrink of |tanh| (TRN row), which would otherwise feed back through the recurrence.",
              "- PLAN (no ROM) has 0.038 max error (~620 LSB): too coarse for a 16-bit state.",
              "- The ROM (513 x 17 bits) fits one BRAM18 (1K x 18) per tanh instance, or LUTROM. The number of",
              "  instances depends on how far the reservoir kernel unrolls the neuron loop (64 tanh per step).",
              ""]
    path.write_text("\n".join(lines))


# ---------------------------------------------------------------- C headers


def write_table_header(path: Path) -> None:
    rec = fp.TANH_RECOMMENDED
    tab = rec.table()
    body = ",\n".join("    " + ", ".join(f"{int(v)}" for v in tab[i:i + 12]) for i in range(0, len(tab), 12))
    path.write_text(f"""// GENERATED by python/tanh_study.py --write-header. Do not edit by hand.
// tanh ROM for tanh_lut() in refit_common.h (spec section 5; design: fixedpoint.TANH_RECOMMENDED).
// tanh_lut_rom[i] = round(tanh(i * 2^-{rec.step_log2}) * 2^{rec.entry_F}), i = 0..{rec.segments}, unsigned {rec.entry_bits}-bit.

#ifndef REFIT_TANH_TABLE_H
#define REFIT_TANH_TABLE_H

#include <ap_int.h>

#define TANH_LUT_STEP_LOG2 {rec.step_log2}   // step h = 2^-{rec.step_log2}
#define TANH_LUT_SEGMENTS {rec.segments}   // table covers |x| in [0, {rec.range:g})
#define TANH_LUT_ENTRY_F {rec.entry_F}     // entry fraction bits
#define TANH_LUT_X_F {rec.x_F}         // |x| is truncated to this many fraction bits
#define TANH_LUT_ENTRY_BITS {rec.entry_bits}  // = TANH_LUT_ENTRY_F + 1 (1.0 must fit)
#define TANH_LUT_INDEX_BITS {rec.segments.bit_length()}  // holds 0..TANH_LUT_SEGMENTS

static const ap_uint<{rec.entry_bits}> tanh_lut_rom[TANH_LUT_SEGMENTS + 1] = {{
{body}
}};

#endif  // REFIT_TANH_TABLE_H
""")


def write_vectors_header(path: Path, rng: np.random.Generator) -> None:
    rec = fp.TANH_RECOMMENDED
    F = ACCUM.F
    h = 1 << (F - rec.step_log2)
    R = int(rec.range) << F
    special = [0, 1, -1, h - 1, h, h + 1, h // 2, R - 1, R, R + 1, -R + 1, -R, -R - 1,
               ACCUM.lo, ACCUM.hi, (1 << F), -(1 << F), 3 * h + h // 2, -(3 * h + h // 2)]
    rand = rng.integers(-(10 << F), 10 << F, size=237, dtype=np.int64).tolist()
    xs = np.array(special + rand, dtype=np.int64)
    ys = rec.eval_int(xs, F, STATE)
    pairs = ",\n".join(f"    {{{int(x)}, {int(y)}}}" for x, y in zip(xs, ys))
    path.write_text(f"""// GENERATED by python/tanh_study.py --write-header. Do not edit by hand.
// Bit-exact check vectors for tanh_lut(): {{accum_t raw (LSB 2^-{F}), state_t raw (LSB 2^-{STATE.F})}},
// computed by the Python model fixedpoint.TANH_RECOMMENDED. Seed {SEED}.

#ifndef REFIT_TANH_VECTORS_H
#define REFIT_TANH_VECTORS_H

static const int TANH_VEC_X_F = {F};
static const int TANH_VEC_Y_F = {STATE.F};
static const int TANH_VEC_N = {len(xs)};
static const long long tanh_vectors[{len(xs)}][2] = {{
{pairs}
}};

#endif  // REFIT_TANH_VECTORS_H
""")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-header", action="store_true", help="also generate the C table and test vectors")
    ap.add_argument("--no-rnn", action="store_true", help="skip the RNN-weighted error column")
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    x_raw = input_grid(rng)
    pre = None if args.no_rnn else rnn_preactivations(1_000_000, rng)
    rows = [evaluate(c, x_raw, pre) for c in candidates()]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "tanh_study.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_markdown(rows, OUT_DIR / "tanh_study.md", pre is not None)
    (OUT_DIR / "tanh_study.json").write_text(json.dumps({
        "seed": SEED, "accum": str(ACCUM), "state": str(STATE),
        "recommended": {k: getattr(fp.TANH_RECOMMENDED, k) for k in ("step_log2", "range", "entry_F", "x_F", "out_q")},
        "rnn_weighted": pre is not None, "csynth": CSYNTH,
    }, indent=2))
    print(f"wrote {len(rows)} rows to {(OUT_DIR / 'tanh_study.csv').relative_to(data.REPO_ROOT)} and tanh_study.md")
    if args.write_header:
        write_table_header(HLS_COMMON / "tanh_table.h")
        (HLS_COMMON / "test").mkdir(exist_ok=True)
        write_vectors_header(HLS_COMMON / "test" / "tanh_vectors.h", np.random.default_rng(SEED))
        print("wrote hls/common/tanh_table.h and hls/common/test/tanh_vectors.h")


if __name__ == "__main__":
    main()
