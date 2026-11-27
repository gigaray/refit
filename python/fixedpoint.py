"""Bit-accurate fixed-point model of the ReFIT recurrence and readout (plan tasks 2.1 and 2.2).

Emulates the `ap_fixed` arithmetic the HLS kernels use, with integers:

- `Fmt`: an `ap_fixed<W, I, Q, O>` type. Values are int64 arrays counting LSBs of 2^-F (F = W - I).
  `from_float` and `requant` apply the quantization mode first and then the overflow mode, which is
  how `ap_fixed` converts (all seven quantization modes; AP_WRAP and AP_SAT).
- tanh implementations: `TanhLUT` (odd-symmetric table + linear interpolation, the same integer
  algorithm as `tanh_lut()` in hls/common/refit_common.h), `TanhPLAN` (shift-and-add piecewise
  linear) and `TanhExact` (float tanh rounded to the state format; the best any 2-entry design can do).
- `run_fixed`: the full window x[t] = tanh(W_rec x[t-1] + W_in u[t] + b), z = W_out x[T] + b_out,
  following the C semantics of hls/top/esn_top.cpp: `accum_t acc = b[i]; acc += W[i][j] * x[j]`
  (each product is exact, each `+=` quantizes to the accumulator type), recurrent terms first, then
  input terms, then `tanh_lut(acc)`, then `logit_t(acc)` for the readout.
  Leaky ESN (leak rate a = 2^-k, k > 0): x[t] = (1 - a) x[t-1] + a tanh(...), computed as
  `x += q((y - x) >> k)` with y = tanh_lut(acc) and q = `Config.blend_q` (AP_RND in hardware). k = 0
  (a = 1) is the plain update, bit for bit.

The sweep that uses this model is `python python/fixedpoint.py --model rnn` (see `main`).
`--model` takes a model id (export.model_kind): rnn, esn or a variant such as esn/a1-32; outputs are
quant_<name>.* with name = esn_a1-32 for esn/a1-32.
`--artifacts <dir>` reads <dir>/<model>/weights.npz instead of artifacts/ and writes to
<dir>/../results/numerics/ (results/numerics/ for the repo's artifacts/).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

QUANT_MODES = ("TRN", "TRN_ZERO", "RND", "RND_ZERO", "RND_INF", "RND_MIN_INF", "RND_CONV")
OVERFLOW_MODES = ("WRAP", "SAT")


# ---------------------------------------------------------------- ap_fixed emulation


@dataclass(frozen=True)
class Fmt:
    """ap_fixed<W, I, AP_<q>, AP_<o>> (or ap_ufixed with signed=False)."""

    W: int
    I: int
    q: str = "TRN"
    o: str = "WRAP"
    signed: bool = True

    def __post_init__(self):
        if self.q not in QUANT_MODES or self.o not in OVERFLOW_MODES:
            raise ValueError(f"bad mode {self.q}/{self.o}")
        if self.W < 1 or self.W > 62:
            raise ValueError("W must be in 1..62 for int64 emulation")

    @property
    def F(self) -> int:
        return self.W - self.I

    @property
    def lo(self) -> int:
        return -(1 << (self.W - 1)) if self.signed else 0

    @property
    def hi(self) -> int:
        return (1 << (self.W - 1)) - 1 if self.signed else (1 << self.W) - 1

    @property
    def lsb(self) -> float:
        return 2.0 ** -self.F

    @property
    def max_value(self) -> float:
        return self.hi * self.lsb

    def __str__(self) -> str:
        name = "ap_fixed" if self.signed else "ap_ufixed"
        args = [str(self.W), str(self.I)]
        if self.q != "TRN" or self.o != "WRAP":
            args.append(f"AP_{self.q}")
        if self.o != "WRAP":
            args.append(f"AP_{self.o}")
        return f"{name}<{','.join(args)}>"


def _round_bits(fl, r, half, tie_ref_neg, q):
    """Increment (0/1) that turns floor value `fl` into the rounded value for mode q.

    `r` is the discarded remainder (0 <= r < 2*half), `tie_ref_neg` is True where the exact value is
    negative.
    """
    if q == "TRN":
        return np.zeros_like(fl)
    if q == "TRN_ZERO":
        return (tie_ref_neg & (r != 0)).astype(np.int64)
    if q == "RND":
        return (r >= half).astype(np.int64)
    if q == "RND_ZERO":
        return ((r > half) | ((r == half) & tie_ref_neg)).astype(np.int64)
    if q == "RND_INF":
        return ((r > half) | ((r == half) & ~tie_ref_neg)).astype(np.int64)
    if q == "RND_MIN_INF":
        return (r > half).astype(np.int64)
    if q == "RND_CONV":
        return ((r > half) | ((r == half) & ((fl & 1) == 1))).astype(np.int64)
    raise ValueError(q)


def round_shift(v, s: int, q: str = "TRN") -> np.ndarray:
    """Divide integer v by 2^s with quantization mode q (s <= 0 is an exact left shift)."""
    v = np.asarray(v, dtype=np.int64)
    if s <= 0:
        return v << (-s)
    fl = v >> s
    r = v & ((1 << s) - 1)
    return fl + _round_bits(fl, r, 1 << (s - 1), v < 0, q)


def overflow(v, fmt: Fmt) -> np.ndarray:
    v = np.asarray(v, dtype=np.int64)
    if fmt.o == "SAT":
        return np.clip(v, fmt.lo, fmt.hi)
    mask = (1 << fmt.W) - 1
    return ((v - fmt.lo) & mask) + fmt.lo


def out_of_range(v, fmt: Fmt) -> np.ndarray:
    return (v < fmt.lo) | (v > fmt.hi)


def requant(v, from_F: int, fmt: Fmt) -> np.ndarray:
    """Convert integers at 2^-from_F to fmt (quantize, then overflow), like an ap_fixed assignment."""
    return overflow(round_shift(v, from_F - fmt.F, fmt.q), fmt)


def from_float(x, fmt: Fmt) -> np.ndarray:
    """ap_fixed constructor from double: exact value, quantize with fmt.q, then overflow with fmt.o."""
    s = np.ldexp(np.asarray(x, dtype=np.float64), fmt.F)
    s = np.clip(s, -(2.0 ** 61), 2.0 ** 61)
    fl = np.floor(s)
    r = s - fl  # exact
    fl_i = fl.astype(np.int64)
    v = fl_i + _round_bits(fl_i, r, 0.5, s < 0, fmt.q)
    return overflow(v, fmt)


def to_float(v, F: int) -> np.ndarray:
    return np.ldexp(np.asarray(v, dtype=np.float64), -F)


# ---------------------------------------------------------------- tanh implementations


@dataclass(frozen=True)
class TanhLUT:
    """Odd-symmetric tanh table with linear interpolation (the algorithm in refit_common.h).

    For a = |x| truncated to `x_F` fraction bits: if a >= range, |y| = 1; otherwise
    idx = floor(a / h), f = a - idx*h, |y| = T[idx] + (f/h) * (T[idx+1] - T[idx]) computed exactly,
    then rounded (mode `out_q`) to the state format's fraction bits; y = -|y| for x < 0.
    T[i] = round(tanh(i*h) * 2^entry_F) are unsigned, entry_F + 1 bits wide (1.0 must fit), and
    there are range/h + 1 of them. h = 2^-step_log2.
    """

    step_log2: int = 6
    range: float = 8.0
    entry_F: int = 16
    x_F: int = 20
    out_q: str = "RND"

    def __post_init__(self):
        if self.x_F < self.step_log2:
            raise ValueError("x_F must be >= step_log2")
        n = self.range * (1 << self.step_log2)
        if n != int(n) or n < 1:
            raise ValueError("range must be a positive multiple of the step")

    @property
    def step(self) -> float:
        return 2.0 ** -self.step_log2

    @property
    def segments(self) -> int:
        return int(self.range * (1 << self.step_log2))

    @property
    def entries(self) -> int:
        return self.segments + 1

    @property
    def entry_bits(self) -> int:
        return self.entry_F + 1

    @property
    def rom_bits(self) -> int:
        return self.entries * self.entry_bits

    @property
    def label(self) -> str:
        return f"lut R={self.range:g} h=2^-{self.step_log2} E={self.entry_bits}b xF={self.x_F}"

    def table(self) -> np.ndarray:
        xs = np.arange(self.entries, dtype=np.float64) * self.step
        return from_float(np.tanh(xs), Fmt(self.entry_F + 2, 2, "RND", "SAT", signed=False))

    def eval_int(self, x, x_F_in: int, out: Fmt) -> np.ndarray:
        x = np.asarray(x, dtype=np.int64)
        neg = x < 0
        a = round_shift(np.abs(x), x_F_in - self.x_F, "TRN")  # |x| at 2^-x_F, truncated
        fb = self.x_F - self.step_log2
        sat = a >= (self.segments << fb)
        idx = np.minimum(a >> fb, self.segments - 1)
        f = np.where(sat, 0, a & ((1 << fb) - 1))
        tab = self.table()
        t0, t1 = tab[idx], tab[idx + 1]
        y = (t0 << fb) + f * (t1 - t0)  # at 2^-(entry_F + fb), exact
        mag = round_shift(y, self.entry_F + fb - out.F, self.out_q)
        mag = np.where(sat, 1 << out.F, mag)
        return overflow(np.where(neg, -mag, mag), out)


@dataclass(frozen=True)
class TanhPLAN:
    """PLAN piecewise-linear sigmoid (Amin et al. 1997) mapped to tanh(x) = 2*sigmoid(2x) - 1.

    Power-of-two slopes (shift-and-add, no ROM, no multiplier):
      |x| < 0.5: |x|;  0.5 <= |x| < 1.1875: |x|/2 + 0.25;  1.1875 <= |x| < 2.5: |x|/8 + 0.6875;  else 1.
    """

    out_q: str = "RND"
    rom_bits: int = 0
    label: str = "pwl PLAN (shift-add)"

    @staticmethod
    def eval_float(x):
        a = np.abs(x)
        y = np.where(a < 0.5, a,
            np.where(a < 1.1875, a / 2 + 0.25,
            np.where(a < 2.5, a / 8 + 0.6875, 1.0)))
        return np.sign(x) * y

    def eval_int(self, x, x_F_in: int, out: Fmt) -> np.ndarray:
        y = self.eval_float(to_float(x, x_F_in))
        mag = from_float(np.abs(y), Fmt(out.W + 1, out.I + 1, self.out_q, "SAT"))
        return overflow(np.where(y < 0, -mag, mag), out)


@dataclass(frozen=True)
class TanhExact:
    """Float tanh, rounded once to the state format (reference for the LUT designs; not hardware)."""

    out_q: str = "RND"
    rom_bits: int = 0
    label: str = "exact tanh, rounded"

    def eval_int(self, x, x_F_in: int, out: Fmt) -> np.ndarray:
        y = np.tanh(to_float(x, x_F_in))
        return from_float(y, replace(out, q=self.out_q))


# The design chosen by the 2.1 study (results/numerics/tanh_study.md); refit_common.h implements it.
TANH_RECOMMENDED = TanhLUT(step_log2=6, range=8.0, entry_F=16, x_F=20, out_q="RND")


# ---------------------------------------------------------------- window model


@dataclass(frozen=True)
class Config:
    """Formats for one fixed-point candidate. Defaults are the PR #5 types (hls/common/refit_common.h)."""

    name: str
    input: Fmt = Fmt(16, 5, "TRN_ZERO", "SAT")  # host C cast of the normalized float (round toward 0)
    weight: Fmt = Fmt(16, 2)   # W_in and W_rec / W_res
    bias: Fmt = Fmt(16, 2)     # b / b_res
    w_out: Fmt = Fmt(16, 2)
    b_out: Fmt = Fmt(16, 2)
    accum: Fmt = Fmt(32, 10)
    state: Fmt = Fmt(16, 2)
    logit: Fmt = Fmt(32, 10)
    tanh: object = field(default=TANH_RECOMMENDED)
    blend_q: str = "RND"       # leaky blend x += q((y - x) >> k); unused when the leak rate is 1

    def describe(self) -> dict:
        return {
            "input": str(self.input), "weight": str(self.weight), "bias": str(self.bias),
            "w_out": str(self.w_out), "b_out": str(self.b_out), "accum": str(self.accum),
            "state": str(self.state), "logit": str(self.logit), "tanh": self.tanh.label,
            "blend": f"x += AP_{self.blend_q}((y - x) >> k) for leak 2^-k",
        }


LEAK_SHIFT_MAX = 14  # = state_t fraction bits; a larger shift would round every update to zero


def leak_shift(leak: float) -> int:
    """k with leak == 2^-k (0 <= k <= LEAK_SHIFT_MAX). The hardware blend is a shift, so other leak rates
    are refused (spec section 2)."""
    leak = float(leak)
    if not 0.0 < leak <= 1.0:
        raise ValueError(f"leak rate must be in (0, 1], got {leak}")
    m, e = math.frexp(leak)  # leak = m * 2^e, m in [0.5, 1)
    k = 1 - e
    if m != 0.5 or k > LEAK_SHIFT_MAX:
        raise ValueError(f"leak rate {leak} is not 2^-k with 0 <= k <= {LEAK_SHIFT_MAX} "
                         "(the hardware leak is a right shift)")
    return k


def _mac(groups, bias_int, bias_F: int, acc: Fmt):
    """C semantics of `accum_t a = bias; for each group, for j: a += W[i][j] * x[j];`.

    groups: list of (W_int [M][n], W_F, X_int [N][n], X_F). Returns (acc_int [N][M], n_overflow).
    Exact accumulation (product fraction bits <= accumulator's) and translation-invariant rounding
    (TRN, RND) make the result order-independent; with AP_WRAP it stays order-independent even through
    intermediate overflow, and with AP_SAT it is order-independent when |bias| + sum |term| fits. Other
    cases run the sequential loop.
    """
    b = requant(bias_int, bias_F, acc)
    N = groups[0][2].shape[0]
    total = np.broadcast_to(b, (N, b.shape[0])).astype(np.int64)
    bound = np.abs(total)
    order_free = True
    for W, wF, X, xF in groups:
        if float(np.abs(W).max(initial=0)) * float(np.abs(X).max(initial=0)) * (W.shape[1] + 1) >= 2.0 ** 62:
            raise ValueError("operands too wide for int64 emulation (keep W_weight + W_x <= ~56 bits)")
        s = wF + xF - acc.F
        if s <= 0:
            Wf, Xf = W.astype(np.float64), X.astype(np.float64)
            lim = float(np.abs(Wf).max(initial=0) * np.abs(Xf).max(initial=0) * W.shape[1])
            if lim < 2.0 ** 52:  # float64 matmul is exact here
                total = total + ((Xf @ Wf.T).astype(np.int64) << -s)
                bound = bound + ((np.abs(Xf) @ np.abs(Wf).T).astype(np.int64) << -s)
                continue
        if acc.q not in ("TRN", "RND") and s > 0:
            order_free = False
            break
        q = round_shift(X[:, None, :] * W[None, :, :], s, acc.q)
        total = total + q.sum(-1)
        bound = bound + np.abs(q).sum(-1)
    if order_free and acc.o == "WRAP":
        return overflow(total, acc), int(out_of_range(total, acc).sum())
    if order_free and not out_of_range(bound, acc).any():
        return total, 0
    # sequential reference path
    a = np.broadcast_to(b, (N, b.shape[0])).astype(np.int64)
    n_ovf = 0
    for W, wF, X, xF in groups:
        pF = wF + xF
        for j in range(W.shape[1]):
            p = X[:, j:j + 1] * W[None, :, j]
            if pF >= acc.F:
                v = (a << (pF - acc.F)) + p
                r = round_shift(v, pF - acc.F, acc.q)
            else:
                r = a + (p << (acc.F - pF))
            n_ovf += int(out_of_range(r, acc).sum())
            a = overflow(r, acc)
    return a, n_ovf


def quantize_model(roles, cfg: Config) -> tuple[dict, dict]:
    """float arrays (W_in, W_rec, b, W_out, b_out) -> integer arrays, plus saturation counts."""
    W_in, W_rec, b, W_out, b_out = (np.asarray(a, dtype=np.float64) for a in roles)
    q = {
        "W_in": from_float(W_in, cfg.weight), "W_rec": from_float(W_rec, cfg.weight),
        "b": from_float(b, cfg.bias), "W_out": from_float(W_out, cfg.w_out),
        "b_out": from_float(b_out, cfg.b_out),
    }
    fmts = {"W_in": cfg.weight, "W_rec": cfg.weight, "b": cfg.bias, "W_out": cfg.w_out, "b_out": cfg.b_out}
    floats = {"W_in": W_in, "W_rec": W_rec, "b": b, "W_out": W_out, "b_out": b_out}
    clipped = {k: int(np.sum((floats[k] > fmts[k].max_value) | (floats[k] < fmts[k].lo * fmts[k].lsb)))
               for k in q}
    return q, clipped


def run_fixed(roles, U, cfg: Config, chunk: int = 256, raw: bool = False, leak: float = 1.0) -> dict:
    """Fixed-point inference on U [N][T][N_in] (normalized float). Returns float views of x[1], x[T],
    z, the predicted classes, and range / overflow statistics. With raw=True also returns the integer
    values (LSB counts) under "int": u, x_1, x_T, z. leak = 2^-k selects the leaky update."""
    k = leak_shift(leak)
    qw, clipped = quantize_model(roles, cfg)
    wF, bF, oF, obF = cfg.weight.F, cfg.bias.F, cfg.w_out.F, cfg.b_out.F
    sF, aF = cfg.state.F, cfg.accum.F
    U = np.asarray(U, dtype=np.float32).astype(np.float64)
    u_raw = np.abs(U) > cfg.input.max_value
    stats = {"input_clipped": int(u_raw.sum()), "weights_clipped": clipped, "acc_overflow": 0,
             "state_overflow": 0, "logit_overflow": 0, "max_abs_preact": 0.0, "max_abs_logit": 0.0,
             "preact_ge_4": 0, "preact_ge_8": 0, "n_preact": 0}
    xs, zs, cs, x1s, us = [], [], [], [], []
    for lo in range(0, U.shape[0], chunk):
        Ui = from_float(U[lo:lo + chunk], cfg.input)
        if raw:
            us.append(Ui)
        n = Ui.shape[0]
        x = np.zeros((n, qw["W_rec"].shape[0]), dtype=np.int64)
        for t in range(Ui.shape[1]):
            acc, ovf = _mac([(qw["W_rec"], wF, x, sF), (qw["W_in"], wF, Ui[:, t], cfg.input.F)],
                            qw["b"], bF, cfg.accum)
            stats["acc_overflow"] += ovf
            a = np.abs(acc)
            stats["max_abs_preact"] = max(stats["max_abs_preact"], float(a.max()) * cfg.accum.lsb)
            stats["preact_ge_4"] += int((a >= (4 << aF)).sum())
            stats["preact_ge_8"] += int((a >= (8 << aF)).sum())
            stats["n_preact"] += a.size
            y = cfg.tanh.eval_int(acc, aF, replace(cfg.state, o="SAT", W=cfg.state.W + 2, I=cfg.state.I + 2))
            stats["state_overflow"] += int(out_of_range(y, cfg.state).sum())
            y = overflow(y, cfg.state)
            if k:
                xn = x + round_shift(y - x, k, cfg.blend_q)  # exact difference, one rounding
                stats["state_overflow"] += int(out_of_range(xn, cfg.state).sum())
                x = overflow(xn, cfg.state)
            else:
                x = y
            if t == 0:
                x1s.append(x)
        zacc, ovf = _mac([(qw["W_out"], oF, x, sF)], qw["b_out"], obF, cfg.accum)
        stats["acc_overflow"] += ovf
        z_exact = round_shift(zacc, aF - cfg.logit.F, cfg.logit.q)
        stats["logit_overflow"] += int(out_of_range(z_exact, cfg.logit).sum())
        z = overflow(z_exact, cfg.logit)
        stats["max_abs_logit"] = max(stats["max_abs_logit"], float(np.abs(z).max()) * cfg.logit.lsb)
        xs.append(x)
        zs.append(z)
        cs.append(np.argmax(z, axis=1))  # first maximum wins, as in the HLS argmax
    x1, xT, z = np.concatenate(x1s), np.concatenate(xs), np.concatenate(zs)
    out = {"x_1": to_float(x1, sF), "x_T": to_float(xT, sF), "z": to_float(z, cfg.logit.F),
           "pred": np.concatenate(cs), "stats": stats}
    if raw:
        out["int"] = {"u": np.concatenate(us), "x_1": x1, "x_T": xT, "z": z}
    return out


def run_float(roles, U, leak: float = 1.0) -> dict:
    """Float64 reference (same math as metrics.forward_batch) with range statistics."""
    W_in, W_rec, b, W_out, b_out = (np.asarray(a, dtype=np.float64) for a in roles)
    U = np.asarray(U, dtype=np.float64)
    x = np.zeros((U.shape[0], W_rec.shape[0]))
    max_pre, max_bound, ge4, ge8, npre = 0.0, 0.0, 0, 0, 0
    for t in range(U.shape[1]):
        pre = x @ W_rec.T + U[:, t] @ W_in.T + b
        bound = np.abs(x) @ np.abs(W_rec).T + np.abs(U[:, t]) @ np.abs(W_in).T + np.abs(b)
        a = np.abs(pre)
        max_pre, max_bound = max(max_pre, float(a.max())), max(max_bound, float(bound.max()))
        ge4 += int((a >= 4).sum())
        ge8 += int((a >= 8).sum())
        npre += a.size
        x = np.tanh(pre) if leak == 1.0 else (1 - leak) * x + leak * np.tanh(pre)
    z = x @ W_out.T + b_out
    return {"x_T": x, "z": z, "pred": np.argmax(z, axis=1),
            "stats": {"max_abs_u": float(np.abs(U).max()), "max_abs_preact": max_pre,
                      "max_partial_sum_bound": max_bound, "preact_ge_4": ge4 / npre,
                      "preact_ge_8": ge8 / npre, "max_abs_logit": float(np.abs(z).max())}}


# The formats the hardware actually uses: the hls/common/refit_common.h typedefs, with the spec
# section 5 conversion rules (weights AP_RND/AP_SAT at export, host inputs lrintf = AP_RND_CONV + clamp)
# and the tanh_lut in refit_common.h. export.py builds weights_fixed.h and golden/fixed/ from this, so
# HLS C simulation must match it bit for bit. Change it only together with refit_common.h.
HW_CONFIG = Config(
    name="hw (refit_common.h)",
    input=Fmt(16, 5, "RND_CONV", "SAT"),
    weight=Fmt(16, 2, "RND", "SAT"), bias=Fmt(16, 2, "RND", "SAT"),
    w_out=Fmt(20, 6, "RND", "SAT"), b_out=Fmt(20, 6, "RND", "SAT"),  # readout_weight_t / readout_bias_t
    accum=Fmt(32, 10), state=Fmt(16, 2), logit=Fmt(32, 10), tanh=TANH_RECOMMENDED,
)


def int_bits_for(max_abs: float) -> int:
    """Smallest I (sign included) with max_abs < 2^(I-1)."""
    return max(1, math.floor(math.log2(max_abs)) + 2) if max_abs > 0 else 1


# ---------------------------------------------------------------- sweep (task 2.2)

SEED = 2201  # nothing here is random; recorded for the outputs' provenance
OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "numerics"
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"  # same as data.ARTIFACTS_DIR


def out_dir_for(artifacts: Path) -> Path:
    """results/numerics next to an artifacts dir (OUT_DIR for the repo's artifacts/)."""
    return Path(artifacts).resolve().parent / "results" / "numerics"


def _display(path: Path) -> str:
    path, repo = Path(path).resolve(), Path(__file__).resolve().parents[1]
    try:
        return path.relative_to(repo).as_posix()
    except ValueError:
        return path.as_posix()
GOLDEN_N = 64  # spec section 4: golden set = first 64 test windows
PR5_LUT = TanhLUT(step_log2=5, range=4.0, entry_F=14, x_F=20, out_q="TRN")  # ~ the PR #5 stub: 256 pts on [-4,4]


def recommended_config(ranges: dict, name: str = "rec") -> Config:
    """The proposed spec section 5 formats, with integer bits sized from the model's measured ranges.

    16-bit weights / biases / state, 16-bit input, AP_RND on every float -> fixed conversion (done once
    at export or on the host, so it costs no hardware), host rounds to nearest (lrintf) and clamps;
    accumulator and logit keep PR #5's ap_fixed<32,10> with AP_TRN / AP_WRAP (no rounding or
    saturation logic in the MAC loop) while the measured ranges leave >= 4x headroom.
    """
    def wfmt(m, W=16):
        return Fmt(W, max(2, int_bits_for(m)), "RND", "SAT")

    w = max(ranges["W_in"], ranges["W_rec"])
    acc_I = max(10, int_bits_for(4 * max(ranges["partial_sum_bound"], ranges["logit"])))
    return Config(
        name=name,
        input=Fmt(16, max(5, int_bits_for(ranges["u"])), "RND_CONV", "SAT"),
        weight=wfmt(w), bias=wfmt(ranges["b"]), w_out=wfmt(ranges["W_out"]), b_out=wfmt(ranges["b_out"]),
        accum=Fmt(32, acc_I), state=Fmt(16, 2), logit=Fmt(32, acc_I), tanh=TANH_RECOMMENDED,
    )


def candidate_configs(ranges: dict) -> list[Config]:
    rec = recommended_config(ranges)
    pr5 = Config("pr5", tanh=PR5_LUT)

    def weights(cfg, **kw):
        return {k: replace(getattr(cfg, k), **kw) for k in ("weight", "bias", "w_out", "b_out")}

    c = [
        pr5,
        replace(pr5, name="pr5 + exact tanh", tanh=TanhExact("RND")),
        replace(pr5, name="pr5 + rec tanh", tanh=TANH_RECOMMENDED),
        rec,
        replace(rec, name="rec + exact tanh", tanh=TanhExact("RND")),
        # conversions: what rounding buys
        replace(rec, name="rec, host C cast (TRN_ZERO)", input=replace(rec.input, q="TRN_ZERO")),
        replace(rec, name="rec, weights AP_TRN", **weights(rec, q="TRN")),
        # tanh variants
        replace(rec, name="rec, tanh LUT R=4 h=2^-5 TRN (pr5-like)", tanh=PR5_LUT),
        replace(rec, name="rec, tanh LUT R=8 h=2^-5", tanh=replace(TANH_RECOMMENDED, step_log2=5)),
        replace(rec, name="rec, tanh LUT R=8 h=2^-6 TRN out", tanh=replace(TANH_RECOMMENDED, out_q="TRN")),
        replace(rec, name="rec, tanh PLAN (no ROM)", tanh=TanhPLAN()),
        # accumulator / logit
        replace(rec, name="rec, accum exact ap_fixed<40,12>", accum=Fmt(40, 12), logit=Fmt(40, 12)),
        replace(rec, name="rec, accum ap_fixed<24,6>", accum=Fmt(24, 6), logit=Fmt(24, 6)),
        replace(rec, name="rec, logit ap_fixed<16,6>", logit=Fmt(16, 6)),
    ]
    # one knob at a time: width of weights, state, input
    c += [replace(rec, name=f"rec, weights {W}-bit", **weights(rec, W=W)) for W in (14, 12, 10, 8)]
    c += [replace(rec, name=f"rec, state {W}-bit", state=Fmt(W, 2)) for W in (14, 12, 10, 8)]
    c += [replace(rec, name=f"rec, input {W}-bit", input=replace(rec.input, W=W)) for W in (14, 12, 10, 8)]
    c.append(replace(rec, name="rec, all 12-bit (w, b, state, input)", **weights(rec, W=12),
                     state=Fmt(12, 2), input=replace(rec.input, W=12)))
    return c


def measured_ranges(roles, ref_stats: dict) -> dict:
    W_in, W_rec, b, W_out, b_out = (float(np.abs(np.asarray(a, np.float64)).max()) for a in roles)
    return {"W_in": W_in, "W_rec": W_rec, "b": b, "W_out": W_out, "b_out": b_out,
            "u": ref_stats["max_abs_u"], "preact": ref_stats["max_abs_preact"],
            "partial_sum_bound": ref_stats["max_partial_sum_bound"], "logit": ref_stats["max_abs_logit"]}


def compare(fixed: dict, ref: dict, y: np.ndarray, sl=slice(None)) -> dict:
    import metrics
    fx, rf = fixed["pred"][sl], ref["pred"][sl]
    m_fx = metrics.classification_metrics(y[sl], fx)
    m_rf = metrics.classification_metrics(y[sl], rf)
    return {
        "n": int(len(fx)),
        "agreement": float(np.mean(fx == rf)),
        "n_disagree": int(np.sum(fx != rf)),
        "acc": m_fx["accuracy"], "acc_float": m_rf["accuracy"],
        "acc_drop_pp": 100 * (m_rf["accuracy"] - m_fx["accuracy"]),
        "f1": m_fx["macro_f1"], "f1_float": m_rf["macro_f1"],
        "max_dx": float(np.abs(fixed["x_T"][sl] - ref["x_T"][sl]).max()),
        "mean_dx": float(np.abs(fixed["x_T"][sl] - ref["x_T"][sl]).mean()),
        "max_dz": float(np.abs(fixed["z"][sl] - ref["z"][sl]).max()),
    }


def sweep(model: str, splits_used=("val", "test"), only: str | None = None, log=print,
          artifacts: Path = ARTIFACTS_DIR) -> dict:
    import data
    import export
    roles = export.as_roles(model, export.load_weights(model, root=artifacts))
    leak = export.load_leak(model, root=artifacts)
    splits, _ = data.load_splits()
    refs = {s: run_float(roles, splits[s].X, leak=leak) for s in splits_used}
    fit_ref = run_float(roles, splits["fit"].X, leak=leak)  # ranges are measured on the fit split only
    ranges = measured_ranges(roles, fit_ref["stats"])
    cfgs = candidate_configs(ranges)
    if only:
        cfgs = [c for c in cfgs if only in c.name]
    rows, details = [], []
    for cfg in cfgs:
        for s in splits_used:
            r = run_fixed(roles, splits[s].X, cfg, leak=leak)
            row = {"config": cfg.name, "split": s, **compare(r, refs[s], splits[s].y)}
            if s == "test":
                g = compare(r, refs[s], splits[s].y, slice(0, GOLDEN_N))
                row.update({"golden_agreement": g["agreement"], "golden_max_dx": g["max_dx"],
                            "golden_max_dz": g["max_dz"]})
            st = r["stats"]
            row.update({"max_abs_preact": st["max_abs_preact"], "max_abs_logit": st["max_abs_logit"],
                        "overflows": st["acc_overflow"] + st["state_overflow"] + st["logit_overflow"],
                        "inputs_clipped": st["input_clipped"],
                        "weights_clipped": sum(st["weights_clipped"].values())})
            rows.append(row)
            log(f"{cfg.name:45s} {s:4s} agree {row['agreement']:.4f} ({row['n_disagree']:3d}) "
                f"acc {row['acc']:.4f} drop {row['acc_drop_pp']:+.2f}pp max|dx| {row['max_dx']:.2e} "
                f"max|dz| {row['max_dz']:.2e}")
        details.append({"config": cfg.name, **cfg.describe()})
    return {"model": model, "artifacts": _display(artifacts), "leak": leak, "ranges": ranges, "float_stats": {s: refs[s]["stats"] for s in splits_used},
            "fit_float_stats": fit_ref["stats"], "rows": rows, "configs": details}


def _out_name(model: str) -> str:
    import export
    return export.model_name(model)


def write_outputs(res: dict, out_dir: Path = OUT_DIR) -> None:
    import csv
    import json
    import platform
    out_dir.mkdir(parents=True, exist_ok=True)
    model = _out_name(res["model"])
    with open(out_dir / f"quant_{model}.csv", "w", newline="") as f:
        keys = list(dict.fromkeys(k for r in res["rows"] for k in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(res["rows"])
    meta = {k: res[k] for k in ("model", "artifacts", "leak", "ranges", "float_stats", "fit_float_stats", "configs")
            if k in res}
    meta.update({"seed": SEED, "golden_n": GOLDEN_N, "numpy": np.__version__, "python": platform.python_version()})
    (out_dir / f"quant_{model}.json").write_text(json.dumps(meta, indent=2, default=float))
    (out_dir / f"quant_{model}.md").write_text(markdown(res))


def markdown(res: dict) -> str:
    model, rg = res["model"], res["ranges"]
    cfg_by = {c["config"]: c for c in res["configs"]}
    by = {(r["config"], r["split"]): r for r in res["rows"]}
    fs = res["fit_float_stats"]
    art = res.get("artifacts", "artifacts")
    cmd = f"python python/fixedpoint.py --model {model}" + ("" if art == "artifacts" else f" --artifacts {art}")
    L = [f"# Fixed-point quantization simulation: {model} (task 2.2)", "",
         f"Generated by `{cmd}` from `{art}/{model}/weights.npz`.",
         "Bit-accurate ap_fixed emulation (checked against the AMD ap_fixed headers with g++) of the full",
         "128-step window and readout, compared with the float64 reference (the golden-vector math).",
         "Agreement = same predicted class as float. Formats were chosen on **validation**; test numbers",
         "are reported for the spec section 6 check (functional: >= 99% agreement, <= 1 pp accuracy drop).",
         "", "## Measured ranges (float model, fit split)", "",
         "| quantity | max abs |", "|---|---|"]
    for k, label in (("u", "normalized input u"), ("W_in", "input weights"), ("W_rec", "recurrent weights"),
                     ("b", "state bias"), ("W_out", "readout weights"), ("b_out", "readout bias"),
                     ("preact", "pre-activation (tanh input)"),
                     ("partial_sum_bound", "\\|b\\| + sum \\|W x\\| (bounds every partial sum)"),
                     ("logit", "logit z")):
        L.append(f"| {label} | {rg[k]:.3f} |")
    L += ["", f"Pre-activations with |x| >= 4: {100 * fs['preact_ge_4']:.2f}% of all tanh inputs; "
          f">= 8: {100 * fs['preact_ge_8']:.4f}%.", ""]

    def table(names, split):
        out = ["| config | agree | disagree | acc | drop (pp) | macro-F1 | max \\|dx\\| | mean \\|dx\\| | max \\|dz\\| |",
               "|---|---|---|---|---|---|---|---|---|"]
        for n in names:
            r = by.get((n, split))
            if r:
                out.append(f"| {n} | {100 * r['agreement']:.2f}% | {int(r['n_disagree'])} | {r['acc']:.4f} | "
                           f"{r['acc_drop_pp']:+.2f} | {r['f1']:.4f} | {r['max_dx']:.2e} | {r['mean_dx']:.2e} | "
                           f"{r['max_dz']:.2e} |")
        return out

    names = [c["config"] for c in res["configs"]]
    for split in ("val", "test"):
        rs = [r for (n, s), r in by.items() if s == split]
        if rs:
            L += [f"## {split} ({int(rs[0]['n'])} windows; float acc {rs[0]['acc_float']:.4f}, "
                  f"macro-F1 {rs[0]['f1_float']:.4f})", ""]
            L += table(names, split) + [""]
    if ("rec", "test") in by:
        r = by[("rec", "test")]
        L += ["## Golden set (first 64 test windows), recommended config", "",
              f"agreement {100 * r['golden_agreement']:.1f}%, max |x_hw[T] - x_ref[T]| = {r['golden_max_dx']:.2e}, "
              f"max |z_hw - z_ref| = {r['golden_max_dz']:.2e}", ""]
        L += recommendation(by, rg)
    L += ["## Config formats", "", "| config | input | weight | bias | w_out | b_out | accum | state | logit | tanh |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        c = cfg_by[n]
        L.append(f"| {n} | " + " | ".join(f"`{c[k]}`" for k in
                 ("input", "weight", "bias", "w_out", "b_out", "accum", "state", "logit")) + f" | {c['tanh']} |")
    events = [r for r in res["rows"] if r["overflows"] or r["inputs_clipped"] or r["weights_clipped"]]
    L += ["", "Overflow / clipping events (accumulator, state or logit overflow; inputs or weights clipped "
          "at conversion): " + ("none in any config." if not events else "")]
    for r in events:
        L.append(f"- {r['config']} ({r['split']}): overflows {r['overflows']}, inputs clipped "
                 f"{r['inputs_clipped']}, weights clipped {r['weights_clipped']}")
    L.append("")
    return "\n".join(L)


def recommendation(by: dict, rg: dict) -> list[str]:
    """Summary bullets with the numbers from this run (decisions made on validation)."""
    def g(name, split, key):
        r = by.get((name, split))
        return r[key] if r else float("nan")

    def passes(name, split):
        return g(name, split, "agreement") >= 0.99 and g(name, split, "acc_drop_pp") <= 1.0

    narrow = [n for (n, s) in by if s == "val" and n.startswith("rec, ") and "-bit" in n]
    fail_val = [n for n in narrow if not passes(n, "val")]
    fail_test = [n for n in narrow if not passes(n, "test")]
    imperfect = [n for n in narrow if g(n, "val", "agreement") < 1.0]
    return [
        "## Recommendation (chosen on validation)", "",
        "- **Widths:** 16-bit weights, biases, state and input (config `rec`): "
        f"{100 * g('rec', 'val', 'agreement'):.2f}% agreement on validation, "
        f"{100 * g('rec', 'test', 'agreement'):.2f}% on test. Narrower one-knob configs that already lose "
        f"windows on validation: {', '.join(imperfect) or 'none'}; failing the section 6 functional criterion: "
        f"{', '.join(fail_val) or 'none'} (validation), {', '.join(fail_test) or 'none'} (test, for information). "
        "16 bits keeps a few bits of margin for the ESN, whose weights are not trained with quantization in the loop.",
        "- **Rounding:** convert every float to fixed point with round-to-nearest (`AP_RND` for weights at "
        "export, `lrintf` + clamp on the host for inputs). It changes no class here, but it halves the mean "
        f"state error on test: {g('rec', 'test', 'mean_dx'):.2e} vs. {g('rec, host C cast (TRN_ZERO)', 'test', 'mean_dx'):.2e} "
        f"with the host's C cast and {g('rec, weights AP_TRN', 'test', 'mean_dx'):.2e} with truncated weights "
        f"({g('pr5', 'test', 'mean_dx'):.2e} with all PR #5 defaults). Conversions happen off the datapath, so it is free.",
        "- **Accumulator / logits:** keep `ap_fixed<32,10>` with AP_TRN / AP_WRAP. An exact 40-bit "
        f"accumulator gives mean |dx| {g('rec, accum exact ap_fixed<40,12>', 'test', 'mean_dx'):.2e} (no gain); "
        f"the measured partial-sum bound ({rg['partial_sum_bound']:.1f}; logits {rg['logit']:.1f}) leaves "
        f"{512 / max(rg['partial_sum_bound'], rg['logit']):.0f}x headroom below 512, so no saturation logic is "
        "needed in the MAC loop. With TRN and WRAP the result does not depend on summation order, so any unrolling or "
        "adder-tree shape is bit-exact with this model.",
        "- **tanh:** the 2.1 LUT (R = 8, h = 2^-6) matches exact rounding "
        f"(mean |dx| {g('rec', 'test', 'mean_dx'):.2e} vs. {g('rec + exact tanh', 'test', 'mean_dx'):.2e}). "
        f"PLAN fails the functional criterion on test ({100 * g('rec, tanh PLAN (no ROM)', 'test', 'agreement'):.2f}% agreement).",
        "- **Error metric:** max |dx| over a whole split is set by a few sensitive windows (validation max "
        f"{g('rec', 'val', 'max_dx'):.2e} even with exact tanh: {g('rec + exact tanh', 'val', 'max_dx'):.2e}), so "
        "numerical thresholds belong on the fixed golden set, with the mean as a trend indicator.",
        "",
    ]


def main(argv: list[str] | None = None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Fixed-point quantization sweep (plan task 2.2).")
    ap.add_argument("--model", default="rnn",
                    help="model id: rnn, esn or a variant such as esn/a1-32 (artifacts/<id>/weights.npz)")
    ap.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR,
                    help="directory holding <model>/weights.npz (default: artifacts/); "
                         "outputs go to <artifacts>/../results/numerics/")
    ap.add_argument("--only", help="run only configs whose name contains this text (no files written)")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild quant_<model>.md from the saved .csv and .json without rerunning")
    args = ap.parse_args(argv)
    out_dir = out_dir_for(args.artifacts)
    name = _out_name(args.model)
    if args.report_only:
        import csv
        import json
        meta = json.loads((out_dir / f"quant_{name}.json").read_text())
        with open(out_dir / f"quant_{name}.csv", newline="") as f:
            rows = [{k: (v if k in ("config", "split") else float(v) if v else 0.0) for k, v in r.items()}
                    for r in csv.DictReader(f)]
        (out_dir / f"quant_{name}.md").write_text(markdown({**meta, "rows": rows}))
        print(f"rebuilt {_display(out_dir)}/quant_{name}.md")
        return
    res = sweep(args.model, only=args.only, artifacts=args.artifacts)
    if args.only:
        return
    write_outputs(res, out_dir)
    print(f"wrote {_display(out_dir)}/quant_{name}.csv, .json and .md")


if __name__ == "__main__":
    main()
