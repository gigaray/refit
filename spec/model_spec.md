# ReFIT Model Spec (shared contract)

Every implementation follows this file: ESN and RNN in Python (x86), RC-ARM in C/C++, and RC-FPGA in
Vitis HLS. If code and spec disagree, fix one of them in the same PR. Changes need a PR that all three
team members approve.

**Status key:** **APPROVED** = a change agreed by the team after the proposal (recorded with who confirmed it). **AGREED** = from the proposal (rev 03d) or context doc (v3b, technically the same as the v3a in this repo). **PROPOSED** = a draft
default, open for discussion. **TBD** = must be decided before HLS work depends on it.

| Section | Status |
|---|---|
| 1 Data and preprocessing | AGREED; input channels (changed 2026-11-16), validation subjects and normalization placement APPROVED 2026-11-26 |
| 2 Dimensions and equations | AGREED; ESN leak rate APPROVED 2026-11-26 (leaky, a = 2^-k), per Abhijit based on agreement amongst the team members |
| 3 Readout | APPROVED 2026-11-26 |
| 4 Weight layout and export | APPROVED 2026-11-26 |
| 5 Fixed point and tanh | APPROVED 2026-11-26 (drafted 2026-11-21 from the quantization simulation) |
| 6 Error tolerance | APPROVED 2026-11-26 (thresholds set 2026-11-21) |

All sections on `main` as of 2026-11-26 count as approved by all three team members (team rule of
2026-11-26); later changes still need a PR that all three approve.

---

## 1. Data and preprocessing

**Dataset (AGREED):** UCI-HAR, from the raw inertial windows in `Inertial Signals/` (not the 561-feature
vectors). Download it with `python scripts/get_data.py`; it's never committed.

**Input channels, in this order (APPROVED 2026-11-26, changed 2026-11-16):**

| index | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| file | `total_acc_x` | `total_acc_y` | `total_acc_z` | `body_gyro_x` | `body_gyro_y` | `body_gyro_z` |

The `body_acc_*` channels are not used.

*Why this changed from the proposal (`body_acc` + `body_gyro`):* `body_acc` is `total_acc` with the
gravity component filtered out. Gravity direction is what tells SITTING, STANDING and LAYING apart, so
with `body_acc` those three classes are close to indistinguishable for any model. Evidence, on fit →
validation only (the test split was not used):

| channels | RNN (spec §2, tuned) val acc | logistic regression on window mean/std, val acc | same, static classes only |
|---|---|---|---|
| `body_acc` + `body_gyro` (proposal) | 0.671 (static-class F1 0.02 / 0.42 / 0.53) | 0.660 | 0.631 |
| `total_acc` + `body_gyro` (this spec) | 0.935 (static-class F1 0.87 / 0.86 / 1.00) | 0.881 | 0.919 |
| all 9 channels | | 0.887 | 0.919 |

Swapping the accelerometer channels keeps N_in = 6, so section 2 (dimensions, MACs, parameter counts)
and the hardware interfaces are unchanged. Both models use the same channels, so the ESN vs. RNN
comparison stays matched. Reproduce with `python python/channel_check.py` and
`python python/rnn.py tune --channels <list> --out <dir>`; results are in `results/ablations/`.

**Window (AGREED):** T = 128 steps at 50 Hz. Each window is classified on its own.

**Classes:** the dataset's labels `y` are 1..6. Code uses `class = y - 1`:

| class | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| label | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |

**Splits (subject-disjoint):**

| split | subjects | windows | status |
|---|---|---|---|
| test | 2, 4, 9, 10, 12, 13, 18, 20, 24 (the official test set) | 2,947 | AGREED |
| validation | 3, 5, 6, 15 | 1,296 | APPROVED 2026-11-26 |
| fit (train) | the other 17 official training subjects | 6,056 | APPROVED 2026-11-26 |

The validation subjects were chosen with `sorted(np.random.default_rng(295).choice(train_subjects, 4, replace=False))`.
They hold 186–243 windows per class. Both models use exactly these splits. Hyperparameters are tuned on
validation only; the test set is evaluated once per final model.

**Normalization (AGREED: per-channel, from training data):** z-score each channel,
`u = (raw - mean[c]) / std[c]`. Compute `mean` and `std` over all time steps of the **fit** windows
only, so validation and test stay unseen. Use float64 for the calculation and store as float32 in
`artifacts/norm.json`.
**APPROVED 2026-11-26:** the Arm host normalizes in float before sending data to the FPGA, so the accelerator
receives inputs that are already normalized and converted to fixed point.

**Initial state (AGREED):** `x[0] = 0` (all zeros), reset at the start of every window. With a leaky
ESN (a < 1) the state still carries x[0] at the end of the window, so the reset is required, not optional.

## 2. Dimensions and update equations (AGREED; ESN leak rate APPROVED 2026-11-26)

| symbol | meaning | value |
|---|---|---|
| N_in | input channels | 6 |
| N_h | reservoir / hidden units | 64 |
| N_out | classes | 6 |
| T | steps per window | 128 |

Steps are numbered t = 1..T, and `u[t]` is the normalized input vector at step t.

- **ESN (leaky, APPROVED 2026-11-26, per Abhijit based on agreement amongst the team members):** `y[t] = tanh(W_res · x[t-1] + W_in · u[t] + b_res)`, then
  `x[t] = (1 - a) · x[t-1] + a · y[t]`. W_in, W_res and b_res are fixed at initialization; only the
  readout is trained.
  - The leak rate is a power of two, a = 2^-k (k = 0..14), so in fixed point the blend is a shift:
    `x[t] = x[t-1] + ((y[t] - x[t-1]) >> k)` (rounding in section 5). k is a per-model constant,
    chosen on validation and exported (section 4).
  - a = 1 (k = 0) is the non-leaky ESN of the original spec: `x[t] = y[t]`.
  - Current models, both reported: a = 1/32 (k = 5) and a = 1/64 (k = 6). On validation, every
    a ≤ 1/32 beats a = 1 by about 0.2 in accuracy (0.64 → 0.84 to 0.86). Evidence: `rc/esn/OnRequest-esn-design-questions.md`,
    Tables 12–15.
  - The original non-leaky choice was overridden on this evidence (leak proposed by Abhijit; a = 2^-k, so the
    blend is a shift, suggested by Ronnie; agreed by the team).
- **Vanilla RNN:** `h[t] = tanh(W_rec · h[t-1] + W_x · u[t] + b)`. All weights are trained.
  (PyTorch's `nn.RNN` has two biases, `b_ih + b_hh`; they are added together into one `b` on export.)
  Non-leaky.

Cost at N_h = 64, dense W_res / W_rec, readout on the final state only:

| | per step | per window |
|---|---|---|
| recurrent MACs (N_h²) | 4,096 | |
| input MACs (N_h·N_in) | 384 | |
| total recurrent-path MACs | 4,480 | 573,440 |
| readout MACs (N_out·N_h, once) | | 384 |
| tanh evaluations | 64 | 8,192 |
| additional for leaky (ESN, a < 1): blend per unit | 64 | 8,192 |

The additional operations for the leaky ESN are 1.4%. In float, each unit needs 1 subtract and 1 multiply-add,
x + a·(y − x). In fixed point, each unit needs 1 subtract, 1 shift by the constant k and 1 add, with no multiplier.

| | ESN | RNN |
|---|---|---|
| trainable parameters | 390 (readout) | 4,934 |
| total parameters | 4,934 | 4,934 |
| constants beyond the arrays | leak rate a (shift k) | none |

## 3. Readout (APPROVED 2026-11-26)

`z = W_out · x[T] + b_out`, then `class = argmax(z)`. If two scores tie, the lower index wins.
This uses the **final state only** and has no softmax at inference.

- ESN readout: ridge regression on one-hot targets. The regularization strength is chosen on
  validation.
- RNN readout: a linear layer trained with the recurrent weights (cross-entropy loss).
- The alternative, mean-pooling the states over t, can be tested on validation in Python. Switching to
  it means changing this section, because it changes the hardware.

## 4. Weight layout and export (APPROVED 2026-11-26)

Shapes, row-major, matrix × column-vector convention:

| array | shape | ESN name | RNN name |
|---|---|---|---|
| input weights | [N_h][N_in] | `W_in` | `W_x` |
| recurrent weights | [N_h][N_h] | `W_res` | `W_rec` |
| state bias | [N_h] | `b_res` | `b` |
| readout weights | [N_out][N_h] | `W_out` | `W_out` |
| readout bias | [N_out] | `b_out` | `b_out` |

Export to `artifacts/<model>/`:

- `weights.npz`: float32 arrays named as above, for Python.
- `weights.h`: generated C header with `static const float` arrays, the same names and shapes, for
  ARM and HLS C simulation. Fixed-point versions are produced by converting the floats with `AP_RND`,
  `AP_SAT` (section 5), e.g. through a conversion-only `ap_fixed<W, I, AP_RND, AP_SAT>` typedef. A plain
  cast to the datapath types truncates and does not match `python/fixedpoint.py`.
- `weights.bin`: the same five arrays as raw little-endian float32, no header, concatenated in table
  order (input, recurrent, state bias, readout, readout bias), each row-major. 4,934 floats
  (19,736 bytes) for N_h = 64, N_in = 6, N_out = 6. Read at run time by `arm/esn_arm.cpp`
  `load_weights_binary`.
- `golden/`: N test windows (N = 64, the first 64 test windows in file order). Contents:
  normalized inputs `[N][T][N_in]`, final states `[N][N_h]`, logits `[N][N_out]`, predicted classes
  `[N]`, plus the state after step 1 (`[N][N_h]`) for testing the single-step kernel. Each array is a
  little-endian float32 `.bin` file (int32 for classes), described in `manifest.json`.
- `weights_fixed.h`: the same five arrays as `static const weight_t` / `bias_t` (readout: `readout_weight_t` /
  `readout_bias_t`), already rounded to
  the section 5 types (`AP_RND`, `AP_SAT`) by `python/fixedpoint.py` `HW_CONFIG`, with role names
  that are the same for every model: `refit_W_in`, `refit_W_res`, `refit_b_res`, `refit_W_out`,
  `refit_b_out`. HLS compiles these into the IP (include path `artifacts/<model>/`). The header
  `static_assert`s the typedefs it was generated for and records how many values saturated.
- `golden/fixed/`: the same golden windows through the bit-accurate model of the hardware
  (`python/fixedpoint.py` `HW_CONFIG`): converted inputs, state after step 1, final state, logits
  and classes, as little-endian int32 counts of each format's LSB (value = int · 2^−F, F in
  `golden/fixed/manifest.json`). These are the bit-exact targets of section 6.
- Normalization: no per-model copy. Both models use the shared `artifacts/norm.json` from section 1
  (per-channel `mean` and `std`); each `manifest.json` records its path and SHA-256.
- Leak rate (leaky ESN, section 2, APPROVED 2026-11-26), as `python/export.py` writes it:
  - `weights.npz`: a 0-d array `leak`, present only when a ≠ 1 (absent means 1).
  - `weights.h`: `REFIT_LEAK`.
  - `weights_fixed.h`: `REFIT_LEAK_SHIFT` (k; 0 = non-leaky).
  - Both golden `manifest.json` files: `leak` and `leak_shift`.
  - `weights.bin` holds only the five arrays, so the Arm loader must take a from `weights.h` or a
    manifest.
  - The golden state after step 1 includes the blend: x[1] = a · y[1], since x[0] = 0.

## 5. Fixed point and tanh (APPROVED 2026-11-26; from plan tasks 2.1 and 2.2)

Evidence: `results/numerics/tanh_study.md` (tanh) and `results/numerics/quant_rnn.md` (full-window
quantization simulation of the trained RNN). Formats were chosen on validation. The reference model is
`python/fixedpoint.py`, a bit-accurate `ap_fixed` emulation (0 mismatches against the AMD headers on
195k conversions and 2k accumulations).

**Rule:** every float → fixed conversion (weights at export, inputs on the host) rounds to nearest and
saturates. Weights break ties upward (`AP_RND`); host inputs use `lrintf`, which breaks ties to even
(`AP_RND_CONV`). `python/fixedpoint.py` models each exactly; the two differ only on exact ties. The datapath keeps the `ap_fixed` defaults `AP_TRN` / `AP_WRAP`, so the MAC loop has no
rounding or saturation logic.

| quantity | type (`refit_common.h`) | measured max \|·\| (RNN, fit split) | notes |
|---|---|---|---|
| normalized input u | `ap_fixed<16,5>` (`input_t`) | 15.2 (val 8.9, test 10.1) | host: `lrintf(u * 2048)` clamped to [−32768, 32767], **not** a C cast (truncation nearly doubles the mean state error) |
| W_in, W_res / W_rec | `ap_fixed<16,2>` (`weight_t`) | 0.883, 0.557 | `AP_RND`, `AP_SAT` at conversion |
| b_res / b | `ap_fixed<16,2>` (`bias_t`) | 0.605 | same |
| W_out, b_out | `ap_fixed<20,6>` (`readout_weight_t`, `readout_bias_t`) | 1.045, 0.775 | same. Range ±32 for ESN ridge readouts (dry runs, plan 2.4/2.5: up to 6.8 / 23, and 14.8 with a small leak). Same 14 fraction bits as `weight_t`, so a readout inside ±2 is bit-identical to `ap_fixed<16,2>`. 20 × 16 bits is one DSP48E2 multiply |
| accumulator | `ap_fixed<32,10>` (`accum_t`), `AP_TRN`, `AP_WRAP` | partial sums ≤ 19.0, pre-activations ≤ 15.1 | products are exact; each `+=` truncates to 22 fraction bits. The result does not depend on summation order, so any unrolling or adder tree is bit-exact |
| state x, tanh output | `ap_fixed<16,2>` (`state_t`) | (−1, 1) | produced by `tanh_lut` (a = 1) or by the leak blend (a < 1), which stays in (−1, 1) |
| logits z | `ap_fixed<32,10>` (`logit_t`) | 14.6 | the accumulator wraps, so partial sums may exceed ±512 harmlessly; only \|z\| itself must fit (`python/fixedpoint.py` counts logit overflow) |

**Leak blend (leaky ESN, APPROVED 2026-11-26):** `x += AP_RND((y - x) >> k)` on `state_t`
(`python/fixedpoint.py` `Config.blend_q`). Besides the `tanh_lut` output, this is the only rounding in
the state update.
- Steps smaller than about 2^(k−15) round to zero (about 0.001 at k = 5, 0.002 at k = 6).
- Simulated on validation with these types (`rc/esn/esn.py fxval`):
  - a = 1/32: 1 of 1,296 windows changes class.
  - a = 1/64: 0 of 1,296 windows change class.
  - Both: max state error 5.6e-4, no overflow or saturation.
- Test (`python python/fixedpoint.py --model esn/a1-32` / `esn/a1-64`, 2,947 windows): a = 1/32: 1 window
  changes class (99.97%); a = 1/64: 2 windows (99.93%). Accuracy unchanged (0.8154, 0.7910), no overflow.
  C/RTL co-simulation and the KR260 are bit-exact with this model on the golden set.

Simulated result for the RNN with these types: same class as float on 100% of validation and test
windows, accuracy drop 0.00 pp. Narrowing one quantity at a time still passes section 6 on validation
down to 8 bits; on test, 8-bit weights (98.0%) or inputs (98.6%) fail it. 16 bits keeps that margin for
the ESN. ESN ranges (largest over a = 1/32 and 1/64) all fit these types: max |W_in| 1.50, |W_res| 0.24, |b_res| 0.10,
|W_out| 2.17 (inside `ap_fixed<20,6>`, not inside the old ±2), |b_out| 0.92. This table is updated if a
future model's range exceeds its type.

**tanh: option (a), `tanh_lut()` in `hls/common/refit_common.h`.** No floating point:

- a = |x| truncated to 20 fraction bits; a ≥ 8 gives ±1.
- Odd-symmetric table over [0, 8) with step 2^-6: 513 unsigned 17-bit entries,
  `T[i] = round(tanh(i / 64) · 2^16)`, in `hls/common/tanh_table.h` (generated by
  `python python/tanh_study.py --write-header`).
- Linear interpolation computed exactly, one round-half-up of |y| to `state_t`, sign restored.
- Error vs. tanh: max 0.94 `state_t` LSB (5.7e-5), mean 1.3e-5; exactly odd and monotonic.
- Cost per instance (Vitis HLS 2026.1 csynth estimate, xck26-sfvc784-2LV-c, 100 MHz): II = 1,
  4 cycles, 318 LUT, 230 FF, 1 DSP, 1 BRAM18. C/RTL co-simulation passes bit-exactly.

Rejected options:

- A [−4, 4] table: 1 − tanh(4) = 6.7e-4 = 11 LSB error floor, and 6% of the RNN's tanh inputs exceed 4.
- (b) PLAN piecewise-linear: 0.038 max error, 98.7% test agreement, fails section 6.
- (c) `hls::tanh`: 87 cycles, 16,680 LUT, 11,535 FF and 8 DSP per instance.

The Python reference models stay float. HLS C simulation must match `python/fixedpoint.py` exactly
(section 6).

## 6. Error tolerance (APPROVED 2026-11-26)

Three checks, each reported separately:

- **Functional agreement with the float reference:** same predicted class on ≥ 99% of test windows,
  and the accuracy drop across the full test set ≤ 1 percentage point. (Simulated: RNN 100%, 0.00 pp; ESN
  a = 1/32 99.97%, 0.00 pp; ESN a = 1/64 99.93%, 0.00 pp.)
- **Numerical agreement with the float reference, on the golden set** (the first 64 test windows,
  section 4): max |x_hw[T] − x_ref[T]| ≤ 1e-2 and max |z_hw − z_ref| ≤ 2e-2. (RNN, simulated:
  1.4e-3 and 2.9e-3, about 7x margin; ESN a = 1/32: 4.3e-4 and 1.8e-3; a = 1/64: 5.3e-4 and 3.5e-4. With a leaky ESN, errors from
  early steps are not forgotten within the window (‖∂x[T]/∂x[t]‖ ≈ 1 at a = 1/64), so the ESN
  check matters more than the RNN's margin suggests.) These thresholds apply to the
  golden set only. The maximum over a whole split is set by a few sensitive windows (0.08 on one
  validation window even with exact tanh), so whole-split results are reported as mean |dx| to show
  trends.
- **Bit-exact agreement:** HLS C simulation equals the Python fixed-point model (`python/fixedpoint.py`
  with the section 5 types) on the golden set (x[T], z and class), and RTL co-simulation equals C
  simulation. Board results must equal C simulation.

## Change log

- 2026-11-10: first draft (Ronnie). Sections 3–6 are open for team review.
- 2026-11-16: section 1 input channels `body_acc_*` → `total_acc_*` (gravity needed for static postures;
  evidence above). Section 4: `norm.json` is shared, not per model. Section 5: measured input range.
- 2026-11-21: section 4 adds `weights.bin` (raw float32 for the ARM loader).
- 2026-11-21: sections 5 and 6 filled in from plan tasks 2.1/2.2 (tanh LUT design, fixed-point types,
  rounding rule, numerical thresholds, bit-exact check against `python/fixedpoint.py`).
- 2026-11-21: section 4 weight conversion says `AP_RND`/`AP_SAT` (was "casting", which truncates);
  section 5 states the tie rule per conversion (weights `AP_RND`, host inputs `AP_RND_CONV`).
- 2026-11-22: section 4 adds `weights_fixed.h` and `golden/fixed/` (plan task 3.6).
- 2026-11-25: section 5 readout weights and bias get their own type, `ap_fixed<20,6>` (was `<16,2>`, ±2),
  for ESN ridge readouts (plan task 2.5). RNN golden vectors unchanged byte for byte.
- 2026-11-26 (APPROVED, per Abhijit based on agreement amongst the team members): section 2 ESN becomes leaky, x = (1 − a) x + a tanh(…)
  with a = 2^-k. The models reported are a = 1/32 and a = 1/64. Also: section 2 cost row "additional for
  leaky" and leak constant; section 1 reset note; section 4 where the leak is exported; section 5 blend
  rounding; section 6 note. RNN unchanged.
- 2026-11-26: status of sections 1 and 3–6 → APPROVED (team rule: what is on `main` is approved by all
  three). Section 2 credits the leak to Abhijit and a = 2^-k to Ronnie. Section 5: the blend is the only
  rounding in the state update besides `tanh_lut`; ESN test result and ESN ranges filled in. Section 6:
  ESN results added. No rule changed.
