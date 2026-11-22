# ReFIT Model Spec (shared contract)

Every implementation follows this file: ESN and RNN in Python (x86), RC-ARM in C/C++, and RC-FPGA in
Vitis HLS. If code and spec disagree, fix one of them in the same PR. Changes need a PR that all three
team members approve.

**Status key:** **AGREED** = from the proposal (rev 03d) or context doc (v3b, technically the same as the v3a in this repo). **PROPOSED** = a draft
default, open for discussion. **TBD** = must be decided before HLS work depends on it.

| Section | Status |
|---|---|
| 1 Data and preprocessing | AGREED, except input channels (changed 2026-11-16), validation subjects and normalization placement (PROPOSED) |
| 2 Dimensions and equations | AGREED |
| 3 Readout | PROPOSED |
| 4 Weight layout and export | PROPOSED |
| 5 Fixed point and tanh | TBD |
| 6 Error tolerance | PROPOSED |

---

## 1. Data and preprocessing

**Dataset (AGREED):** UCI-HAR, from the raw inertial windows in `Inertial Signals/` (not the 561-feature
vectors). Download it with `python scripts/get_data.py`; it's never committed.

**Input channels, in this order (PROPOSED, changed 2026-11-16):**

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
| validation | 3, 5, 6, 15 | 1,296 | PROPOSED |
| fit (train) | the other 17 official training subjects | 6,056 | PROPOSED |

The validation subjects were chosen with `sorted(np.random.default_rng(295).choice(train_subjects, 4, replace=False))`.
They hold 186–243 windows per class. Both models use exactly these splits. Hyperparameters are tuned on
validation only; the test set is evaluated once per final model.

**Normalization (AGREED: per-channel, from training data):** z-score each channel,
`u = (raw - mean[c]) / std[c]`. Compute `mean` and `std` over all time steps of the **fit** windows
only, so validation and test stay unseen. Use float64 for the calculation and store as float32 in
`artifacts/norm.json`.
**PROPOSED:** the Arm host normalizes in float before sending data to the FPGA, so the accelerator
receives inputs that are already normalized and converted to fixed point.

**Initial state (AGREED):** `x[0] = 0` (all zeros), reset at the start of every window.

## 2. Dimensions and update equations (AGREED)

| symbol | meaning | value |
|---|---|---|
| N_in | input channels | 6 |
| N_h | reservoir / hidden units | 64 |
| N_out | classes | 6 |
| T | steps per window | 128 |

Steps are numbered t = 1..T, and `u[t]` is the normalized input vector at step t.

- **ESN:** `x[t] = tanh(W_res · x[t-1] + W_in · u[t] + b_res)`. W_in, W_res and b_res are fixed at
  initialization; only the readout is trained. Non-leaky (leak rate 1).
- **Vanilla RNN:** `h[t] = tanh(W_rec · h[t-1] + W_x · u[t] + b)`. All weights are trained.
  (PyTorch's `nn.RNN` has two biases, `b_ih + b_hh`; they are added together into one `b` on export.)

Cost at N_h = 64, readout on the final state only:

| | per step | per window |
|---|---|---|
| recurrent MACs (N_h²) | 4,096 | |
| input MACs (N_h·N_in) | 384 | |
| total recurrent-path MACs | 4,480 | 573,440 |
| readout MACs (N_out·N_h, once) | | 384 |
| tanh evaluations | 64 | 8,192 |

| | ESN | RNN |
|---|---|---|
| trainable parameters | 390 (readout) | 4,934 |
| total parameters | 4,934 | 4,934 |

## 3. Readout (PROPOSED)

`z = W_out · x[T] + b_out`, then `class = argmax(z)`. If two scores tie, the lower index wins.
This uses the **final state only** and has no softmax at inference.

- ESN readout: ridge regression on one-hot targets. The regularization strength is chosen on
  validation.
- RNN readout: a linear layer trained with the recurrent weights (cross-entropy loss).
- The alternative, mean-pooling the states over t, can be tested on validation in Python. Switching to
  it means changing this section, because it changes the hardware.

## 4. Weight layout and export (PROPOSED)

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
  ARM and HLS C simulation. Fixed-point versions are produced by casting the floats.
- `weights.bin`: the same five arrays as raw little-endian float32, no header, concatenated in table
  order (input, recurrent, state bias, readout, readout bias), each row-major. 4,934 floats
  (19,736 bytes) for N_h = 64, N_in = 6, N_out = 6. Read at run time by `arm/esn_arm.cpp`
  `load_weights_binary`.
- `golden/`: N test windows (PROPOSED N = 64, the first 64 test windows in file order). Contents:
  normalized inputs `[N][T][N_in]`, final states `[N][N_h]`, logits `[N][N_out]`, predicted classes
  `[N]`, plus the state after step 1 (`[N][N_h]`) for testing the single-step kernel. Each array is a
  little-endian float32 `.bin` file (int32 for classes), described in `manifest.json`.
- Normalization: no per-model copy. Both models use the shared `artifacts/norm.json` from section 1
  (per-channel `mean` and `std`); each `manifest.json` records its path and SHA-256.

## 5. Fixed point and tanh (TBD, decide before HLS)

Starting point from the proposal: 16-bit fixed point, `ap_fixed`, 100 MHz target. Candidate formats,
to be checked with a quantization simulation in Python before HLS work:

| quantity | known range | candidate |
|---|---|---|
| state x, tanh output | (-1, 1) | `ap_fixed<16,2>` |
| normalized input u | z-scores; measured max \|u\|: fit 15.2, val 8.9, test 10.1 | `ap_fixed<16,5>` |
| W_res / W_in | set by spectral radius and input scaling | `ap_fixed<16,2>` (check max abs) |
| accumulator | sum of 70 products | `ap_fixed<32,10>` or wider |
| readout output z | depends on W_out | TBD |

Rounding and overflow: TBD (`AP_RND`/`AP_SAT` vs. the default `AP_TRN`/`AP_WRAP`).

tanh options:

- (a) Lookup table with linear interpolation over [-4, 4], saturating to ±1 outside that range
  (cheap and predictable).
- (b) Piecewise-linear approximation.
- (c) `hls::tanh` (accurate but costs more).

Leaning toward (a); the table size is TBD. The Python reference stays float; a separate Python
fixed-point model checks the error.

## 6. Error tolerance vs. the Python float reference (PROPOSED)

Two kinds of agreement are tracked separately:

- **Functional agreement:** same predicted class on ≥ 99% of test windows, and the accuracy drop
  across the full test set ≤ 1 percentage point.
- **Numerical agreement:** max |x_hw[T] − x_ref[T]| and max |z_hw − z_ref| over the golden set are
  reported (thresholds TBD after the quantization simulation). Bit-exact agreement is expected only
  between the C simulation and RTL co-simulation, not between float and fixed point.

## Change log

- 2026-11-10: first draft (Ronnie). Sections 3–6 are open for team review.
- 2026-11-16: section 1 input channels `body_acc_*` → `total_acc_*` (gravity needed for static postures;
  evidence above). Section 4: `norm.json` is shared, not per model. Section 5: measured input range.
- 2026-11-21: section 4 adds `weights.bin` (raw float32 for the ARM loader).
