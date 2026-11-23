# prompt-query-v13.md vs. Ronnie's RNN approach

2026-11-23. Compares `rc/ref_rnn4rc/prompt-query-v13.md` with Ronnie's RNN as shown by `python/rnn.py`,
`python/data.py`, `spec/model_spec.md` and `results/rnn/{tune,final}.json`.

**Caveats:**
- Ronnie's prompt is not available, so his side is inferred from his code and the spec.
- `prompt-query-v13.md` is the reproducibility-investigation prompt. It describes the baseline as it
  already existed, so it is not necessarily the prompt that first created the baseline.

## 1. Purpose

| | prompt-query-v13.md | Ronnie |
|---|---|---|
| Goal | Explain why identical code and seed gave two different training outcomes (TA 60.06% vs. TB 36.48%) | Build the team's RNN baseline as a reusable pipeline: tune → final → export, feeding the HLS and Arm work |
| Role of accuracy | Explicitly not the goal: "Do not alter the seed, replace the RNN architecture, or tune hyperparameters merely to improve classification accuracy." | A target: tune on validation to get the best model the spec allows |
| Governing document | The prompt itself (§2 fixes everything) | `spec/model_spec.md`, a shared contract that all three team members approve through PRs |

## 2. Data

| | prompt-query-v13.md | Ronnie |
|---|---|---|
| Channels | `body_acc_xyz` + `body_gyro_xyz` (gravity removed) | `total_acc_xyz` + `body_gyro_xyz` (gravity kept; changed 2026-11-16) |
| Fit (training) subjects | 16: 5, 6, 7, 8, 11, 14, 16, 17, 19, 21, 22, 23, 26, 28, 29, 30 | 17: 1, 7, 8, 11, 14, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30 |
| Validation subjects | 5: 1, 3, 15, 25, 27 (1,801 windows) | 4: 3, 5, 6, 15 (1,296 windows) |
| Test subjects | official test set (2,947) | same |
| How the split is defined | a fixed table (originally from `GroupShuffleSplit` with seed 42) | a fixed list in `data.py`, chosen once with `default_rng(295)` |
| Normalization | per channel, from the fit split only, applied unchanged to val/test | same rule, plus saved to the shared `artifacts/norm.json` for Arm/FPGA |
| Future ESN data | "the same six IMU channels" and "identical partitions" as the prompt | the spec's channels and split; superseded the prompt on 2026-11-23 (PR #2) |

## 3. Training

| | prompt-query-v13.md | Ronnie |
|---|---|---|
| Hyperparameters | fixed: Adam, lr 0.001, batch 64, clip 1.0 | grid of 8: lr {1e-3, 3e-3} × weight decay {0, 1e-4} × clip {1.0, none}; selected lr 1e-3, wd 0, clip 1.0 |
| Tuning | forbidden for the investigation | the `tune` stage, on validation only |
| Max epochs / patience | 30 / 5 | 300 / 40 |
| Early-stop metric | not stated in the prompt (the script uses validation loss) | validation accuracy, ties broken by lower loss |
| Seed | 42, must not be changed | 0, training only |
| Models trained | 1 | 8 |
| Determinism | deterministic algorithms enabled (reported) | `torch.use_deterministic_algorithms(True)` |

## 4. Evaluation and outputs

| | prompt-query-v13.md | Ronnie |
|---|---|---|
| Test set | evaluated in the same run as training | evaluated once, in a separate `final` stage that refuses to run again without `--force` |
| Metrics | accuracy, macro-F1; plus latency, throughput, MACs, memory, implementation complexity, hardware suitability (§1) | accuracy, macro-F1, per-class F1, confusion matrix, parameter count, MACs; no latency |
| Diagnostics | SHA-256 of initial weights, first-batch logits, gradients, trained model; numerical error analysis (max abs, RMSE, relative) | NumPy-vs-PyTorch logit check (max diff 1.5e-5) |
| Exported artifacts | none for hardware | `weights.npz`, `weights.h`, `weights.bin`, `golden/`, `weights_fixed.h`, `golden/fixed/` in the HLS/Arm format |
| Environment record | asked to verify the interpreter, CPU, threads and backends | written into `tune.json` / `final.json` (Python, PyTorch, NumPy, threads, CPU) |
| Hardware link | general priorities ("architectural suitability for hardware acceleration") | concrete: spec §5 fixed-point types, tanh LUT, §6 error thresholds |

## 5. Shared counts (both agree)

| | prompt-query-v13.md | Ronnie |
|---|---|---|
| Architecture | 1-layer vanilla tanh RNN, 64 hidden, linear readout | same, readout on h[T] |
| Parameters | 4,998 (PyTorch, two biases) | 4,934 (spec, the two biases merged into one) |
| MACs per window | 573,824 | 573,824 (`final.json` `total_per_window`) |

## 6. What a prompt for Ronnie's path would have needed

Ronnie's prompt is unknown. The elements below are what his code and spec contain that `prompt-query-v13.md` does not:
1. A shared spec as the authority, rather than settings fixed in the prompt.
2. Permission to tune hyperparameters on validation, with a small, stated grid.
3. A generous training budget (300 epochs, patience 40) so the best epoch isn't cut off.
4. Early stopping on the reported metric (validation accuracy).
5. A strict rule that the test set is evaluated once, enforced by a separate stage.
6. Export in the exact format the hardware team consumes (float, fixed-point, golden vectors).
7. Channels chosen on evidence (the validation-only channel ablation), not fixed in advance.

The two prompts aimed at different things. v13 froze every setting on purpose, to study one
reproducibility problem; Ronnie's work aimed at the best model that the shared spec allows.

## 7. To do (set aside 2026-11-23): Ronnie's RNN on the local split

**Goal:** separate the effect of the training recipe from the effect of the data. Run Ronnie's
`python/rnn.py` (300 epochs, patience 40, 8-config grid) on the ref_rnn4rc split, for each of three channel sets.

**Split:**
- validation subjects 1, 3, 15, 25, 27 (1,801 windows)
- fit subjects 5, 6, 7, 8, 11, 14, 16, 17, 19, 21, 22, 23, 26, 28, 29, 30 (5,551 windows)
- test is the official set (2,947 windows).

**Channel sets** (`rnn.py --channels`):
1. `body_acc_x,body_acc_y,body_acc_z,body_gyro_x,body_gyro_y,body_gyro_z` (the original 6)
2. all 9 (`body_acc_*`, `body_gyro_*`, `total_acc_*`)
3. `total_acc_x,total_acc_y,total_acc_z,body_gyro_x,body_gyro_y,body_gyro_z` (the spec's 6)

**What's needed:**
- A small wrapper under `rc/`. `data.VAL_SUBJECTS` is fixed at 3, 5, 6, 15, so the wrapper has to
  swap in the local validation subjects before calling `rnn.tune` / `rnn.final`. Don't edit `python/`.
- The same parity issue as run (A): `final`'s 1e-4 NumPy/PyTorch limit failed at 1.41e-3 on this
  machine (2 of 2947 test windows, float32 roundoff, no class changes; see
  `rc/parity_check/parity_check.py`). The wrapper needs a looser limit unless Ronnie changes the check.
- Use `--out` for every run, outside the repo, e.g. `../refit-runs/ronnie-rnn-B-<channels>`.
- Cost: about 27 minutes per tune on Windows Meteor Lake, so about 1.5 hours for all three.

**Open question to settle first:** `tune` only (validation), or `tune` + `final` (test scores)?

**Compare against:** run (A) (spec split, val 0.9468, test 0.8707 / 0.8680), Ronnie's committed run
(val 0.9352, test 0.8571 / 0.8553), and the ref_rnn4rc 9ch runs (test 73.7–84.6%).
