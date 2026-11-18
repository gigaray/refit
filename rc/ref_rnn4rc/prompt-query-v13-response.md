# ReFIT — RNN Reproducibility Investigation: Response to `prompt-query-v13.md`

Date: 2026-11-17. Sources: Colab and Windows console logs in `rnn/ref4rc/`, plus `numdiag` captures
(`rnn/ref4rc/refit_rnn_v1_3_numdiag.py`; outputs in `refit_rnn_v1_3_numdiag_{AMD,Intel}-output.txt`).

## The run table: same code, data, seed (42) and initial weights; only the hardware differs

All runs use the fixed subject-disjoint partition (train 5551 / validation 1801 / test 2947), the same 6
channels, initial model SHA-256 `4f9d7db1…` and an identical first batch (input `974eb497…`). The hardware is the
only thing that changes.

| Run | Hardware | MKL / compute path | Threads | Step-1 logits | Step-1 W_hh grad | Best epoch (stopped) | Best val loss | Test acc | Macro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| **TA** | Colab AMD EPYC 7B12 (Zen 2) | MKL generic | 1 | `f8984c71` | `08a049de` | **29** (ran 30) | 0.835389 | **60.06%** | **0.542** |
| GPU | Colab Tesla T4 (host Intel Skylake) | cuDNN / cuBLAS | n/a | `7caac671` | `c8fd5720` | 17 (22) | 0.917397 | 53.44% | 0.463 |
| AMD Zen 3 | Colab AMD EPYC 7B13 (TPU runtime, trained on CPU) | MKL generic | 12 | `f8984c71` | `08a049de` | 23 (28) | 0.991814 | 47.00% | 0.402 |
| **TB** | Colab Intel Xeon Broadwell | MKL AVX2 | 1 | `7db2cd81` | `3a443d31` | **3** (8) | 1.175012 | **36.48%** | **0.256** |
| TB repeats (×4, incl. MKLDNN off) | Colab Intel Xeon Broadwell | MKL AVX2 | 1 | `7db2cd81` | `3a443d31` | 3 (8) — bit-identical | 1.175012 | 36.48% | 0.256 |
| C | Windows 11 Intel Meteor Lake, PyTorch 2.15 | MKL AVX2 | 14 | `7db2cd81` | `57d74a09` | 2 (7) | 1.221102 | 35.22% | 0.223 |

**Spread across the 5 distinct trajectories:** test accuracy 35.22–60.06% (mean 46.4%, sd 10.7) and macro-F1
0.223–0.542. The step-1 loss (1.799395203590393) is identical in every row, and so is the pre-clip norm
(0.35113927721977234) in every CPU row.

What the hash columns show:
- **Rows with the same step-1 logits share the forward pass.** AMD Zen 2 and Zen 3 share one; the Intel CPUs share
  another.
- **Rows with the same W_hh gradient also share the backward pass.** TA and AMD Zen 3 split only at the first
  Adam update. TB and C split in the backward pass, because of the thread count.

Excluded from the table: a GPU run with `SEED=43421` (58.67% / 0.519, best epoch 18). Because v1.3 also uses
`SEED` for `GroupShuffleSplit`, that run used a different subject split and different normalization.

## 9-channel follow-up (`refit_rnn_v1_3_9ch_singlecell.py`): the six body channels plus `total_acc_x/y/z`; everything else unchanged

Same fixed partition, training-only normalization, seed 42, architecture (input 9, 5,190 parameters, 598,400
MACs/window) and hyperparameters. Initial model SHA-256 `e11ae9b3…`; first-batch input `eaf135be…`.

| Run | Hardware | MKL path | Threads | Step-1 logits | Best epoch (stopped) | Best val loss | Test acc | Macro-F1 | Same HW on 6ch |
|---|---|---|---|---|---|---|---|---|---|
| 9ch-AMD | Colab AMD EPYC 7B13 (Zen 3) | generic | 12 | `e58346c3` | 11 (16) | 0.294254 | **84.56%** | **0.843** | 47.00% (+37.6) |
| 9ch-Win | Windows Intel Meteor Lake | AVX2 | 14 | `25e7e532` | 12 (17) | 0.240428 | **81.71%** | **0.816** | 35.22% (+46.5) |
| 9ch-Intel | Colab Intel Xeon Broadwell | AVX2 | 1 | `25e7e532` | 8 (13) | 0.450678 | **73.67%** | **0.733** | 36.48% (+37.2) |

**Spread on 9 channels:** 73.67–84.56% test accuracy (mean 80.0%, sd 5.7), compared with 35.22–60.06%
(mean 46.4%, sd 10.7) on 6 channels.
- **Static postures are fixed:** LAYING F1 is 0.97–1.00 on every machine.
- **The remaining errors are elsewhere:** SITTING↔STANDING, and confusion among the three walking classes
  (largest on Intel Broadwell, where UPSTAIRS→WALKING and DOWNSTAIRS→WALKING are 178 windows each).
- **The divergence mechanism is unchanged:** the forward pass is identical within each vendor (Intel: same
  logits), and the runs split in the backward pass and the update.
- **Early stopping on a noisy validation loss adds variance:** best epochs are 8, 11 and 12.

**How early stopping works here, and why it adds variance.**
1. `train_model()` evaluates the validation loss after every epoch (1,801 windows from 5 held-out subjects).
2. It keeps the weights with the lowest validation loss seen so far.
3. If `PATIENCE = 5` consecutive epochs fail to beat that best, it stops.
4. It restores the best weights, and that model is the one tested.

This RNN's validation loss is noisy. The validation set has only 5 subjects, and gradient spikes push the model
around (pre-clip norms of 10–30 even with clipping). So the chosen checkpoint can be a single lucky epoch. For
example, the 9ch-Win validation loss went 0.372 → 0.240 → 0.621 over epochs 11–13.

The stopping point is therefore a second source of run-to-run variance, on top of rounding. Early stopping
means the validation loss hasn't set a new best for 5 epochs; it doesn't mean the model has converged.
- **AMD is highest again (n = 3).** The vendor question stays open but is now a second-order effect.

## 1. Bottom line

- **No program defect was found.** Every run is bit-for-bit reproducible on the same hardware.
- **The divergence comes from float32 rounding.** MKL (the math library inside PyTorch) chooses a different
  matrix-multiply kernel depending on the CPU: AMD gets MKL's generic kernel, Intel gets the AVX2 kernel.
  Both are equally accurate (measured against float64), but they round differently.
- **Training amplifies the rounding gap into different outcomes.** Weight differences of about 1e-8 grow by
  roughly 5 orders of magnitude within epoch 1, and the resulting test accuracy ranges from 35% to 60%.
- **One seed-42 run is therefore one sample, not a reliable reference.** Observed outcomes have a mean of about
  46% and a standard deviation of about 11 points.
- **Open:** whether AMD's rounding systematically favours this training run. Both Intel results are 35–36%
  and both AMD results are 47–60%, but with n = 2 per vendor this can't be separated from chance.
- **Adding gravity (`total_acc`) is the big improvement.** With 9 input channels, test accuracy is 73.7–84.6%
  (mean 80.0%, sd 5.7), compared with 35–60% (mean 46.4%) on 6 channels. That is +37 to +46 points on every
  machine, and the cross-machine spread falls from about 25 points to about 11.
  - **Why 6 channels underperformed:** with gravity removed, the three static postures look alike. Every
    6-channel run merged them into one class, and *which* class differed between runs. That capped accuracy
    near 65% and gave tiny rounding differences an almost even choice to tip.
  - **What remains:** the RNN's rounding sensitivity and early-stopping noise are still present, but they are
    now second-order effects on a working model.

## 2. Findings against Section 6 of the prompt

**6.1 Source inspection.**
- Initialization, RNG handling, the DataLoader generator, `run_epoch()`, clipping and Adam are all
  deterministic, and the diagnostics don't alter the computation. No defects were found.
- **Thread count is not fixed during training.** `torch.set_num_threads(1)` is only called in
  `benchmark_cpu()`, after training. Training therefore uses 1 thread on Colab, 12 on the AMD Zen 3 VM and 14 on
  Windows.
- **One seed controls two things.** `SEED` sets both the subject split and the training randomness.

**6.2 Hidden numerical differences.**
- **The MKLDNN flag has no effect.** A 2×2 test (MKLDNN on/off on both AMD and Intel) gave bit-identical results
  for each CPU.
- **The software stack is the same on AMD and Intel.** The PyTorch build commit, MKL 2024.2, oneDNN 3.12.0 and
  PyTorch's own CPU dispatch (AVX2) are identical.
- **MKL picks a different kernel per CPU.** `MKL_VERBOSE` reports "Intel(R) Architecture processors" (the generic
  path) on AMD and "Intel(R) AVX2 enabled processors" on Intel. The SGEMM call sequence is the same on both.
- **The thread count and the GPU are further sources.** Threads change the backward-pass bits: TB and C share
  step-1 logits but have different gradients. cuDNN on the GPU is a separate numerical path again.

**6.3 Roundoff or incorrect behaviour? Roundoff.**
- Measured against a float64 reference, each CPU's float32 error is the same size: logits rel_l2 ≈ 1.2e-7,
  hidden states ≈ 1.1e-7, W_hh gradient ≈ 2.4e-7.
- AMD and Intel differ from each other by **less** than either differs from float64. The ratio of the AMD-vs-Intel
  gap to each run's own float32 error is at most 0.85.

**6.4 Controlled numerical comparison (`numdiag`).**
- **What `numdiag` does:** it replays epoch 1 exactly and reproduces the TA and TB hashes, including the weights
  after epoch 1. It dumps raw tensors and adds a float64 reference. It reports max absolute error, RMSE, relative
  L2 error, error in float32 ULPs (units in the last place), and the number of values whose bits differ.
- **AMD vs Intel, step 1:**
  - **Hidden states are bit-identical** across all 128 steps (0 of 524,288 values differ).
  - **Logits differ:** 227 of 384 values (rel 1.0e-7).
  - **Gradients differ:** 3,761 of 4,998 values (rel 1.3e-7).
  - **Weights after step 1 differ:** 112 of 4,998 values, by at most 8 ULP.
  - The difference therefore starts in the readout matrix multiply and the backward matrix multiplies.
- **Amplification:** the weight difference stays around 1e-8 through step 40, then reaches 6e-4 by step 60
  and 9e-3 by step 87. The jump coincides with the gradient norm exceeding the clipping threshold of 1.0.
- **With `MKL_CBWR=COMPATIBLE`** (forces one MKL code path on any CPU):
  - Everything up to the pre-clip gradients is **bit-identical** on AMD and Intel.
  - 15 weights still differ after the first update (at most 8 ULP), from the clip/Adam update. The exact
    operation has not been identified.
  - Even this small difference grows by the end of epoch 1.
  - The AMD Zen 3 run shows the same thing: it matches TA through the gradient and then diverges at the update.

**6.5 Internal reproducibility.** Confirmed: bit-identical repeat runs on AMD, on Intel (all 87 steps, and three
full TB reruns) and on Windows (`run_01` = `run_02`).

**6.6 Preservation.** Dataset, channels, partition, architecture, initialization and hyperparameters were
unchanged in every run in the table.

**6.7 What we are not concluding.**
- That the CPU vendor *causes* good or bad outcomes. This remains plausible, but the data can't establish it.
- That any run is "correct". All of them are valid float32 executions.

## 3. Information to capture from the runs now (before Colab VMs reset)

1. **9ch-AMD artifacts** (`/content/refit/exp/rnn/CPU_17_01_12_46_ReFIT-RNN-v1.3-9ch/`, Colab VM only). These hold
   the trained model `bb390e25…`, the golden vectors, the 9-channel normalization and the split indices. This is
   the best observed RNN (84.56%) and the proposed frozen reference model. Also keep the 9ch-Intel
   (`CPU_17_01_06_43`, VM only) and 9ch-Win (`exp/rnn/CPU_17_00_52_18_ReFIT-RNN-v1.3-9ch/`, local) artifacts.
   **6-channel TA artifacts** (`CPU_16_20_07_ReFIT-RNN-v1.2aTA_artifacts.zip`, model `92957b85…`) are the best
   6-channel record.
2. **Terminal-run artifacts** (GPU T4, AMD Zen 3, TB repeats). The final `files.download` fails when the script
   runs from a terminal, so these zips exist **only on the VM**. Download them manually from
   `/content/refit/rnn/<run-id>/`.
3. **Per run:** the console log, the `lscpu` output and the training-history CSV. These are already gathered for
   most runs; keep them together, one folder per run ID.
4. **`numdiag` captures:** the `.npz` and `.json` files for AMD and Intel (default and COMPATIBLE), already in
   Downloads.
5. **Future runs:** record the CPU model name and the MKL code path in the run metadata. v1.3 reports only
   "x86_64" on Linux, and the CPU is the variable that matters.

## 4. Implication for the RNN–ESN comparison

- **Trained-model inference is not affected.** The golden-vector check passes (PyTorch vs NumPy within 3e-4) on
  every run, so FPGA/C verification against a *frozen* RNN model is sound.
- **What is fragile is the training outcome.** An RNN accuracy figure must therefore be reported with the
  hardware and with the observed spread, not as a single number: 73.7–84.6% on 9 channels, 35–60% on 6 channels.
- **Common input for both models:** 9 channels (6 body + 3 `total_acc`). The ESN must use the same channels,
  partition and training-only normalization.
- **Expected ESN behaviour:** the ESN should be much less sensitive. The reservoir is fixed and
  seeded, the readout is a convex fit, and the dynamics are contracting (spectral radius < 1). If the ESN gives
  the same accuracy on AMD, Intel and GPU, that robustness is itself a meaningful architectural data point. It
  matters for reproducible deployment and for hardware acceleration.
- **To keep the comparison fair:** run the ESN on the same device set (AMD, Intel, GPU). Compare it with the RNN's
  spread, not only with TA's best result.

## 5. Recommended next step

1. Adopt 9 channels as the common input (decided 2026-11-17).
2. Freeze 9ch-AMD (84.56%, AMD EPYC 7B13) as the RNN reference model. Report the RNN baseline as
   73.7–84.6% (mean 80.0%) across hardware.
3. Implement the 64-neuron ESN (Section 7 of the prompt) with 9 channels and a final-state readout.
4. Run the ESN on the same devices (AMD, Intel, Windows) and compare spreads, using the same table format.
