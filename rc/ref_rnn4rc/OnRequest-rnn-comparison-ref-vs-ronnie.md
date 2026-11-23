# RNN comparison: ref_rnn4rc (9ch) vs. Ronnie's `python/rnn.py`

2026-11-23. Sources: `rc/ref_rnn4rc/src/refit_rnn_v1_3_9ch_singlecell.py` (from the 2026-11-18 handoff),
`python/rnn.py`, `python/data.py`, `results/rnn/tune.json`, `results/rnn/final.json`.

Terms used below:
- **fit split:** the subjects the model is trained on.
- **validation split:** the subjects used to choose settings and the stopping epoch.
- **test split:** the official UCI-HAR test subjects, used only to report the final number.
- **Hyperparameter:** a setting chosen before training (for example the learning rate), not learned from data.
- **Tune:** train several models with different hyperparameters and keep the one with the best validation score.

## Table 1: setup

| | ref_rnn4rc 9ch | Ronnie `python/rnn.py` | What it is, and the effect of changing it |
|---|---|---|---|
| **Channels** | 9: body_acc + body_gyro + total_acc | 6: total_acc + body_gyro | Which sensor signals the model sees. total_acc carries gravity, which separates SITTING / STANDING / LAYING; without it those classes merge (about 65% ceiling). More channels add input weights and MACs. Hardware is fixed at 6. |
| **Validation subjects** | 1, 3, 15, 25, 27 (`GroupShuffleSplit(0.20, random_state=42)`) | 3, 5, 6, 15 (fixed list) | Who is held out to judge training. Different people give different validation scores, so validation numbers from the two setups are not directly comparable. Few subjects means a noisy score. |
| **Fit / val / test windows** | 5551 / 1801 / 2947 | 6056 / 1296 / 2947 | Amount of data in each split. More fit data usually helps a little; a smaller validation set gives a noisier score. Test is the same in both. |
| **Normalization** | per channel, from the fit split, computed inside the script | per channel, from the fit split, saved to shared `artifacts/norm.json` | Rescales each channel to mean 0, std 1 so the channels are on one scale and tanh doesn't saturate. Statistics come from fit only so validation/test stay unseen. Saving them lets the Arm and FPGA use exactly the same numbers. |
| **Architecture** | 64 tanh units, readout on h[T] | same | Model size and shape. More units: more capacity and more MACs per step (grows with units²). |
| **Optimizer** | Adam | Adam | The rule that updates the weights from the gradients. Adam adapts the step size per weight; plain SGD usually needs more tuning. |
| **Learning rate** | 1e-3, fixed | grid: 1e-3, 3e-3 (selected 1e-3) | Step size of each weight update. Too high: unstable or diverging loss. Too low: slow training, may need more epochs. |
| **Weight decay** | none | grid: 0, 1e-4 (selected 0) | Penalty pulling weights toward zero, to reduce overfitting. Too much: underfits. |
| **Gradient clip** | 1.0, fixed | grid: 1.0, none (selected 1.0) | Caps the gradient size per step. Protects vanilla RNNs from exploding gradients. Too tight slows learning. In your 6ch study, the run-to-run difference grew once gradients crossed this cap. |
| **Batch size** | 64 | 64 | Windows per weight update. Larger: smoother but fewer updates per epoch. Smaller: noisier updates. |
| **Max epochs** | 30 | 300 | Upper limit on passes over the fit data. Too low can stop a model before it has learned enough. Ronnie's best epoch was 86, beyond a 30 cap. |
| **Early-stop patience** | 5 epochs | 40 epochs | How many epochs without improvement before stopping. Short patience on a noisy validation score can stop on a lucky bump; long patience costs time but finds later improvements. |
| **Early-stop metric** | lowest validation loss | highest validation accuracy (ties: lower loss) | What "improvement" means. Loss is smoother; accuracy is what's reported. They can disagree on the best epoch. |
| **Best epoch restored** | yes | yes | After stopping, go back to the best epoch's weights instead of keeping the last. |
| **Models trained** (tuning) | 1 (no tuning) | 8 (grid of 2 learning rates × 2 weight decays × 2 clips) | How many hyperparameter combinations are tried. More: better chance of good settings, more compute, and a slightly optimistic validation score for the winner (it was picked because it scored best). |
| **Seed** | 42, used for both the split and training | 0, training only | Fixes the random start (weights, shuffling). One seed is one sample; a different seed can give a different result. In ref_rnn4rc, changing it also changes the split. |
| **Determinism** | PyTorch default | `torch.use_deterministic_algorithms(True)` | Forces repeatable kernels on one machine. Does not make results identical across different CPUs. |
| **Test set** | evaluated at the end of the same run | evaluated once in a separate `final` stage (refuses a rerun without `--force`) | Keeps the test set from influencing any choice, so the test number stays an honest estimate. |
| **Results** | 73.7–84.6% test across 3 machines | 0.935 val / 0.857 test | Outcome. See Table 2. |

## Table 2: outcome

| | ref_rnn4rc 9ch (3 machines) | Ronnie (`results/rnn/*.json`) | What it is, and the effect of changing it |
|---|---|---|---|
| **Learning rate / weight decay / clip / batch** | 1e-3 / 0 / 1.0 / 64 | same, picked from 8 by the grid | The training recipe. Identical here, so the outcome gap comes from the rows below. |
| **Max epochs / patience** | 30 / 5 | 300 / 40 | Training budget. Main suspect for the gap: the ref runs could not reach epoch 86. |
| **Early-stop metric** | validation loss | validation accuracy | See Table 1. |
| **Best epoch (stopped)** | 8–12 (13–17) | 86 (126) | Where the best model was found and where training stopped. Shows how far each run got. |
| **Channels** | 9 | 6 | See Table 1. Ronnie's logistic check: 0.881 (6 spec channels) vs. 0.887 (9), so the extra 3 add little. |
| **Validation subjects** | 1, 3, 15, 25, 27 | 3, 5, 6, 15 | See Table 1. |
| **Seed** | 42 | 0 | See Table 1. |
| **Validation accuracy** | 93.9% (Windows run) | 93.5%, macro-F1 0.934 | Score on the held-out training subjects. Similar here, although the subjects differ. |
| **Test accuracy / macro-F1** | 73.7–84.6% / 0.733–0.843 | 85.7% / 0.855 | Score on unseen test subjects: the reported number. Macro-F1 averages per-class F1, so a weak class pulls it down. |
| **Machine** | AMD EPYC 7B13, Intel Meteor Lake, Intel Broadwell | AMD Family 26 Model 68 (Zen 5), 8 threads, Windows | Hardware. The 6ch study showed the CPU (through MKL kernels) and thread count change float32 rounding, which training can amplify. |
| **Software** | PyTorch 2.14.1 / 2.15.0 | Python 3.12.0, PyTorch 2.15.0+cpu, NumPy 2.5.4 | Library versions can also change rounding. |
| **Training time** | | 76 s (selected model), 447 s (whole grid) | Cost of the run on that machine. |

## Notes

- Main remaining test error in both: SITTING ↔ STANDING (Ronnie: 115 + 47 test windows). Ronnie's model
  also predicts 27 LAYING test windows as WALKING_UPSTAIRS.
- Parameter counts: Ronnie's 4,934 merges PyTorch's two biases (`b_ih + b_hh`) into one, as the spec does;
  PyTorch trains 4,998 for 6 channels. The ref 9ch figure of 5,190 counts both biases.
- Possible next experiment: to isolate the training budget, run Ronnie's `rnn.py` on the ref split and
  channels (step B). That keeps his 300 / 40 budget and changes only the data.
