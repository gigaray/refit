# ReFIT — RNN baseline (rc/ref_rnn4rc)

Vanilla RNN baseline for ReFIT (UCI MECPS 295): 64 tanh neurons, UCI-HAR six-class activity
recognition on 128-step windows. The model is fixed for comparison with the ESN:
- seed 42
- subject-disjoint split 5551 / 1801 / 2947
- Adam lr 1e-3, batch 64, gradient clip 1.0
- up to 30 epochs, patience 5

## Files

| File | What it is |
|---|---|
| `src/refit_rnn_v1_3_singlecell.py` | v1.3 original: 6 body channels. Kept unchanged as the reference. |
| `src/refit_rnn_v1_3_9ch_singlecell.py` | **Current baseline.** v1.3 plus `total_acc_{x,y,z}` (9 channels). Writes to `rc/ref_rnn4rc/exp/` (git-ignored). |
| `src/refit_rnn_v1_3_numdiag.py` | Numerical diagnostic: replays epoch 1 and compares runs on different CPUs (`--compare A B`). |
| `prompt-query-v13.md` | The investigation prompt (why seed 42 gives 60% on one machine and 36% on another). |
| `prompt-query-v13-response.md` | Response and findings, including the run tables. |
| `ReFIT-RNN-v1.1.pdf` | Earlier v1.1 document. |
| `requirements-local-v1.txt` | Python package requirements for running locally. |
| `run-the-py.txt` | Run notes. |

## Running

The dataset downloads once to `<refit root>/data/UCI HAR Dataset`. To save the console output to a log
while still seeing it on screen:

```bash
# Colab terminal / Linux
python -u src/refit_rnn_v1_3_9ch_singlecell.py 2>&1 | tee run_9ch_console.log

# Windows (Git Bash) — -X utf8 avoids a cp1252 crash on characters such as → and ≈
python -X utf8 -u src/refit_rnn_v1_3_9ch_singlecell.py 2>&1 | tee run_9ch_console.log
```

## Outputs

Each run creates `rc/ref_rnn4rc/exp/<run-id>/`, where the run ID is `<hardware>_<dd>_<hh>_<mm>_<ss>_ReFIT-RNN-v1.3-9ch`.
- **`<run-id>_Design.md`:** design document generated from the actual results.
- **`<run-id>_artifacts.zip`:** the design document plus everything in `artifacts/`.
- **`artifacts/`:**
  - model `.pt`, weights, splits and normalization `.npz`
  - golden test vectors (20 windows, all 128×64 hidden states)
  - training history and test predictions `.csv`, experiment config `.json`
  - 8 plots `.png`

## Key findings (details in `prompt-query-v13-response.md`)

- **Cross-machine differences are float32 roundoff, not a bug.** Intel MKL picks different CPU kernels on Intel and AMD processors, and the thread count also changes results. Training then amplifies these tiny differences. On the same machine, repeat runs are bit-identical.
- **6 channels cap accuracy near 65%.** Body-only signals cannot separate the static postures (sitting, standing, laying). Runs gave 35–60%.
- **9 channels give 73.7–84.6% (mean 80.0%)**, and the spread across machines roughly halves. 9 channels are adopted for both the RNN and the ESN.
  - **Revised update (2026-11-23):** the gain comes from `total_acc` (gravity). The team spec (`spec/model_spec.md`, PR #2) uses 6 channels, `total_acc` + `body_gyro`, which captures the same fix. This folder's 9-channel RNN is kept as a historical reference.

## Next

ESN v1.0 (64 neurons, 9 channels, same split and normalization, ridge readout on the final state).
It is a CPU/GPU baseline and will later be implemented on the KR260 with Vitis HLS.

**Revised update (2026-11-23):** ESN v1.0 follows the team spec: 6 channels (`total_acc` + `body_gyro`), validation subjects 3/5/6/15, shared `artifacts/norm.json` via `data.load_splits()`, and export via `export.export_model("esn", ...)`. 64 neurons, ridge readout on the final state. It is a CPU/GPU baseline and will later be implemented on the KR260 with Vitis HLS.
