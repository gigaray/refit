# ESN run index (and the RNN runs it is compared with)

Every experiment run gets a row here. The point is twofold:
- **Evidence:** how each number came about and what was measured.
- **Reproducibility:** anyone can rerun it and get the same numbers.

The record also has to:
- show the test set was used once per model, after the pick was fixed;
- allow results to be compared across time and machines;
- let teammates build on the outputs;
- make it possible to trace FPGA mismatches back;
- keep negative results;
- avoid paying for the same run twice.

## 1. Directive: store these items for every run

**Table 1.** Items to store for every run (one row per stage run: tune, diag, fxval, final, fixed-point sweep, ...).

| # | Item | What exactly | Where |
|---|---|---|---|
| 1 | Purpose | the question the run answers, in one line | Table 2 |
| 2 | Date and time | start, or end if only that is known (file write time) | Table 2 |
| 3 | Exact command | copy-pasted, including the working directory | Table 2 |
| 4 | Code version | git commit, and whether the working tree was clean. **Commit before any run that touches test or writes exports.** If the tree is not clean, save `git diff > <run dir>\code.diff` and write "uncommitted" here | Table 2; `source_commit` in export manifests |
| 5 | Machine and libraries | CPU, OS, Python, NumPy, BLAS threads | `environment` in `tune.json` / `final.json` (`metrics.machine_info`) |
| 6 | Data identity | dataset (UCI-HAR via `scripts/get_data.py`), channels, splits (spec §1, seed 295), `norm.json` SHA-256 | spec §1; manifests |
| 7 | Settings | experiment/grid, seeds, selected parameters | `tune.json`, `grid.csv` |
| 8 | Test-set use | does the run read test? If so, which design-doc entry fixed the pick beforehand? | Table 2 |
| 9 | Outputs | files written and where: repo (`rc/esn/results-refit-runs/<run>/`, `artifacts/`) or local (`..\refit-runs\<run>\`) | Table 2; folder |
| 10 | Log | full console output (`Tee-Object`), saved in the repo as `<run>-<stage>.log.txt` (UTF-8; `*.log` is gitignored) | `rc/esn/results-refit-runs/<run>/` |
| 11 | Headline result | the one or two numbers the run was for | Table 2 |
| 12 | Status | ok / failed / superseded. Failed runs are recorded too | Table 2 |
| 13 | Decision link | where the result is discussed or used | `rc/esn/OnRequest-esn-design-questions.md` table or section |
| 14 | Large files | figures, timing samples, checkpoints: stay in `..\refit-runs`, backed up as a zip with its SHA-256 | Section 3 |

Rules:
- Append only. Never rewrite a past row; add a note instead.
- If something was not recorded at the time, say "not recorded" or "reconstructed". Never fill it in as if it were known.
- Long runs print a status line about once a minute.

## 2. Runs so far

Shared provenance for all rows:
- Machine: Intel Core Ultra 5 135H laptop (from `environment`, where recorded).
- Data: spec §1 splits (fit 6,056 / val 1,296 / test 2,947 windows).
- `artifacts/norm.json` SHA-256 `4c132fc4b7df5f493a50d6c8aa09e1277f219113703b47438158937e23fb8215`.
- Run dirs are under `C:\Users\arao\source\refit-runs\`. Times are file write times, i.e. when the stage ended.

Commands marked *(reconstructed)* were not saved at the time. They follow the CLI (`esn.py <stage> --out DIR [--experiment X]`), but the exact line typed is not recorded.

Code versions:
- `esn.py` was last modified 2026-11-26 11:10:06, and it is identical to commit 5c7facf. So every run after that time used the code in 5c7facf, even though that code was committed later.
- Earlier ESN runs used the versions named in the table.
- Why the code was not committed earlier: commits happen only when the user asks. Until PR #10, `esn.py` was run from the working copy while it was being changed.

**Table 2.** Run index.

| # | Ended | Run dir | Stage | Command | Code version | Purpose | Reads test | Headline | Status |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026-11-23 13:09 | `ronnie-rnn-A` | RNN tune | `python python/rnn.py tune --out ..\refit-runs\ronnie-rnn-A` *(reconstructed)* | not recorded | RNN reproduction on this laptop (Ronnie's `rnn.py` and settings); the baseline is the committed model (Ronnie, 4e3d2b4: val 0.935, test 0.857). Grid lr × wd × clip (8 configs) | no | val 0.9468 / F1 0.9459 (lr 1e-3, wd 0, clip 1); ≈ 1,640 s | ok |
| 2 | 2026-11-23 13:42 | `ronnie-rnn-A` | RNN parity | not recorded | not recorded | PyTorch vs. NumPy check | not recorded | see `ronnie-rnn-A-parity.log` | ok |
| 3 | 2026-11-23 14:01 | `ronnie-rnn-A` | RNN final | `python python/rnn.py final --out ..\refit-runs\ronnie-rnn-A` *(reconstructed)* | not recorded | the one test evaluation of this laptop retrain (not the baseline) | **yes** (once) | test 0.8707 / F1 0.8680; parity 1.4e-3 | ok |
| 4 | 2026-11-23 17:14 | `esn-A` | tune | `python rc/esn/esn.py tune --out ..\refit-runs\esn-A` *(reconstructed)* | working copy before v1.0 was committed (5056e46, 11-24 23:10); `environment` not recorded | ESN as specified: non-leaky, x[T] | no | val 0.6366 (ρ 1.0, σ_in 1.0, λ 1e2); grid 13.5 s | ok |
| 5 | 2026-11-25 01:15 | `esn-A` | diag | `python rc/esn/esn.py diag --out ..\refit-runs\esn-A` *(reconstructed)* | probably 5056e46 (working-tree state not recorded) | why a = 1 is weak (memory, ESP) | no | see `esn-A-diag.log.txt` (row 15's diag: ESP reached at t = 86, so the state forgets early input) | superseded by row 15's diag |
| 6 | 2026-11-25 01:17 | `esn-leak` | tune + diag | `python rc/esn/esn.py tune --experiment leak --out ..\refit-runs\esn-leak` *(reconstructed)*, then `diag` | probably 5056e46 | leak a ∈ {1 … 1/32} | no | val 0.8519 at a = 1/32 (ρ 1.0, σ_in 0.5, λ 1); grid 87.9 s | ok |
| 7 | 2026-11-25 01:18 | `esn-mean` | tune + diag | `... tune --experiment mean --out ..\refit-runs\esn-mean` *(reconstructed)*, then `diag` | probably 5056e46 | mean-of-states readout | no | val 0.887 (see the design doc); **cancelled**: it changes the FPGA readout | ok; negative decision |
| 8 | 2026-11-25 01:19 | `esn-wide` | tune + diag | `... tune --experiment wide --out ..\refit-runs\esn-wide` *(reconstructed)*, then `diag` | probably 5056e46 | a = 1 with wider ρ / σ_in | no | val 0.6458 (ρ 1.3); grid 12.5 s | ok |
| 9 | 2026-11-26 10:46 | `esn-leakx` | tune + seed spread | `python rc/esn/esn.py tune --experiment leakx --out ..\refit-runs\esn-leakx` *(reconstructed)* | uncommitted working copy, before the 11:10 edit that added `fxval` | leak down to 1/128, wider σ_in / λ, 10-seed spread | no | pick a = 1/64 (ρ 1.1, σ_in 1.5, λ 1e2): val 0.8588; seed means 1/32 0.841, 1/64 0.841; grid 193.5 s | ok |
| 10 | 2026-11-26 10:50 | `esn-leakx` | diag | `python rc/esn/esn.py diag --out ..\refit-runs\esn-leakx` *(reconstructed)* | as row 9 | memory and Jacobian at 1/64 | no | probes 0.77 → 0.86; Jacobian ≈ 1; ESP not reached | superseded by row 13's diag |
| 11 | 2026-11-26 11:12 | `esn-leak` | fxval | `python rc/esn/esn.py fxval --out ..\refit-runs\esn-leak` | = 5c7facf | fixed point (HW_CONFIG) vs. float on val, a = 1/32 | no | val 0.8519 → 0.8526; 1 of 1,296 windows changed | ok |
| 12 | 2026-11-26 11:13 | `esn-leakx` | fxval | `python rc/esn/esn.py fxval --out ..\refit-runs\esn-leakx` | = 5c7facf | the same check, a = 1/64 | no | val 0.8588 → 0.8588; 0 changed | ok |
| 13 | 2026-11-26 14:30 | `esn-leakx` | final | `python rc/esn/esn.py final --out ..\refit-runs\esn-leakx` | = 5c7facf (manifest says 8397bee: HEAD at the time) | test once, export, timing, diag; pick fixed in the design doc "Q10 results and the final pick" | **yes** (once) | test 0.7910 / F1 0.7722; parity 4.3e-7; 503 µs/window; export → `artifacts/esn/a1-64/` | ok |
| 14 | 2026-11-26 14:30 | `esn-leak` | final | `python rc/esn/esn.py final --out ..\refit-runs\esn-leak` | = 5c7facf (manifest: 8397bee) | the same for a = 1/32 (ablation, now also reported) | **yes** (once) | test 0.8154 / F1 0.8116; parity 2.5e-6; export → `artifacts/esn/a1-32/` | ok |
| 15 | 2026-11-26 14:38 | `esn-A` | final | `python rc/esn/esn.py final --out ..\refit-runs\esn-A` | = 5c7facf (manifest: 8397bee) | ablation: a = 1 | **yes** (once) | test 0.6396 / F1 0.6173 | ok |
| 16 | 2026-11-26 14:39 | `esn-wide` | final | `python rc/esn/esn.py final --out ..\refit-runs\esn-wide` | = 5c7facf (manifest: 8397bee) | ablation: a = 1, ρ 1.3 | **yes** (once) | test 0.6403 / F1 0.6180 | ok |
| 17 | 2026-11-26 18:39 | `esn-leakx` | fixed-point sweep | `python python/fixedpoint.py --model esn --artifacts ..\refit-runs\esn-leakx\artifacts` | `python/fixedpoint.py` at 5c7facf (unchanged in that commit) | spec §6 fixed vs. float on **all** test windows, a = 1/64 | **yes** (checks the fixed model; chooses nothing) | test, `rec` formats (= spec §5 `HW_CONFIG` for 1/64): agreement 99.93% (2 of 2,947 windows), acc 0.7910 = float (0.00 pp), max \|dz\| 4.4e-4: spec §6 **pass**. Same tables as Ronnie's committed `results/numerics/quant_esn_a1-64.*` (CSV differs only at ~1e-13 relative) | ok |
| 18 | 2026-11-26 18:57 | `esn-leak` | fixed-point sweep | `python python/fixedpoint.py --model esn --artifacts ..\refit-runs\esn-leak\artifacts` | as row 17 | the same, a = 1/32 | **yes** (as row 17) | test, `rec`: agreement 99.97% (1 window), acc 0.8154 = float (0.00 pp), max \|dz\| 2.3e-3: spec §6 **pass**; `pr5` (±2 readout) fails, 72.89%. Same as Ronnie's `results/numerics/quant_esn_a1-32.*` (CSV ~1e-13) | ok |

Gaps in these records (kept, not hidden):
- **Commands:** rows 1–10 have reconstructed commands.
- **Code versions:**
  - rows 4–10 ran on code that was uncommitted or probably committed; the working-tree state was not recorded;
  - in rows 13–16 the manifests' `source_commit` (8397bee) is not the code that ran (5c7facf);
  - the RNN rows don't record a code version.
- **Environment:** row 4 has no `environment`.

Edited after the runs (2026-11-27, item 5 of Ronnie's review notes). Only paths and one label changed; no number changed:
- **`export_dir` in the 4 `final.json` files:** the absolute path `C:\Users\arao\source\refit-runs\<run>\artifacts\esn` became `../refit-runs/<run>/artifacts/esn`, relative to the repo root.
- **The 11 `*.log.txt` files (15 lines):** `C:\Users\arao\source\` became `..\` in the `exported`, `fxval ->` and `diagnostics ->` lines.
- **`artifacts/esn/a1-32/reservoir.json`:** `"readout": "final"` became `"last"`. They are the same readout, x[T]; `esn-leak` was tuned before the rename. Nothing hashes this file.
- **`esn.py`** now records and prints these paths relative to the repo root. It stops at startup if `--out` is on a different drive from the repo, and the export always writes the current readout name.
- **Not edited:** the originals in `C:\Users\arao\source\refit-runs\` and the zip in Table 5.

## 3. Where the files are

**Table 3.** Storage locations.

| What | Where | In git |
|---|---|---|
| Settings, results, logs (`tune.json`, `grid.csv`, `seed_spread.csv`, `final.json`, `fxval.json`, `diagnostics.json`, `*.log.txt`) | `rc/esn/results-refit-runs/<run>/` | yes (PR #10) |
| ESN exports (weights, golden vectors) | `artifacts/esn/a1-32/`, `artifacts/esn/a1-64/` | yes (PR #10) |
| Decisions and evidence | `rc/esn/OnRequest-esn-design-questions.md`; spec `spec/model_spec.md` | yes |
| Everything else: figures, `timing_samples.npz`, fixed-point sweep outputs, frozen reservoirs, original exports, the RNN run (`ronnie-rnn-A`); file by file in Table 4 | `C:\Users\arao\source\refit-runs\` (about 14 MB, 210 files) | no; zip backup in Table 5 |
| Day-by-day log | `C:\Users\arao\worklog\refit.md` | no (outside the repo) |

**Table 4.** What is in `C:\Users\arao\source\refit-runs\` (inventoried 2026-11-27; paths are inside `<run>\`).

| Files | Runs | What they are | Copy in the repo? |
|---|---|---|---|
| `tune.json`, `grid.csv`, `seed_spread.csv`, `final.json`, `fxval.json`, `diagnostics.json` (under `results\esn\`), and the run logs | all ESN runs | settings, results, logs | yes: `rc/esn/results-refit-runs/<run>/` |
| `results\esn\figures\*.png` (≈ 70) | all ESN runs | diag plots (eigenvalues, ESP, Jacobian, probes, traces, histograms) and tune heatmaps | no |
| `results\esn\timing_samples.npz` | 4 finals | raw run-time samples | no |
| `results\numerics\quant_esn.{md,csv,json}` | `esn-leak`, `esn-leakx` | fixed-point sweeps (rows 17–18) | equivalent: Ronnie's `results/numerics/quant_esn_a1-*` (same tables; CSV differs at ~1e-13 relative) |
| `build\esn\reservoir.npz`, `reservoir.json` | all 5 ESN runs | the frozen W_in, W_res, b_res and their settings | no. **Needed to reproduce a run without regenerating the reservoir** |
| `artifacts\esn\` (`weights.*`, `weights_fixed.h`, `reservoir.json`, `golden\`) | `esn-leak`, `esn-leakx` | the exports | yes: `artifacts/esn/a1-32/`, `a1-64/` (only the golden manifest's norm path differs) |
| `artifacts\esn\` | `esn-A`, `esn-wide` | exports of the a = 1 ablations | no |
| `build\rnn\selected.pt`, `artifacts\rnn\`, `results\rnn\` (`tune.json`, `grid.csv`, `history.csv`, `final.json`), `diag\parity.json` | `ronnie-rnn-A` | the RNN checkpoint, export, results and parity check | not compared with the repo's `artifacts/rnn/` |

`esn-mean` has no `artifacts\` (it was cancelled before `final`).

**Table 5.** Backups of `refit-runs`. Add a row for each new backup; check a copy with `Get-FileHash <zip> -Algorithm SHA256`.

| Date | File | Where | Size | Files | SHA-256 |
|---|---|---|---|---|---|
| 2026-11-26 23:51 | `refit-runs-2026-11-26.zip` (`Compress-Archive` of the whole folder) | `C:\Users\arao\source\refit-local-only\` (same laptop; **no off-laptop copy yet**) | 10,759,416 B | 210 | `14EC766C08A819BC4D3E05B1CBB3C1A89EF06EE1A1805F8D8AB49D7EE2804CAC` |
