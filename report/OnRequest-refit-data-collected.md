# ReFIT: data collected so far

As of 2026-11-29 (`main` at 4813b8a). One table of the data the project has gathered: each row gives the data's name (a file, folder or run) and its key elements. The numbers are copied from the sources named; check a source before quoting it in the report.

**Labels:** **board** = measured on a KR260 (K26 SOM: FPGA fabric at 100 MHz plus Arm Cortex-A53 cores); **board report** = `results/reports/board/summary.md`; **design .md** = `rc/esn/OnRequest-esn-design-questions.md`; **RUNS.md** = `rc/esn/results-refit-runs/OnRequest-RUNS.md`. Machines: **laptop** = Intel Core Ultra 5 135H; **AMD PC** = AMD Ryzen 7 9800X3D; **Colab** = Google Colab runtimes.

**Model names:**
- **ESN a = 1/32** and **ESN a = 1/64**: the leaky ESNs (64 units, dense reservoir, seed 0, ridge readout).
- **Alpha**: the vanilla RNN of the team spec (`python/rnn.py`), the baseline on the FPGA.
- **Beta1–Beta3**: the earlier vanilla RNN reference script (v1.3, seed 42, its own split: val subjects 1/3/15/25/27), numbered in the order they were run. **Beta3-A**: the same script run with Alpha's settings.
- Beta results use a different split and training settings from Alpha: compare Betas with each other, not with Alpha (Beta3-A excepted).

**Table 1.** Data collected, by family.

| Family | Name | Key data elements |
|---|---|---|
| Models and exports | `artifacts/rnn/` | Alpha: 64 units, 4,934 trained values; weights, float and fixed-point golden vectors (64 windows) |
| Models and exports | `artifacts/esn/a1-32/`, `artifacts/esn/a1-64/` | ESN a = 1/32 and 1/64, seed 0, dense 64 × 64 reservoir; 390 trained values (readout); `reservoir.json`, weights, float and fixed-point golden vectors (64 windows) |
| Models and exports | `artifacts/norm.json` | Shared normalization; 6 channels (total_acc + body_gyro), val subjects 3/5/6/15 (spec §1) |
| RNN versions | Alpha: `results/rnn/` (`final.json`, `grid.csv`, `history.csv`, `tune.json`) | 6 ch total_acc + body_gyro, team split, seed 0. Committed model (AMD PC): val 0.935, test 0.857, F1 0.855; lr 1e-3, weight decay 0, clip 1; best epoch 86. Laptop retrain: val 0.947, test 0.871, F1 0.868 (RUNS.md rows 1–3) |
| RNN versions | Beta1: (using v1.3 Script) - 6 ch body_acc + body_gyro | Test 35–60% with the same code, seed and data: Colab AMD 60.06%, Colab Intel 36.48%, Colab T4 GPU 53.44%, Colab AMD EPYC 7B13 47.00%, laptop 35.22%. The 3 static postures merge into one (no gravity in body_acc). The spread follows the CPU (MKL takes a different code path on Intel and AMD); a 2026-11-27 rerun on a Colab Intel Broadwell reproduced 36.48% |
| RNN versions | Beta2: (using v1.3 Script) - 9 ch (body_acc + body_gyro + total_acc) | Test 73.7–84.6%: Colab AMD EPYC 7B13 84.56% (F1 0.843; reproduced on 2026-11-27), laptop 81.71%, Colab Intel Broadwell 73.67% |
| RNN versions | Beta3: (using v1.3 Script) - 6 ch total_acc + body_gyro | Test 76.76%, F1 0.762, Colab Intel Broadwell (2026-11-27, one run): above both Beta1 (36.48%) and Beta2 (73.67%) on the same machine type. Gravity is what separates the static postures |
| RNN versions | Beta3-A: the same v1.3 script with Alpha's settings (team channels and split, seed 0, 300 epochs, patience 40) | Test 86.87% (F1 0.867) on the laptop, 86.46% (F1 0.864) on a Colab Intel Broadwell; NumPy check passed on Colab (max logit error 1.9e-6). Not bit-identical to Alpha. With the team channels, the RNN gives 0.857–0.871 on 3 machines and 2 implementations |
| RNN versions | `rc/ref_rnn4rc/` (v1.3 scripts, `refit_rnn_v1_3_numdiag.py`, run table), `rc/parity_check/` | Beta scripts and the run table; numerical diagnostics for the cross-CPU spread; the diagnosis of Alpha's NumPy / PyTorch parity check |
| Training and model comparison | ESN runs: `rc/esn/results-refit-runs/` (`esn-A`, `esn-mean`, `esn-wide`, `esn-leak`, `esn-leakx`) | tune, diag and final logs and JSON per run. Val 0.859 (a = 1/64) and 0.852 (a = 1/32); test 0.791 / 0.772 F1 (a = 1/64) and 0.815 / 0.812 (a = 1/32). `leakx` grid: 240 reservoirs × 11 λ in 193 s on the laptop (≈ 0.8 s per reservoir). `seed_spread.csv`: val 0.841 ± 0.02 over 10 reservoir seeds, the two leak rates tie |
| Training and model comparison | RUNS.md | The ESN and Alpha run record, rows 1–18 (fixed-point checks in rows 17–18) |
| Training and model comparison | `results/mc/` (`summary.csv`, `summary.json`, confusion matrices, `per_class_f1.csv`, figures) | Test accuracy Alpha 0.857, ESN 0.815 (1/32), 0.791 (1/64). NumPy latency per window on the AMD PC (batch 1, 1 thread): 299 / 456 / 459 µs (p95 328 / 497 / 601) |
| Training and model comparison | design .md Tables 14–20 | Val → test drop; training time (ESN ≈ 0.8 s per reservoir; Alpha laptop retrain ≈ 205 s per config, 8 configs in ≈ 1,640 s); training stability (Alpha's unclipped configs end at val 0.85–0.89); 390 vs. 4,934 trained values; 573,824 MACs per window for every model, readout included (573,440 for the recurrence alone); parameters about 20 KB in float32 |
| Training and model comparison | `results/ablations/` (`body_acc_channels/rnn/`, `channel_check.csv`) | RNN runs with the body_acc channels (grid, history, tune) and the channel check (contents not summarized here) |
| Numerics and FPGA build | `results/numerics/quant_*` | Fixed point vs. float, same class on test: Alpha 100%, ESN 99.97% (1/32) and 99.93% (1/64); accuracy change 0.00 points |
| Numerics and FPGA build | `results/numerics/tanh_study.*` | tanh lookup-table study (spec §5) |
| Numerics and FPGA build | `results/reports/readout/` (v0–v2) | Readout kernel: 3 pragma variants, csynth and C/RTL co-simulation reports |
| Numerics and FPGA build | `results/reports/top/summary.md` | Top-level IP, Vitis HLS 2026.1: 27,862 cycles per window (co-simulation, bit-exact), interval 28,109 cycles (csynth), estimated Fmax 137 MHz; `tanh_lut` 318 LUT / 230 FF / 1 DSP / 1 BRAM18 |
| Numerics and FPGA build | board report §2 | Post-implementation (Vivado 2026.1, `xck26-sfvc784-2LV-c`): LUT / FF 6,915 / 8,436 (Alpha), 6,923 / 9,378 (1/32), 7,131 / 9,359 (1/64); 79 DSP and 2 BRAM18 each; setup slack +2.65 to +3.68 ns at 100 MHz, 0 critical warnings |
| Board measurements | board report §1 | FPGA golden test 64 / 64 bit-exact for all three models. Latency per window: kernel 278.97 µs (Alpha), 278.83 µs (ESNs); end to end 283.47–283.65 µs |
| Board measurements | board report §3 | FPGA power, whole SOM at 5 V (INA260): 3.42–3.43 W (idle 3.30 W); energy per window 954–956 µJ, 33–36 µJ above idle |
| Board measurements | board report §4 | NumPy on the A53, 1 core: 7,911 µs (Alpha), 14,646 µs (1/32), 14,569 µs (1/64) per window; Alpha 27.6 mJ per window. Predictions equal the PC's on 2,947 / 2,947 |
| Board measurements | board report §5; `results/reports/board/testset/*.json` | All 2,947 test windows on the FPGA and on the C/C++ A53 code: accuracy 0.8571 / 0.8154 / 0.7910, macro-F1 0.8553 / 0.8116 / 0.7722 (Alpha / 1/32 / 1/64), the same as float. FPGA logits bit-exact vs. the fixed-point emulation on every window; same class as float on 2,947 / 2,946 / 2,945 windows (correct count unchanged). JSON per model with per-class F1 and confusion matrix |
| Board measurements | board report §6 | C/C++ on the A53, 1 core: 3.33–3.34 W (idle 3.175 W); energy per window 10.6 / 10.3 / 10.8 mJ, 494 / 510 / 531 µJ above idle. The FPGA uses ≈ 11× less energy per window for the whole SOM and ≈ 15× less above idle. FPGA and A53 measured on different days and setups (see the §6 caveats) |
| Board measurements | `arm/arm-tests.md` | C/C++ on the A53, second board: golden 64 / 64 for all three models; median latency 3,191 / 3,087 / 3,219 µs per window (1,000 runs over the 64 golden windows); aarch64, Cortex-A53 r0p4, g++ 13.3.0 `-std=c++11 -Wall -Wextra -O3`. Power: idle 3.14 W, loop 3.29 W for all three models; agrees with §6 within the sensor's resolution |
