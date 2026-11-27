# KR260 board results: RNN and both ESNs on the FPGA and the Arm A53 (plan tasks 4.3, 4.5, 4.6)

**Labels:** **board measurements** on Ronnie's KR260 (K26 SOM, `xck26-sfvc784-2LV-c`), Ubuntu 24.04.5, kernel
6.8.0-1036-xilinx, PL clock 100 MHz (`pl0_ref` read back as 99.999999 MHz) · bitstreams from Vivado 2026.1
(Build 6511674) with `main`'s `hls/top/` and `vivado/` scripts (unchanged since e16aa09) · **post-implementation**
figures are Vivado reports of those same bitstreams (estimates where marked) · measured 2026-11-25 and 2026-11-26
(US Pacific) · loading and test tools: `board/README.md` (`board_golden.py`, `board_timing.c`,
`power_sample.py`), with `REFIT_MODEL_DIR` set to the model below when building.

| | RNN | ESN a = 1/32 | ESN a = 1/64 |
|---|---|---|---|
| model dir | `artifacts/rnn` | `artifacts/esn/a1-32` | `artifacts/esn/a1-64` |
| leak shift k (`REFIT_LEAK_SHIFT`) | 0 | 5 | 6 |
| test accuracy (float; same class in fixed point on 99.93–100% of test windows) | 0.8571 | 0.8154 | 0.7910 |

## 1. FPGA on the board

| | RNN | ESN a = 1/32 | ESN a = 1/64 |
|---|---|---|---|
| golden, 64 windows: logits bit-exact vs. `golden/fixed/` | 64 / 64 (0 LSB) | 64 / 64 (0 LSB) | 64 / 64 (0 LSB) |
| golden: class register + `ap_vld` | 64 / 64 | 64 / 64 | 64 / 64 |
| kernel latency per window, median of 2,000 runs (window 0) | 278.97 µs | 278.83 µs | 278.83 µs |
| end to end per window, median of 2,000 runs | 283.56 µs | 283.65 µs | 283.47 µs |
| results checked in the timing and power loops | all bit-exact (2,000 + 320,000) | all bit-exact (2,000 + 220,000) | all bit-exact (2,000 + 220,000) |

- **Kernel** = write `ap_start`, poll `ap_done` (AXI-Lite) from one A53 core. **End to end** = also write the
  768 inputs into the DMA buffer (u-dma-buf) and read the 6 logits back. Inputs are already normalized and in
  fixed point (`golden/fixed/inputs_q.bin`); the host's float normalization is not included.
- Spread: ESN kernel p5–p95 278.82–279.08 µs, end to end 283.05–285.11 µs (2,000 runs).
- One window at a time: the next window starts after the previous one is done, so the interval equals the
  latency (about 3,580 windows/s kernel, 3,530 end to end).
- Consistent with the co-simulation: 27,862 cycles = 278.62 µs (`results/reports/top/summary.md`); the board
  adds the AXI-Lite start write and the done poll.
- The RNN row is from a fresh `main` checkout (cd76e55); the ESN rows are from `main` after PR #10.

## 2. Post-implementation (Vivado 2026.1, post-route, 100 MHz target, whole design)

Whole design = accelerator + Zynq MPSoC PS block + AXI interconnect.

| | RNN | ESN a = 1/32 | ESN a = 1/64 |
|---|---|---|---|
| WNS / WHS (setup / hold slack) | +3.683 / +0.011 ns | +2.652 / +0.011 ns | +3.348 / +0.010 ns |
| critical warnings | 0 | 0 | 0 |
| LUT | 6,915 | 6,923 | 7,131 |
| FF | 8,436 | 9,378 | 9,359 |
| BRAM18 | 2 | 2 | 2 |
| DSP | 79 | 79 | 79 |
| total on-chip power, vectorless **estimate** | 2.595 W | 2.594 W | 2.599 W |

Available on the K26: 117,120 LUT, 234,240 FF, 288 BRAM18, 1,248 DSP.

- All three meet timing at 100 MHz with at least 2.65 ns of slack.
- The vectorless power estimate is dominated by Vivado's default PS model (2.212 W) and the PL static power
  (0.300 W); the accelerator's own dynamic estimate is 0.079 W vectorless, 0.041 W from co-simulation activity
  (RNN, plan task 4.6). Use the board measurements below for comparisons.
- Weights are compile-time constants (`weights_fixed.h`), so the post-route netlist differs per model.

## 3. Power and energy per window (board)

Sensor: the SOM's INA260 (`ina260_u14`), whole SOM at the 5 V input (PS + PL + DDR + regulators), sampled at
10 Hz, medians, resolution 10 mW. One A53 core runs the loop and polls; the sampler runs on another core.

| | RNN | ESN a = 1/32 | ESN a = 1/64 |
|---|---|---|---|
| overlay loaded, idle | 3.30 W | 3.30 W | 3.30 W |
| FPGA kernel loop | 3.42 W (200,000 runs) | 3.42 W (220,000 runs) | 3.43 W (220,000 runs) |
| kernel latency in that loop (median) | 278.89 µs | 278.83 µs | 278.83 µs |
| **energy per window, whole SOM** (P_loop × latency) | **954 µJ** | **954 µJ** | **956 µJ** |
| **energy per window above idle** ((P_loop − P_idle) × latency) | **33 µJ** | **33 µJ** | **36 µJ** |

- The three models are equal within the sensor's resolution: 10 mW is about ±3 µJ on the above-idle numbers.
- Also measured for the RNN only:
  - starter-kit idle: 3.28 W;
  - overlay with the A53 polling but no `ap_start`: 3.37 W, so the accelerator alone adds about 0.05 W, or 14 µJ per window;
  - end-to-end loop: 3.43 W at 283.55 µs, so 973 µJ whole SOM and 37 µJ above idle.

## 4. The same models in NumPy on the board's Arm A53 (not the C++ RC-ARM)

`python/metrics.py` `forward_window` (the loop behind `results/mc/`), float32, batch 1, one core, BLAS limited
to 1 thread. Cortex-A53 at 1.333 GHz, Python 3.12.3, NumPy 1.26.4 (Ubuntu package, reference BLAS). All 2,947
test windows, 50 warm-up windows, 5 repeats.

| | RNN | ESN a = 1/32 | ESN a = 1/64 |
|---|---|---|---|
| latency per window, median (IQR) | 7,911 µs (12) | 14,646 µs (30) | 14,569 µs (26) |
| predictions equal to the PC's | 2,947 / 2,947 | 2,947 / 2,947 | 2,947 / 2,947 |
| FPGA kernel speed-up over this | 28× | 53× | 52× |

- In NumPy, the ESN's leak blend adds a few array operations per step. That per-call overhead, not arithmetic,
  makes it slower than the RNN; the same happens on the PC (456 / 459 vs. 299 µs, `results/mc/summary.csv`).
  On the FPGA the blend costs no cycles.
- Energy, RNN only: the NumPy loop draws 3.50 W at 7,894 µs per window (starter kit loaded), which is 27.6 mJ for
  the whole SOM, 29× the FPGA's 954 µJ, and 1.74 mJ above idle (3.28 W), 52× the FPGA's 33 µJ.
- The C++ RC-ARM measurement (`arm/test_esn_arm benchmark`) is a separate task (plan 4.2).

## Sources

The raw logs are local and not committed:
- `build/c2_board/` — ESN golden, timing and power.
- `build/c3_arm/` — A53 NumPy.
- `build/kr260_pkg_esn_a1-32/reports/` and `build/kr260_pkg_esn_a1-64/reports/` — ESN post-implementation.
- `build/kr260_pkg_v2/reports_v2/` — RNN post-implementation. The `main` rebuild (cd76e55) gave identical post-route numbers.
- `build/verify_main/` — RNN from a fresh `main` checkout.
- `build/task46_power/summary.md` — RNN power and the SAIF estimate.

To reproduce, follow `board/README.md` with `REFIT_MODEL_DIR` set to the model directory above.
