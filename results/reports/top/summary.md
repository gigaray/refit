# Top-level IP (`esn_accelerator`): csynth and C/RTL co-simulation (plan tasks 3.6, 4.6)

**Labels:** Vitis HLS 2026.1 (Build 6493734, Jun 16 2026) · part `xck26-sfvc784-2LV-c` · target clock
10.00 ns (100 MHz) · **HLS estimates** (csynth) plus **C/RTL co-simulation** (Verilog, Vitis simulator)
cycle counts · not post-implementation, not on board · run 2026-11-26 on Ronnie's PC from `main`
(b4735f6) · project config = `hls/top/run_hls.tcl` (the IP that goes into the bitstream), testbench =
`hls/top/golden_tb.cpp` on all 64 golden windows · weights compiled in from
`artifacts/<model>/weights_fixed.h`.

| | RNN | ESN a = 1/32 | ESN a = 1/64 |
|---|---|---|---|
| model dir | `artifacts/rnn` | `artifacts/esn/a1-32` | `artifacts/esn/a1-64` |
| leak shift k (`REFIT_LEAK_SHIFT`) | 0 | 5 | 6 |
| csim: bit-exact vs. `golden/fixed/` (6 stages) | 6/6 | 6/6 | 6/6 |
| co-sim: bit-exact, same checks | 6/6, PASS | 6/6, PASS | 6/6, PASS |
| class agreement (64 windows) | 64 / 64 | 64 / 64 | 64 / 64 |
| max \|dz\| vs. float golden (limit 2e-2) | 2.860e-03 | 1.843e-03 | 3.453e-04 |
| csynth latency (cycles / window) | 28,109 | 28,109 | 28,109 |
| **co-sim latency (cycles / window)** | **27,862** (278.6 µs) | **27,862** (278.6 µs) | **27,862** (278.6 µs) |
| est. Fmax (MHz) | 136.99 | 136.99 | 136.99 |
| DSP | 79 | 79 | 79 |
| FF | 8,824 | 9,710 | 9,540 |
| LUT | 7,622 | 8,371 | 8,222 |
| BRAM_18K | 9 | 9 | 15 |

Available on the K26: 1,248 DSP, 234,240 FF, 117,120 LUT, 288 BRAM_18K.

- The leak blend (a shift and one rounding add per unit) costs no cycles: the three models have the same
  latency. Only the weight ROMs differ, which is why FF/LUT/BRAM move between models.
- Co-sim latency is per window, measured over all 64 windows (min = avg = max). The board measured
  278.8–279.0 µs kernel time for the RNN at 100 MHz (plan task 4.5 and the 11-26 main rebuild).
- Bit-exact stages: 0 `weights_fixed.h` vs. `weights.bin`, 1 input conversion, 2 reservoir step 1,
  3 reservoir after T steps, 4 IP logits, 4 IP class.

Reproduce (Vitis shell): copy `hls/top/run_hls.tcl`, replace its `esn_top_test.cpp` testbench with
`golden_tb.cpp`, and add `cosim_design -argv "<model_dir> 64" -rtl verilog` after `csynth_design`
(scratch script used: `build/b3_vitis/run_cosim.tcl`, local). About 3 min per model.
