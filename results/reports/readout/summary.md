# Readout kernel: HLS results (task 3.3)

**Labels:** Vitis HLS 2026.1 (Build 6493734, Jun 16 2026) · part `xck26-sfvc784-2LV-c` · target clock
10.00 ns (100 MHz), clock uncertainty 2.70 ns · **HLS estimates** (csynth) plus **C/RTL co-simulation**
(Verilog, Vitis simulator) cycle counts · standalone kernel (top = `readout_kernel`, arrays as
`ap_memory` ports), not post-implementation, not on board · run 2026-11-21 on Ronnie's PC ·
sources: `hls/readout/` (`run_hls.tcl`) · golden vectors: `artifacts/rnn/golden/` (64 test windows).

Types (from `hls/common/refit_common.h`, provisional per spec §5): `state_t`/`weight_t`/`bias_t`
`ap_fixed<16,2>`, `accum_t`/`logit_t` `ap_fixed<32,10>`, default `AP_TRN`/`AP_WRAP`.

## Variants

| | Pragmas | csynth latency (cycles) | csynth interval | cosim latency (cycles) | est. clock (ns) | est. Fmax (MHz) | DSP | FF | LUT | BRAM_18K | RTL ports (memory interfaces) | cosim |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V0 | MAC loop `PIPELINE II=1`, no partitioning | 390 | 391 | 388 | 3.823 | 261.57 | 1 | 519 | 969 | 0 | 25 (2) | PASS |
| **V1** (default) | MAC loop unrolled ×8 inside `PIPELINE II=1`; `W_out` cyclic 8 (dim 2), `x_final` cyclic 8 | 54 | 55 | 52 | 6.718 | 148.85 | 8 | 517 | 1211 | 0 | 67 (16) | PASS |
| V2 | row loop `PIPELINE II=1`, MAC fully unrolled; `W_out` complete (dim 2), `x_final` complete | 13 | 14 | 11 | 7.032 | 142.20 | 64 | 3524 | 3043 | 0 | 275 (64 `W_out` banks + 64 scalar `x_final` inputs) | PASS |

Available on the K26: 1,248 DSP, 234,240 FF, 117,120 LUT, 288 BRAM_18K. All variants meet 100 MHz in
the HLS estimate. HLS loop flattening merges the row and MAC loops in V0/V1 (`ROW_MAC`, II = 1).
csynth latency includes the `ap_start`/`ap_done` handshake; the cosim column is the measured
RTL cycle count reported by the co-simulation.

**Tradeoff.** V0 → V1: 7.2× lower latency for 7 more DSPs and +242 LUTs. V1 → V2: a further 4.2× for
8× the DSPs, ~7× the FFs, 2.5× the LUTs and 275 ports. The readout runs once per window, after 128
reservoir steps, so its latency is small next to the recurrent loop; V1 is the proposed default.
Revisit once the reservoir kernel's latency is known.

## Numerical check (csim and cosim give identical output; all variants bit-identical)

Testbench converts floats with `AP_RND`/`AP_SAT` (spec §5) and enforces the spec §6 logit threshold.
Re-checked 2026-11-21 after task 3.1's real `tanh_lut` landed in `refit_common.h`: all three variants
still pass csim and cosim with the same csynth estimates.

| metric | value |
|---|---|
| class agreement vs. `classes.bin` | 64 / 64 |
| max \|z_hw − z_fxref\| (double on the same quantized inputs) | 8.795e-06 (limit N_H·2⁻²² = 1.526e-05) |
| max \|z_hw − z_ref\| (vs. float golden logits) | 4.723e-04 (limit 2e-2, spec §6) |
| smallest top-1/top-2 logit margin | 0.6455 |

The float error comes from rounding `W_out`, `b_out` and `x[T]` to `ap_fixed<16,2>`.
These are RNN weights and RNN final states; the ESN runs (`REFIT_MODEL_DIR=.../artifacts/esn/a1-32`,
`.../esn/a1-64`) are in the section "Update 2026-11-26: ESN readouts" below.

## Update 2026-11-25: readout weight type `ap_fixed<20,6>` (plan task 2.5)

`W_out` / `b_out` moved from `ap_fixed<16,2>` to `readout_weight_t` / `readout_bias_t` = `ap_fixed<20,6>`
(range ±32, same 14 fraction bits). Re-run of **V1 only**, RNN weights, Vitis HLS 2026.1,
xck26-sfvc784-2LV-c, 100 MHz target, csynth estimate: 54 cycles (unchanged), 8 DSP (unchanged), 517 FF
(unchanged), 1,272 LUT (was 1,211), est. Fmax 173.9 MHz. csim and C/RTL co-sim PASS; logits
bit-identical to before (max |z_hw − z_ref| 4.72e-4). V0/V2 rows above and the copied reports are from
the `<16,2>` run.

## Update 2026-11-26: ESN readouts (plan task 3.2)

V1 re-run on the two committed ESN exports (`REFIT_MODEL_DIR=E:/Projects/refit/artifacts/esn/a1-32` and
`.../esn/a1-64`), Vitis HLS 2026.1, xck26-sfvc784-2LV-c, 100 MHz target. The weights are kernel
arguments, so the csynth result is the RNN's (54 cycles, 8 DSP, est. Fmax 173.9 MHz); only the
testbench numbers change. csim and C/RTL co-sim (Verilog) PASS for both; co-sim latency 52 cycles.

| metric | ESN a = 1/32 | ESN a = 1/64 | RNN (above) |
|---|---|---|---|
| class agreement vs. `classes.bin` | 64 / 64 | 64 / 64 | 64 / 64 |
| max \|z_hw − z_fxref\| (limit 1.526e-05) | 8.810e-06 | 8.892e-06 | 8.795e-06 |
| max \|z_hw − z_ref\| vs. float golden logits (limit 2e-2) | 2.945e-04 | 1.870e-04 | 4.723e-04 |
| max \|W_out\| (type range ±32) | 2.17 | 0.33 | |

a = 1/32's readout weights reach 2.17, past the old `<16,2>` limit of ±2; `ap_fixed<20,6>` holds them.
Logs: `build/b3_vitis/readout_a1-32.log`, `readout_a1-64.log` (local); `build/hls_readout/readout_v1`
was restored to the RNN afterwards.

## Files

`v0/`, `v1/`, `v2/`: `readout_kernel_csynth.rpt` (csynth) and `readout_kernel_cosim.rpt` (co-sim),
copied from `build/hls_readout/readout_v<N>/solution1/`.
