# Readout kernel (task 3.2/3.3, owner: Ronnie)

`z = W_out · x[T] + b_out`, `class = argmax(z)` (lower index wins ties), per `spec/model_spec.md` §3.
Signature matches `readout_kernel` in `hls/top/esn_top.h`, so `hls/top` can add `readout_kernel.cpp`
in place of its stub.

## Files

- `readout_kernel.h` / `.cpp`: kernel. `-DREADOUT_VARIANT=0|1|2` selects the pragma variant
  (default 1). Results and tradeoffs: `results/reports/readout/summary.md`.
- `readout_tb.cpp`: testbench. Argument: model artifacts dir (default `../../artifacts/rnn`). Reads
  `golden/final_state.bin`, `golden/logits.bin`, `golden/classes.bin` and `W_out`/`b_out` from
  `weights.bin`.
- `run_hls.tcl`: csim → csynth → cosim for each variant, into `build/hls_readout/readout_v<N>/`.

## Pass criteria

The testbench converts golden floats to fixed point with `AP_RND`/`AP_SAT` (spec §5).

1. Predicted class equals the golden class on all 64 windows.
2. Kernel logits match a double-precision sum over the same quantized inputs within
   `N_H · 2^-22` (one `accum_t` truncation per product). This checks the kernel itself.
3. max |z_hw − z_ref| against the float golden logits ≤ 2e-2 (spec §6 golden-set threshold).

Reported only: the smallest top-1/top-2 margin.

Each product is truncated once to `accum_t`; the sum is then exact, so every variant gives
bit-identical logits.

## Run

g++ (no Vitis license needed), from this directory:

```sh
g++ -std=c++17 -O2 -DREADOUT_VARIANT=1 -isystem E:/Xilinx/2026.1/Vitis/include \
    readout_kernel.cpp readout_tb.cpp -o ../../build/readout_tb.exe
../../build/readout_tb.exe ../../artifacts/rnn
```

Vitis HLS 2026.1 (from a shell where `settings64.bat` has been called):

```sh
vitis-run --mode hls --tcl run_hls.tcl
```

Optional environment variables: `REFIT_MODEL_DIR` (e.g. `E:/Projects/refit/artifacts/esn/a1-32`) and
`READOUT_VARIANTS` (e.g. `"1"`).

## Integration note for `hls/top`

The `ARRAY_PARTITION` pragmas on `W_out` / `x_final` act on the kernel's ports when it is the top
function. Inside `esn_accelerator`, put the matching partition on the declarations of `W_out_local`
and the state array (variant 1: `cyclic factor=8 dim=2` for `W_out`, `cyclic factor=8` for the
state), then check the csynth report for the achieved II.
