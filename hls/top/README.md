# HLS Top-Level Integration

Top-level ESN accelerator that integrates the reservoir and readout kernels into a single IP block for Vivado.

## Overview

This is the **single IP** exported to Vivado for the PL (Programmable Logic) implementation. It orchestrates:
1. Reservoir state update kernel (from `hls/reservoir/`, owner: Abhijit)
2. Readout and activation kernel (from `hls/readout/`, owner: Ronnie)

## Files

- `esn_top.h` - Top-level interface and component kernel declarations
- `esn_top.cpp` - Integration logic with stub implementations
- `esn_top_test.cpp` - Testbench
- `run_hls.tcl` - Vitis HLS synthesis script

## Current Status

**Placeholder implementation**: Contains stub versions of reservoir and readout kernels to allow synthesis testing. These **must be replaced** with actual implementations from:
- `../reservoir/reservoir_kernel.cpp` (Abhijit)
- `../readout/readout_kernel.cpp` (Ronnie)

## Interface

### AXI Memory-Mapped Interfaces

- **gmem0**: Input window data [T×N_IN = 768 elements]
  - Normalized inputs, already converted to fixed-point by host
  - Burst reads for efficiency
  
- **gmem1**: Output logits [N_OUT = 6 elements]
  - Linear readout scores before argmax

### AXI-Lite Control Interface

- **control**: Start/reset signals
  - Bit 0: START (trigger inference)
  - Bit 1: RESET (clear state)
  
- **status**: Done/idle flags
  - Bit 0: DONE (inference complete)
  - Bit 1: IDLE (ready for next)

### Data Outputs

- **predicted_class**: Argmax result (0-5)
- **logits**: Raw readout scores (for debugging/logging)

## Algorithm

```
1. Initialize reservoir state x[0] = 0
2. For t = 1 to T:
     Load u[t] from input_window
     x[t] = reservoir_kernel(u[t], x[t-1], W_in, W_res, b_res)
3. z = readout_kernel(x[T], W_out, b_out)
4. class = argmax(z)
```

## Weight Storage

Weights are stored in on-chip BRAM:
- W_in: 384 elements (6 KB @ 16-bit)
- W_res: 4096 elements (8 KB)
- b_res: 64 elements
- W_out: 384 elements
- b_out: 6 elements
- **Total**: ~10 KB weight storage

Weights are either:
- Baked into bitstream at synthesis time (from `weights.h`)
- Loaded from DDR at startup (if runtime reconfiguration needed)

## Building

### Prerequisites

- AMD Vitis HLS 2026.1 installed
- Project in path without spaces
- `settings64.bat` or `settings64.sh` sourced

### Run HLS Flow

```bash
# Source Vitis environment
source /tools/Xilinx/Vitis/2026.1/settings64.sh   # Linux
# or: settings64.bat                                # Windows

# Run synthesis
cd hls/top
vitis-run --mode hls --tcl run_hls.tcl

# Check reports
ls ../../build/hls_top/esn_top/solution1/syn/report/
```

### Outputs

- **C simulation**: Functional verification
- **Synthesis report**: Timing, resource usage (LUT, FF, DSP, BRAM)
- **Co-simulation**: RTL vs C behavior validation
- **IP catalog**: Packaged IP for Vivado

Expected resources (estimate):
- DSPs: ~64-128 (for MACs)
- BRAMs: ~10-20 (for weights and state)
- LUTs/FFs: ~10k-20k (control logic, tanh LUT)

## Integration Points

### With Component Kernels

Once `hls/reservoir/` and `hls/readout/` are complete:

1. Replace stub `reservoir_kernel()` with:
   ```cpp
   #include "../reservoir/reservoir_kernel.h"
   ```

2. Replace stub `readout_kernel()` with:
   ```cpp
   #include "../readout/readout_kernel.h"
   ```

3. Update `run_hls.tcl` to include their source files

4. Re-run synthesis and verify resource usage

### With Vivado

After successful HLS export:

1. Import IP: `../../build/hls_top/esn_top_ip/`
2. Add to block design (see `vivado/create_block_design.tcl`)
3. Connect AXI interfaces to Zynq PS
4. Generate bitstream

### With Host Software

Host driver (in `host/`) will:
1. Map accelerator registers via `/dev/mem` or UIO
2. Allocate DMA buffers for input/output
3. Write control register (START)
4. Poll status register (DONE)
5. Read predicted_class and logits

## Testing

### C Simulation (No HLS Tools Required)

If AMD's HLS arbitrary precision types are available:

```bash
g++ -std=c++11 -DUSE_PLACEHOLDER_WEIGHTS \
    -I../common \
    -isystem /path/to/HLS_arbitrary_Precision_Types/include \
    esn_top.cpp esn_top_test.cpp -o esn_top_test

./esn_top_test
./esn_top_test --golden  # When golden vectors available
```

### HLS C Simulation

```tcl
csim_design -clean
```

Runs testbench, validates functional correctness.

### HLS Co-Simulation

```tcl
cosim_design -trace_level all
```

Validates RTL behavior matches C reference.

## Performance Targets

- **Clock**: 100 MHz (10 ns period)
- **Latency**: ~130-150 cycles per window (estimate)
  - Loop over T=128 steps
  - Reservoir: ~1 cycle/step (pipelined)
  - Readout: ~10 cycles
- **Throughput**: ~650k-750k windows/second (if fully pipelined)
- **Initiation Interval (II)**: Target II=1 for time loop

Actual performance depends on:
- Memory bandwidth (input loading)
- Pipeline efficiency (loop dependencies)
- Reservoir kernel implementation (Abhijit's optimizations)

## Notes

- **State persistence**: State x is reset at window start (spec section 1)
- **No softmax**: Argmax on raw logits (spec section 3)
- **Fixed-point**: All arithmetic in `ap_fixed` types (spec section 5)
- **Tanh**: LUT-based approximation (spec section 5, option a)

## Dependencies

Blocked on:
- [ ] Abhijit: `hls/reservoir/reservoir_kernel.cpp`
- [ ] Ronnie: `hls/readout/readout_kernel.cpp`
- [ ] Either: `artifacts/esn/weights.h` (generated from trained model)
- [ ] Either: `artifacts/esn/golden/` test vectors

Once dependencies are ready, replace stubs and re-synthesize.
