# RC-ARM: ESN Inference for ARM Cores

C/C++ implementation of Echo State Network inference for the AMD Kria KR260 ARM Processing System. This is the software baseline for the Deployment Comparison (RC-ARM vs RC-FPGA).

## Overview

- **Purpose**: Software baseline for comparing ARM CPU vs FPGA accelerator performance
- **Spec**: Conforms to [spec/model_spec.md](../spec/model_spec.md) sections 1-3
- **Model**: ESN with N_in=6, N_h=64, N_out=6, T=128
- **Dependencies**: Standard C library, no external dependencies

## Files

- `esn_arm.h` - API header
- `esn_arm.cpp` - Implementation
- `test_esn_arm.cpp` - Test program
- `Makefile` - Build system

## Building

### Prerequisites

**For x86 testing:**
- g++ or clang++ with C++11 support
- Standard math library (libm)

**For ARM cross-compilation:**
```bash
# Ubuntu/Debian
sudo apt-get install g++-aarch64-linux-gnu

# Check installation
aarch64-linux-gnu-g++ --version
```

### Build Commands

```bash
# Build for x86 (local testing on Windows/Linux)
make x86

# Build with debug symbols
make debug

# Cross-compile for ARM (KR260)
make arm

# Run tests
make test

# Test against golden vectors (default MODEL=../artifacts/esn/a1-64; also ../artifacts/esn/a1-32, ../artifacts/rnn)
make test-golden
make test-golden MODEL=../artifacts/esn/a1-32

# Clean
make clean
```

### Windows Build

With MinGW-w64 or WinLibs:
```cmd
g++ -std=c++11 -O3 -o test_esn_arm.exe esn_arm.cpp test_esn_arm.cpp -lm
test_esn_arm.exe
```

## Usage

### Running Tests

```bash
# Placeholder test (works without trained model)
./test_esn_arm_x86

# Golden vector test: model dir = artifacts/<model> (weights.bin + golden/); leak rate from golden/manifest.json
./test_esn_arm_x86 golden ../artifacts/esn/a1-64     # ESN a = 1/64 (headline)
./test_esn_arm_x86 golden ../artifacts/esn/a1-32     # ESN a = 1/32
./test_esn_arm_x86 golden ../artifacts/rnn           # RNN (same equations, a = 1)
# -> class agreement 64 / 64, max |z - z_ref| <= 1e-4, PASS (exit 0)

# Performance benchmark: real weights, cycles through the 64 golden windows, median per window
./test_esn_arm_x86 benchmark ../artifacts/esn/a1-64 1000
```

### API Example

```cpp
#include "esn_arm.h"

// Load model
esn_weights_t weights;
load_weights_binary(&weights, "artifacts/esn/a1-64/weights.bin");               // sets leak = 1
load_leak_from_manifest(&weights, "artifacts/esn/a1-64/golden/manifest.json");   // leak = 1/64

norm_params_t norm;
load_norm_params(&norm, "artifacts/norm.json");

// Prepare input (T=128 steps, 6 channels)
float X_raw[T][N_IN];  // Load from sensors/file
float X_norm[T][N_IN];
normalize_window(X_norm, X_raw, &norm);

// Run inference
esn_state_t state;
float logits[N_OUT];
int predicted_class = esn_infer_window(X_norm, &weights, &state, logits);

printf("Predicted: %d\n", predicted_class);
```

## Performance Metrics

The implementation tracks:
- **Per-window latency** (ms): Time to process one 128-step window
- **Throughput** (windows/s): Windows processed per second
- **Computational load**: ~573k MACs per window (recurrent path + readout)

Benchmark results will be recorded in `results/reports/` for comparison with RC-FPGA.

## Current Status

✅ **Implemented:**
- Core ESN inference (step-by-step state update, readout)
- Normalization using artifacts/norm.json
- Placeholder testing framework
- Performance benchmarking
- Cross-compilation support

✅ **Validated (2026-11-27, g++ on x86):** golden test PASS for ESN a = 1/64 and 1/32 and the RNN
(64 / 64 classes, max |z - z_ref| 3.6e-7, 1.3e-6, 2.9e-6).

❌ **Not done yet:**
- Weight loading from generated headers (`load_weights_header`)
- On-board (A53) golden run and benchmark

## Testing Strategy

1. **Placeholder test**: Verify code compiles and runs with zero weights
2. **Golden vector test**: Validate against Python reference outputs (when available)
3. **x86 benchmark**: Measure CPU baseline on development machine
4. **ARM benchmark**: Deploy to KR260 and measure on-board performance

## Deployment to KR260

Once cross-compiled:

```bash
# Copy binary to KR260
scp test_esn_arm_arm ubuntu@kr260.local:~/

# Copy artifacts
scp -r ../artifacts ubuntu@kr260.local:~/

# SSH to board and run
ssh ubuntu@kr260.local
./test_esn_arm_arm golden artifacts/esn/a1-64
./test_esn_arm_arm benchmark artifacts/esn/a1-64 1000
```

## Integration with DC Comparison

This implementation provides the RC-ARM baseline for Table X in the final report:

| Platform | Latency (ms) | Throughput (win/s) | Power (W) | Energy/window (mJ) |
|----------|--------------|--------------------|-----------|--------------------|
| RC-x86 (Python) | TBD | TBD | - | - |
| RC-ARM (C++) | TBD | TBD | TBD | TBD |
| RC-FPGA (HLS) | TBD | TBD | TBD | TBD |

## Notes

- Uses `tanhf()` from standard math library (accurate, not LUT-based like HLS)
- Row-major memory layout matches NumPy export format
- Single-threaded; no SIMD optimizations yet
- Suitable for integration into larger robotic control loops
