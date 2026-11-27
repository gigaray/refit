# Host Driver for ESN FPGA Accelerator

Host software for driving the ESN accelerator IP from the AMD Kria KR260's ARM Processing System (PS).

## Overview

This driver provides the PS-PL communication layer for:
- Configuring the FPGA accelerator
- Transferring input data to PL
- Triggering inference execution
- Reading results from PL
- Performance measurement and benchmarking

## Files

- `esn_accel.h` - Driver API header
- `esn_accel.cpp` - Implementation (register access, DMA, timing)
- `test_accel.cpp` - Test program and benchmark
- `Makefile` - Build system for ARM cross-compilation

## Prerequisites

### Development Machine

```bash
# Install ARM cross-compiler
sudo apt-get install g++-aarch64-linux-gnu

# Verify installation
aarch64-linux-gnu-g++ --version
```

### KR260 Board

- Ubuntu 22.04 (or compatible) running on KR260
- FPGA bitstream loaded with ESN accelerator IP
- SSH access to board
- Root permissions (for `/dev/mem` access) or UIO configured

## Building

```bash
# Cross-compile for ARM
make arm

# Build for x86 (structure test only, won't access hardware)
make x86

# Build with debug symbols
make debug

# Clean
make clean
```

## Deployment to KR260

```bash
# Copy binary to board
scp test_accel_arm ubuntu@kr260.local:/home/ubuntu/

# Copy artifacts (weights, normalization) if testing with real data
scp -r ../artifacts ubuntu@kr260.local:/home/ubuntu/

# SSH to board
ssh ubuntu@kr260.local

# Load bitstream (if not already loaded)
# sudo xmutil loadapp <app_name>

# Run tests
sudo ./test_accel_arm 0xA0000000          # Synthetic test
sudo ./test_accel_arm 0xA0000000 benchmark 1000   # Benchmark
sudo ./test_accel_arm 0xA0000000 golden ../artifacts/esn/a1-64/golden  # Golden vectors (placeholder; board/board_golden.py does this check today)
```

**Note:** Replace `0xA0000000` with the actual base address from Vivado's Address Editor.

## API Usage

### Basic Inference

```cpp
#include "esn_accel.h"

// Initialize accelerator
esn_accel_t accel;
uint32_t base_addr = 0xA0000000;  // From Vivado
esn_accel_init(&accel, base_addr, 0x10000);

// Prepare input (already normalized)
float input[128][6];  // Load from sensors/file

// Run inference
float logits[6];
int predicted_class = esn_accel_infer(&accel, input, logits);

printf("Class: %d\n", predicted_class);

// Cleanup
esn_accel_cleanup(&accel);
```

### Performance Measurement

```cpp
// Inference with detailed timing
esn_perf_t perf;
int predicted_class = esn_accel_infer_timed(&accel, input, logits, &perf);

printf("Transfer in:  %.3f ms\n", perf.transfer_in_ms);
printf("Kernel exec:  %.3f ms\n", perf.kernel_ms);
printf("Transfer out: %.3f ms\n", perf.transfer_out_ms);
printf("Total:        %.3f ms\n", perf.total_ms);
```

## Memory Management

### Current Implementation

Uses standard `malloc()` for buffers. Assumes cache-coherent AXI.

### Production Requirements

For optimal performance, use:

1. **CMA (Contiguous Memory Allocator)**:
   - Reserve memory in device tree
   - Allocate via `/dev/cma` or UIO
   - Get physical addresses for DMA

2. **UIO (Userspace I/O)**:
   - Configure in device tree
   - Access via `/dev/uioX`
   - Automatic cache management

3. **PYNQ Allocate**:
   - If using PYNQ framework
   - `pynq.allocate()` for DMA buffers

Example device tree entry for CMA:
```dts
reserved-memory {
    esn_dma: esn_dma@70000000 {
        compatible = "shared-dma-pool";
        reg = <0x0 0x70000000 0x0 0x10000000>;  // 256MB
        no-map;
    };
};
```

## Register Interface

| Offset | Name | Access | Description |
|--------|------|--------|-------------|
| 0x00 | CONTROL | W | Start (bit 0), Reset (bit 1) |
| 0x04 | STATUS | R | Done (bit 0), Idle (bit 1) |
| 0x08 | INPUT_ADDR | W | Physical address of input buffer |
| 0x0C | OUTPUT_ADDR | W | Physical address of output buffer |
| 0x10 | CLASS | R | Predicted class (0-5) |

Actual offsets determined by Vivado HLS interface synthesis.

## Performance Targets

Expected performance (100 MHz, optimized implementation):

- **Kernel latency**: 1-2 ms per window
- **End-to-end**: 2-3 ms per window (including transfers)
- **Throughput**: 300-500 windows/s

Compare with RC-ARM baseline to quantify FPGA speedup.

## Troubleshooting

### Permission Denied on /dev/mem

```bash
# Run with sudo
sudo ./test_accel_arm

# Or configure UIO for non-root access
sudo chmod 666 /dev/uio0
```

### Timeout Waiting for Accelerator

- Check bitstream is loaded: `cat /proc/device-tree/chosen/xlnx,bitstream`
- Verify base address matches Vivado Address Editor
- Check PL clock is enabled
- Monitor PL power rails

### Wrong Results

- Verify weight loading (if runtime configurable)
- Check input normalization matches training
- Validate fixed-point conversion
- Compare with RC-ARM golden vectors

## Integration with Results

This driver generates data for the Deployment Comparison table:

| Metric | RC-ARM | RC-FPGA |
|--------|--------|---------|
| Kernel latency (ms) | X | Y |
| End-to-end latency (ms) | X | Y |
| Throughput (win/s) | X | Y |
| Power (W) | X | Y |
| Energy/window (mJ) | X | Y |

Use `esn_perf_t` timing + power measurements to complete the table.

## Current Status

✅ **Implemented:**
- Register access via `/dev/mem`
- Control/status register interface
- Data transfer with fixed-point conversion
- Performance timing infrastructure
- Test framework

❌ **TODO:**
- DMA buffer management (CMA/UIO)
- Physical address translation
- Cache coherency handling
- Weight loading (if runtime configurable)
- Interrupt-driven completion (vs. polling)

The driver structure is complete but needs actual hardware addresses once the Vivado design is finalized.
