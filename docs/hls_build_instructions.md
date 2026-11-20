# HLS Build Instructions

Guide for synthesizing the ESN accelerator with AMD Vitis HLS 2026.1.

## Prerequisites

### Software

- **AMD Vitis HLS 2026.1** (not 2026.1.1)
  - Download from AMD website
  - Install to path without spaces (~80 GB)
  - Generate free licenses (Vivado Basic Tier + Vitis HLS)

### System Requirements

- **OS**: Windows 10/11 or Linux (Ubuntu 20.04/22.04, RHEL 8)
- **RAM**: 16 GB minimum, 32 GB recommended
- **Disk**: 100 GB free space
- **CPU**: Multi-core recommended (synthesis is parallel)

### Project Setup

```bash
cd refit-main
# Verify directory structure
ls hls/common/    # Should contain refit_common.h, weights.h
ls hls/top/       # Should contain esn_top.cpp, run_hls.tcl
```

## Installation (First Time)

### Windows

```cmd
# Run AMD Unified Installer
# Select: Vitis (includes Vitis HLS and Vivado)
# Devices: Zynq UltraScale+ MPSoCs, Kria SOMs
# Install to: E:\Xilinx\Vitis\2026.1  (NO SPACES in path)

# Generate licenses in Vivado License Manager
# - Vivado Basic Tier (Node Locked)
# - Vitis HLS
# Download .lic files and load them

# Set environment
E:\Xilinx\Vitis\2026.1\settings64.bat
```

### Linux

```bash
# Run installer
./Xilinx_Unified_2026.1_Lin64.bin

# Install to: /tools/Xilinx/Vitis/2026.1
# Devices: Zynq UltraScale+, Kria

# Generate and load licenses
# Set environment
source /tools/Xilinx/Vitis/2026.1/settings64.sh

# Add to ~/.bashrc for persistence
echo "source /tools/Xilinx/Vitis/2026.1/settings64.sh" >> ~/.bashrc
```

## Building HLS Components

### Phase 1: Individual Kernels (Abhijit & Ronnie)

**Reservoir kernel** (Abhijit):
```bash
cd hls/reservoir
vitis-run --mode hls --tcl run_hls.tcl
```

**Readout kernel** (Ronnie):
```bash
cd hls/readout
vitis-run --mode hls --tcl run_hls.tcl
```

Check outputs:
- `../../build/hls_reservoir/reservoir/solution1/syn/report/` - Reports
- `../../build/hls_readout/readout/solution1/syn/report/` - Reports

### Phase 2: Top-Level Integration (Tamjid)

Once component kernels are complete:

```bash
cd hls/top
vitis-run --mode hls --tcl run_hls.tcl
```

This runs:
1. **C Simulation** - Functional verification
2. **C Synthesis** - Generate RTL, estimate timing/resources
3. **Export** - Package IP for Vivado

Check outputs:
- `../../build/hls_top/esn_top/solution1/syn/report/` - Synthesis reports
- `../../build/hls_top/esn_top_ip/` - Exported IP for Vivado

## Build Targets

The `run_hls.tcl` script supports these stages:

### C Simulation

Runs testbench with C reference model:
```tcl
csim_design -clean
```

Output: Pass/fail, functional correctness.

### C Synthesis

Generates RTL and estimates performance:
```tcl
csynth_design
```

Reports:
- `esn_accelerator_csynth.rpt` - Latency, II, resource estimates
- Timing estimate vs 10 ns (100 MHz) target

Key metrics:
- **Latency**: Clock cycles per window
- **Interval**: Cycles between successive windows
- **Resources**: LUT, FF, BRAM, DSP estimates

### C/RTL Co-Simulation

Validates generated RTL against C testbench:
```tcl
cosim_design -trace_level all
```

**Warning**: Co-simulation is slow (minutes to hours). Recommended for final validation only.

Output: RTL vs C behavior match (pass/fail).

### Export IP

Packages for Vivado:
```tcl
export_design -format ip_catalog -output <path>
```

Creates IP catalog entry for block design.

## Interpreting Reports

### Timing Report

```
== Timing Report ==
  Target: 10.00 ns
  Estimated: 8.45 ns
  Slack: 1.55 ns (MET)
```

- **Slack > 0**: Timing met, can synthesize
- **Slack < 0**: Timing violation, adjust HLS or reduce clock

### Resource Report

```
== Utilization Estimates ==
  BRAM_18K: 24 (16%)
  DSP48E: 128 (10%)
  FF: 15234 (6%)
  LUT: 18456 (15%)
```

Compare with KR260 available resources (see vivado/README.md).

### Latency Report

```
+ Timing: 
    * Summary: 
    +---------+-------+----------+------------+
    |  Clock  | Target| Estimated| Uncertainty|
    +---------+-------+----------+------------+
    |ap_clk   | 10.00 |   8.452  |    0.10    |
    +---------+-------+----------+------------+
+ Latency: 
    * Summary: 
    +-----+-----+-----+-----+
    | Latency   | Interval  |
    | min | max | min | max |
    +-----+-----+-----+-----+
    | 145 | 150 | 140 | 145 |
    +-----+-----+-----+-----+
```

- **Latency**: Cycles from start to done (window processing time)
- **Interval**: Cycles between successive starts (throughput)

## Troubleshooting

### "Command not found: vitis-run"

**Problem**: Vitis environment not set.

**Solution**:
```bash
source /tools/Xilinx/Vitis/2026.1/settings64.sh  # Linux
# or
E:\Xilinx\Vitis\2026.1\settings64.bat            # Windows
```

### Synthesis fails with timing violation

**Problem**: Generated RTL doesn't meet 100 MHz target.

**Solutions**:
1. Increase II in loop pragmas: `#pragma HLS PIPELINE II=2`
2. Reduce clock target in `run_hls.tcl`: `create_clock -period 12.5` (80 MHz)
3. Check for long combinational paths in synthesis report
4. Add more pipelining: `#pragma HLS PIPELINE` on outer loops

### Out of resources during synthesis

**Problem**: Design too large for target FPGA.

**Solutions**:
1. Reduce array partitioning: `#pragma HLS ARRAY_PARTITION factor=4` instead of `complete`
2. Share resources: Remove `#pragma HLS ALLOCATION` overrides
3. Use BRAM instead of registers for large arrays
4. Reduce neuron count temporarily for testing

### "weights.h not found" error

**Problem**: Trained model weights not exported yet.

**Solution**: Add `-DUSE_PLACEHOLDER_WEIGHTS` flag to compile with zeros:
```tcl
add_files esn_top.cpp -cflags "-std=c++11 -DUSE_PLACEHOLDER_WEIGHTS"
```

**Warning**: Results will be wrong, but you can test structure.

### C simulation passes but co-simulation fails

**Problem**: Fixed-point conversion or initialization issue.

**Solutions**:
1. Check `ap_fixed` rounding/overflow modes
2. Verify array initialization in C vs RTL
3. Add explicit reset logic
4. Check for uninitialized variables

## Testing Without Vitis

If Vitis is not available on your development machine:

### Option 1: C++ Simulation Only

Using AMD's open-source HLS headers:

```bash
git clone https://github.com/Xilinx/HLS_arbitrary_Precision_Types
cd refit-main/hls/top
g++ -std=c++17 -DUSE_PLACEHOLDER_WEIGHTS \
    -I../common \
    -isystem /path/to/HLS_arbitrary_Precision_Types/include \
    esn_top.cpp esn_top_test.cpp -o test
./test
```

This validates logic but **does not generate RTL**.

### Option 2: Use UCI EECS Servers

```bash
ssh <username>@doheny.eecs.uci.edu
# or balboa.eecs.uci.edu

# Vitis 2023.1 available (not 2026.1)
source /tools/Xilinx/Vitis/2023.1/settings64.sh
# Adjust Tcl scripts for 2023.1 syntax differences
```

**Note**: Results must be labeled "Vitis 2023.1" if using older version.

### Option 3: Remote Desktop / Lab Machine

Use lab computers with Vitis installed or set up Windows Remote Desktop to a machine with sufficient resources.

## Recommendations

1. **Synthesize often**: Run `csynth_design` frequently to catch timing issues early
2. **Start simple**: Get a minimal design working before optimizing
3. **Co-sim selectively**: Only run full co-simulation on final versions
4. **Save reports**: Copy `.rpt` files to `results/reports/` for documentation
5. **Version control**: Commit working Tcl scripts before changes

## Performance Targets

- **Latency**: ~130-150 cycles/window @ 100 MHz = 1.3-1.5 ms
- **Throughput**: ~650k-750k windows/s (if II=1)
- **Resources**: <20% LUT, <15% BRAM, ~10% DSP

Adjust based on actual synthesis results.

## Next Steps

Once HLS synthesis succeeds:
1. Review reports, record metrics for final report
2. Proceed to Vivado bitstream generation (see `vivado/README.md`)
3. Deploy to KR260 and measure on-board performance
