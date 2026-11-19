# Vivado Project for ReFIT ESN Accelerator

Vivado block design and bitstream generation for the AMD Kria KR260.

## Overview

Creates a Zynq UltraScale+ system integrating:
- **PS (Processing System)**: ARM Cortex-A53 cores running Linux
- **PL (Programmable Logic)**: ESN accelerator IP from HLS
- **AXI Interconnect**: PS-PL communication via memory-mapped registers

## Files

- `create_block_design.tcl` - Automated block design creation
- `build_bitstream.tcl` - Full synthesis → bitstream flow
- `constraints.xdc` - Timing and placement constraints
- `README.md` - This file

## Prerequisites

- **AMD Vivado 2026.1** installed (with Vitis HLS)
- **License**: Vivado Basic Tier (Node Locked) for KR260
  - Part: `xck26-sfvc784-2LV-c`
  - Board: `xilinx.com:kr260_som:part0:1.1`
- **HLS IP**: ESN accelerator synthesized and exported
  - Location: `../../build/hls_top/esn_top_ip/`
  - Generate with: `cd ../hls/top && vitis-run --mode hls --tcl run_hls.tcl`

## Workflow

### 1. Export HLS IP (One-Time)

```bash
cd ../hls/top
source /tools/Xilinx/Vitis/2026.1/settings64.sh  # or settings64.bat on Windows
vitis-run --mode hls --tcl run_hls.tcl

# Verify IP was exported
ls ../../build/hls_top/esn_top_ip/
```

### 2. Create Block Design

```bash
cd vivado
vivado -mode batch -source create_block_design.tcl
```

This creates:
- Zynq UltraScale+ MPSoC with PL clock enabled (100 MHz)
- ESN accelerator IP instance
- AXI interconnect for PS-PL communication
- Address assignment (accelerator at 0xA0000000)

### 3. Build Bitstream

#### Option A: Automated (Batch Mode)

```bash
vivado -mode batch -source build_bitstream.tcl
```

Runs synthesis → implementation → bitstream generation.
Takes 30-60 minutes depending on machine.

#### Option B: Interactive (GUI)

```bash
vivado ../../build/vivado/refit_esn.xpr
```

In Vivado GUI:
1. Generate Block Design: Flow Navigator → Generate Block Design
2. Create HDL Wrapper: Right-click block design → Create HDL Wrapper
3. Run Synthesis: Flow Navigator → Run Synthesis
4. Run Implementation: Flow Navigator → Run Implementation
5. Generate Bitstream: Flow Navigator → Generate Bitstream

### 4. Deploy to KR260

```bash
# Copy bitstream and hardware handoff
scp ../../build/vivado/refit_esn.runs/impl_1/esn_system_wrapper.bit ubuntu@kr260:/home/ubuntu/
scp ../../build/vivado/refit_esn.gen/sources_1/bd/esn_system/hw_handoff/esn_system.hwh ubuntu@kr260:/home/ubuntu/

# SSH to board
ssh ubuntu@kr260

# Load bitstream
sudo xmutil loadapp esn_system  # If packaged as Kria app
# or
sudo fpgautil -b esn_system_wrapper.bit  # Direct loading

# Verify programming
cat /sys/class/fpga_manager/fpga0/state  # Should show "operating"
```

## Block Design Architecture

```
┌─────────────────────────────────────────┐
│   Zynq UltraScale+ MPSoC (PS)           │
│   - ARM Cortex-A53 (4 cores)            │
│   - DDR4 memory controller              │
│   - AXI master interface (HPM0_FPD)     │
└───────────────┬─────────────────────────┘
                │ AXI4 (32-bit)
                │
        ┌───────▼────────┐
        │ AXI Interconnect│
        └───────┬────────┘
                │
        ┌───────▼────────────────────┐
        │  ESN Accelerator IP (PL)   │
        │  - Reservoir kernel         │
        │  - Readout kernel           │
        │  - Control registers        │
        │  - 100 MHz clock            │
        └────────────────────────────┘
```

## Address Map

| Component | Base Address | Range | Access |
|-----------|--------------|-------|--------|
| ESN Accelerator | 0xA0000000 | 64KB | R/W |

Registers within accelerator (offsets from base):
- 0x00: Control (W)
- 0x04: Status (R)
- 0x08: Input address (W)
- 0x0C: Output address (W)
- 0x10: Predicted class (R)

## Clock Configuration

- **PS clock**: 1.2 GHz (fixed by board design)
- **PL clock (pl_clk0)**: 100 MHz
  - Configurable in Zynq IP settings
  - 100 MHz provides good balance (timing closure + performance)
  - Can reduce to 80-90 MHz if timing fails

## Resource Estimates

For ESN (N_h=64, T=128) at 100 MHz:

| Resource | Estimate | Available (KR260) | Utilization |
|----------|----------|-------------------|-------------|
| LUT | 10k-20k | 117,120 | 10-20% |
| FF | 10k-20k | 234,240 | 5-10% |
| BRAM | 10-20 | 144 | 7-14% |
| DSP | 64-128 | 1,248 | 5-10% |

Actual values depend on HLS optimizations (pipelining, unrolling, partitioning).

## Timing Targets

- **Target clock**: 100 MHz (10 ns period)
- **Slack target**: Positive slack (>0.5 ns)
- **Critical paths**: Typically in MAC operations or state updates

If timing fails:
1. Check HLS reports for high-latency operations
2. Increase II (initiation interval) in HLS pragmas
3. Reduce PL clock to 80-90 MHz
4. Use PERFORMANCE_OPTIMIZED synthesis strategy

## Power Estimation

Post-implementation power report includes:
- **Static power**: ~2-3 W (PS + PL quiescent)
- **Dynamic power**: Depends on accelerator activity
- **Total**: Estimate 4-6 W during inference

Compare with RC-ARM power (measure at wall with power meter).

## Reports

After build, check:
- `../../build/vivado/reports/post_synth_util.rpt` - Post-synthesis utilization
- `../../build/vivado/reports/post_impl_util.rpt` - Post-implementation utilization
- `../../build/vivado/reports/post_impl_timing.rpt` - Timing summary (slack)
- `../../build/vivado/reports/post_impl_power.rpt` - Power estimate

Copy relevant sections to `results/reports/` for the final report.

## Kria App Packaging (Optional)

To package as a Kria accelerated application:

```bash
# Create app directory structure
mkdir -p kria_app/esn_accel
cp bitstream.bit kria_app/esn_accel/
cp esn_system.hwh kria_app/esn_accel/
cp shell.json kria_app/esn_accel/

# Package
xmutil build -a esn_accel -d kria_app/

# Deploy to /lib/firmware/xilinx/ on KR260
```

Allows loading with `xmutil loadapp esn_accel`.

## Troubleshooting

### HLS IP Not Found

```
ERROR: Cannot find HLS IP at ../../build/hls_top/esn_top_ip/
```

**Solution**: Run HLS synthesis and export first:
```bash
cd ../hls/top
vitis-run --mode hls --tcl run_hls.tcl
```

### Timing Violations

```
ERROR: Timing constraints are not met
```

**Solution**:
1. Review timing report: `post_impl_timing.rpt`
2. Identify critical paths
3. Either:
   - Reduce PL clock frequency (e.g., 80 MHz)
   - Adjust HLS pragmas (increase II, pipeline more)
   - Use different synthesis strategy

### Out of Resources

```
ERROR: [Place 30-494] The design is too large for the device and packing failed
```

**Solution**:
- Reduce N_h (number of neurons) for testing
- Optimize HLS: reduce array partitioning, share resources
- Check for unintended logic replication

### Bitstream Loading Fails

```
ERROR: Cannot load bitstream
```

**Solution**:
- Check file transfer (correct .bit file)
- Verify PL power is enabled: `cat /sys/class/fpga_manager/fpga0/state`
- Try direct load: `sudo fpgautil -b bitstream.bit`
- Check dmesg for errors: `dmesg | grep fpga`

## Current Status

✅ **Created:**
- Block design Tcl script (PS + PL + interconnect)
- Automated build flow
- Timing constraints
- Documentation

❌ **Blocked on:**
- HLS IP synthesis (needs reservoir + readout kernels from teammates)
- Actual hardware testing (requires board access and bitstream)

The Vivado project is ready to build once the HLS IP is available.

## Next Steps

1. **Wait for HLS**: Teammates complete `hls/reservoir/` and `hls/readout/`
2. **Synthesize HLS top**: Run `hls/top/run_hls.tcl` to export IP
3. **Build bitstream**: Run `vivado -mode batch -source build_bitstream.tcl`
4. **Deploy to KR260**: Copy bitstream and test with host driver
5. **Measure performance**: Record latency, throughput, power for DC comparison
