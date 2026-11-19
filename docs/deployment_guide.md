# Deployment Guide: KR260 Board Bring-Up and Testing

Complete guide for deploying the ESN accelerator to the AMD Kria KR260 robotics starter kit.

## Table of Contents

1. [Hardware Setup](#hardware-setup)
2. [Board Preparation](#board-preparation)
3. [Bitstream Deployment](#bitstream-deployment)
4. [Running Tests](#running-tests)
5. [Performance Measurement](#performance-measurement)
6. [Troubleshooting](#troubleshooting)

## Hardware Setup

### What You Need

- **AMD Kria KR260 Robotics Starter Kit**
  - Part: xck26-sfvc784-2LV-c (Kria K26 SOM)
  - Board: kr260_som
- **Power supply**: 12V DC, ≥3A (included with kit)
- **MicroSD card**: 16GB+ (Class 10 or better)
- **Network**: Ethernet cable or USB-Ethernet adapter
- **Optional**: USB-UART adapter for serial console

### Physical Connections

```
KR260 Board Layout:
  ┌─────────────────────────┐
  │  [microSD]       [USB-A]│
  │                         │
  │  [Ethernet]     [UART] │
  │                         │
  │  [DC Power]     [USB-C] │
  └─────────────────────────┘
```

1. Insert microSD card (with Ubuntu image)
2. Connect Ethernet to local network
3. Connect power (board will auto-boot)
4. Optional: Connect USB-UART for console (115200 baud, 8N1)

### Board Indicators

- **Green LED**: Power good
- **Blue LED**: FPGA configured
- **Orange LED**: Boot in progress

## Board Preparation

### Initial Setup

#### Option A: Pre-Built Ubuntu Image

```bash
# Download Canonical Ubuntu 22.04 for KR260
# From: https://ubuntu.com/download/amd

# Flash to microSD (Linux)
sudo dd if=ubuntu-22.04-kr260.img of=/dev/sdX bs=4M status=progress
sync

# Flash to microSD (Windows)
# Use Rufus or Win32DiskImager
```

#### Option B: From Scratch

Follow AMD's official guide: [Kria KR260 Getting Started](https://www.xilinx.com/products/som/kria/kr260-robotics-starter-kit/getting-started.html)

### First Boot

```bash
# Find board IP (check router DHCP table or use serial console)
# Default hostname: ubuntu

ssh ubuntu@<ip-address>
# Default password: ubuntu (will prompt to change)

# Update system
sudo apt update && sudo apt upgrade -y

# Install dependencies
sudo apt install -y \
    build-essential \
    device-tree-compiler \
    python3-pip \
    git

# Install FPGA utilities
sudo apt install -y xlnx-firmware fpga-manager-util
```

### FPGA Manager Check

```bash
# Verify FPGA manager is present
cat /sys/class/fpga_manager/fpga0/state
# Should show: "operating" or "idle"

# Check loaded firmware
sudo xmutil listapps
```

## Bitstream Deployment

### Method 1: Direct Loading (Quick Test)

```bash
# On development machine, copy bitstream
scp vivado/build/refit_esn.runs/impl_1/esn_system_wrapper.bit ubuntu@kr260:~/

# On KR260
ssh ubuntu@kr260
sudo fpgautil -b esn_system_wrapper.bit

# Verify
cat /sys/class/fpga_manager/fpga0/state  # Should be "operating"
dmesg | grep fpga  # Check for errors
```

### Method 2: Kria App (Persistent)

Package as a Kria accelerated application for persistent installation:

```bash
# Create app structure
mkdir -p esn_accel/bitstream
cp esn_system_wrapper.bit esn_accel/bitstream/
cp esn_system.hwh esn_accel/

# Create shell.json
cat > esn_accel/shell.json <<EOF
{
    "shell_type": "XRT_FLAT",
    "num_slots": "1",
    "hw_version": "1.0"
}
EOF

# Package
tar -czf esn_accel.tar.gz esn_accel/

# Copy to KR260
scp esn_accel.tar.gz ubuntu@kr260:/tmp/

# On KR260, install
ssh ubuntu@kr260
cd /tmp
sudo tar -xzf esn_accel.tar.gz -C /lib/firmware/xilinx/

# Load
sudo xmutil loadapp esn_accel

# Verify
sudo xmutil listapps
# Should show esn_accel [active]
```

### Method 3: PYNQ (Alternative)

If using PYNQ framework:

```python
from pynq import Overlay

# Load bitstream
overlay = Overlay("esn_system_wrapper.bit")

# Access accelerator
esn_accel = overlay.esn_accelerator_0
```

## Running Tests

### Deploy Host Software

```bash
# Build on development machine
cd host
make arm

# Copy to KR260
scp test_accel_arm ubuntu@kr260:~/
scp -r ../artifacts ubuntu@kr260:~/  # If testing with real data

# SSH to board
ssh ubuntu@kr260
```

### Synthetic Test

```bash
# Basic functionality test
sudo ./test_accel_arm 0xA0000000

# Expected output:
# ReFIT ESN FPGA Accelerator Test
# Initializing accelerator at 0xA0000000...
# Accelerator initialized successfully
# === Synthetic Data Test ===
# Predicted class: X (CLASS_NAME)
# Logits: [...]
# === TEST PASSED ===
```

### Golden Vector Test

```bash
# Validate against Python reference
sudo ./test_accel_arm 0xA0000000 golden ../artifacts/esn/golden

# Compares:
# - State after step 1
# - Final state
# - Logits
# - Predicted class
```

### Performance Benchmark

```bash
# Run 1000 inferences
sudo ./test_accel_arm 0xA0000000 benchmark 1000

# Expected output:
# === Performance Benchmark ===
# Iterations: 1000
# Results (average over 1000 iterations):
#   Transfer in:  0.XXX ms
#   Kernel exec:  X.XXX ms
#   Transfer out: 0.XXX ms
#   Total:        X.XXX ms
#   Throughput:   XXX windows/s
#   MACs/window:  573440 (0.573 MMAC)
#   Estimated MMAC/s: XXX
```

## Performance Measurement

### Latency Measurement

Three latency metrics:
1. **Transfer in**: CPU→FPGA data transfer
2. **Kernel exec**: FPGA computation time (pure accelerator)
3. **Transfer out**: FPGA→CPU result transfer

Record all three for DC comparison table.

### Throughput Measurement

```bash
# Sustained throughput over 10 seconds
sudo ./test_accel_arm 0xA0000000 benchmark 10000
```

Record windows/second for comparison.

### Power Measurement

#### Option A: On-Board Sensors

```bash
# Check available sensors
sensors

# Monitor power during inference
watch -n 0.1 sensors
```

#### Option B: External Measurement

Use a power meter between wall and PSU:
1. Measure idle power
2. Run continuous inference: `while true; do sudo ./test_accel_arm 0xA0000000; done`
3. Measure active power
4. Compute: Dynamic power = Active - Idle

#### Option C: Vivado Power Report

Use post-implementation power estimate from `vivado/reports/post_impl_power.rpt`.

**Note**: Mark as "estimated" vs "measured".

### Resource Utilization

From Vivado implementation report:

```bash
# Copy from development machine
cat vivado/build/reports/post_impl_util.rpt

# Record:
# - LUT used / available
# - FF used / available
# - BRAM used / available
# - DSP used / available
```

## Comparison with RC-ARM

Run identical benchmark on ARM cores for comparison:

```bash
# Build RC-ARM
cd arm
make arm
scp test_esn_arm_arm ubuntu@kr260:~/

# On KR260, benchmark ARM
./test_esn_arm_arm benchmark 1000

# Record:
# - Per-window latency
# - Throughput
# - Compare with RC-FPGA
```

### Expected Speedup

Estimate: FPGA should be 5-20× faster than ARM for MAC-heavy operations.

Actual speedup depends on:
- Memory bandwidth (if memory-bound)
- Parallelism (DSP utilization)
- Overhead (transfer time)

## Data Collection for Report

### Table: Deployment Comparison (DC)

| Metric | RC-x86 (Python) | RC-ARM (C++) | RC-FPGA (HLS) |
|--------|-----------------|--------------|---------------|
| Platform | Dev PC | KR260 ARM | KR260 PL |
| Language | Python | C++ | HLS C++ |
| Per-window latency (ms) | X | Y | Z |
| Throughput (win/s) | X | Y | Z |
| Power (W) | - | X | Y |
| Energy/window (mJ) | - | X | Y |
| LUT | - | - | X |
| FF | - | - | X |
| BRAM | - | - | X |
| DSP | - | - | X |
| Clock (MHz) | - | - | 100 |
| MACs/window | 573440 | 573440 | 573440 |

### Accuracy Validation

```bash
# Test on first N golden vectors
for i in {0..63}; do
    sudo ./test_accel_arm 0xA0000000 golden ../artifacts/esn/golden/window_$i
done

# Count matches
# Report: "X/64 predictions match golden vectors"
# Must be ≥99% per spec section 6
```

## Troubleshooting

### Bitstream Won't Load

```bash
# Check FPGA state
cat /sys/class/fpga_manager/fpga0/state

# If "write_complete_err":
dmesg | grep fpga  # Check error message

# Common issues:
# - Wrong .bit file (rebuilt for wrong part)
# - Corrupted file transfer (check SHA256)
# - PL power issue (check rails: cat /sys/kernel/debug/regulator/<rail>/voltage)
```

Solution: Rebuild bitstream for correct part `xck26-sfvc784-2LV-c`.

### Host Software Can't Access Accelerator

```bash
# Check /dev/mem permissions
ls -l /dev/mem
# Should be: crw-r----- root kmem

# Run with sudo or add user to kmem group
sudo usermod -a -G kmem $USER
# Log out and back in

# Verify base address
# Check Vivado Address Editor: should match 0xA0000000 in code
```

### Results Don't Match Golden Vectors

**Causes**:
1. Fixed-point quantization error (expected, small)
2. Wrong input normalization
3. Wrong weight loading
4. HLS/RTL co-simulation mismatch

**Debug**:
```bash
# Dump intermediate results
# Modify test_accel.cpp to print state after step 1
# Compare with golden/state_step1.bin
```

### Low Performance / High Latency

**Check**:
1. PL clock frequency: `cat /sys/kernel/debug/clk/pl0_ref/clk_rate` (should be 100 MHz)
2. Memory bandwidth: Use `iperf` or `memtester`
3. Polling overhead: Consider interrupt-driven completion

**Optimization**:
- Increase HLS pipelining (reduce II)
- Use DMA instead of register-based transfer
- Batch multiple windows

### Board Freezes During Test

**Cause**: Likely memory access violation or power issue.

**Debug**:
1. Check serial console for kernel panic
2. Verify address map (Vivado Address Editor)
3. Check PL power rails stable during operation
4. Reduce clock frequency to 80 MHz

## Best Practices

1. **Always use sudo** for `/dev/mem` access
2. **Reset between runs**: Reload bitstream to clear state
3. **Monitor temperature**: `cat /sys/class/thermal/thermal_zone*/temp`
4. **Save results**: Redirect output to file: `sudo ./test_accel_arm ... | tee results.txt`
5. **Version everything**: Record Vivado version, Ubuntu version, tool versions

## Next Steps

1. Complete DC comparison measurements
2. Generate figures (latency bar chart, throughput comparison)
3. Write results section of final report
4. Prepare demo for presentation

## Remote Access (Optional)

For persistent access:

```bash
# Set static IP (edit /etc/netplan/01-netcfg.yaml)
network:
  version: 2
  ethernets:
    eth0:
      addresses: [192.168.1.100/24]
      gateway4: 192.168.1.1
      nameservers:
        addresses: [8.8.8.8]

sudo netplan apply

# Set hostname
sudo hostnamectl set-hostname kr260-refit

# Add to ~/.ssh/config on dev machine
Host kr260
    HostName 192.168.1.100
    User ubuntu
    ForwardX11 yes

# Now: ssh kr260
```

## Safety Notes

- **Never hot-swap power** (can damage SOM)
- **ESD precautions** (ground yourself before touching board)
- **Cooling**: Ensure adequate airflow (SOM can get hot under load)
- **Backup SD card** before experiments (image it with `dd`)
