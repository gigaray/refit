# ReFIT HLS Top-Level Synthesis Script
# Vitis HLS 2026.1

# Project settings
# Paths are relative to this script, so it works from any working directory.
set here [file dirname [file normalize [info script]]]
set repo [file normalize [file join $here .. ..]]
set proj_name "esn_top"
set proj_dir [file join $repo build hls_top]
set part "xck26-sfvc784-2LV-c"
set clk_period 10.0

# Weights compiled into the IP: <model_dir>/weights_fixed.h from python/export.py.
# Default is the RNN; for the ESN set REFIT_MODEL_DIR=<repo>/artifacts/esn/a1-32 (or esn/a1-64).
set model_dir [file join $repo artifacts rnn]
if {[info exists ::env(REFIT_MODEL_DIR)]} { set model_dir [file normalize $::env(REFIT_MODEL_DIR)] }
set cflags "-std=c++14 -I[file join $repo hls common] -I$model_dir"
puts "=== esn_top IP with weights from $model_dir ==="

# Source files (absolute paths: Vitis 2026.1 csim can silently skip relative add_files)
set src_files [list \
    [file join $here esn_top.cpp] \
    [file normalize [file join $here .. readout readout_kernel.cpp]] \
]

set tb_files [list \
    [file join $here esn_top_test.cpp] \
]
# Bit-exact golden check of the same build: run_golden.tcl (task 3.6).

# Create project
open_project -reset [file join $proj_dir $proj_name]

# Add design files
add_files $src_files -cflags $cflags

# Add testbench files
add_files -tb $tb_files -cflags $cflags

# Set top function
set_top esn_accelerator

# Create solution
open_solution -reset "solution1"
set_part $part
create_clock -period $clk_period -name default

# Configuration
config_compile -pipeline_loops 0
config_interface -m_axi_latency 64
config_rtl -reset all -reset_level low

# Run C simulation
puts "=== C Simulation ==="
csim_design -clean

# Run synthesis
puts "=== C Synthesis ==="
csynth_design

# Run co-simulation (RTL verification)
# Uncomment when ready for full verification:
# puts "=== Co-Simulation ==="
# cosim_design -trace_level all

# Export RTL (for Vivado integration). The unpacked IP lands in
# build/hls_top/esn_top/solution1/impl/ip, which vivado/create_block_design.tcl uses as its IP repo.
puts "=== Export RTL ==="
export_design -format ip_catalog -output [file join $proj_dir esn_top_ip.zip]

puts "=== HLS Flow Complete ==="
puts "Reports: ${proj_dir}/${proj_name}/solution1/syn/report/"
puts "IP: ${proj_dir}/${proj_name}_ip/"

exit
