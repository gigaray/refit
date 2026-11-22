# ReFIT HLS Top-Level Synthesis Script
# Vitis HLS 2026.1

# Project settings
set proj_name "esn_top"
set proj_dir "../../build/hls_top"
set part "xck26-sfvc784-2LV-c"
set clk_period 10.0

# Source files (absolute paths: Vitis 2026.1 csim can silently skip relative add_files)
set here [file dirname [file normalize [info script]]]
set src_files [list \
    [file join $here esn_top.cpp] \
    [file normalize [file join $here .. readout readout_kernel.cpp]] \
]

set tb_files [list \
    [file join $here esn_top_test.cpp] \
]
# Real weights + golden check: run_golden.tcl (task 3.6). This script keeps the placeholder (zero) weights.

# Create project
open_project -reset $proj_dir/$proj_name

# Add design files
add_files $src_files -cflags "-std=c++11 -DUSE_PLACEHOLDER_WEIGHTS -I[file normalize [file join $here .. common]]"

# Add testbench files
add_files -tb $tb_files -cflags "-std=c++11 -DUSE_PLACEHOLDER_WEIGHTS -I[file normalize [file join $here .. common]]"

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

# Export RTL (for Vivado integration)
# Uncomment when synthesis passes:
# puts "=== Export RTL ==="
# export_design -format ip_catalog -output ${proj_dir}/${proj_name}_ip

puts "=== HLS Flow Complete ==="
puts "Reports: ${proj_dir}/${proj_name}/solution1/syn/report/"
puts "IP: ${proj_dir}/${proj_name}_ip/"

exit
