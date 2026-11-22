# tanh_lut() synthesis check (plan task 3.1) and an hls::tanh comparison.
# Vitis HLS 2026.1, part xck26-sfvc784-2LV-c, 100 MHz. Run from this directory:
#   vitis-run --mode hls --tcl run_hls.tcl
# Output: build/hls_tanh/tanh_lut/ (csim, csynth, cosim) and build/hls_tanh/tanh_hls/ (csynth only).

set build_dir [file normalize "../../../build/hls_tanh"]
set part "xck26-sfvc784-2LV-c"
set clk_period 10.0

# 1. tanh_lut() from refit_common.h: one pipelined instance, accum_t in, state_t out
open_project -reset $build_dir/tanh_lut
add_files [file normalize tanh_top.cpp] -cflags "-std=c++14"
add_files -tb [file normalize tanh_test.cpp] -cflags "-std=c++14"
set_top tanh_top
open_solution -reset solution1
set_part $part
create_clock -period $clk_period -name default
csim_design
csynth_design
cosim_design -argv quick
close_project

# 2. hls::tanh (CORDIC) on the same types, synthesis estimate only
open_project -reset $build_dir/tanh_hls
add_files [file normalize tanh_top.cpp] -cflags "-std=c++14 -DWITH_HLS_TANH"
set_top tanh_hls_top
open_solution -reset solution1
set_part $part
create_clock -period $clk_period -name default
csynth_design
close_project

exit
