# ReFIT top IP: end-to-end golden check (plan task 3.6), C simulation then C synthesis.
# Vitis HLS 2026.1, part xck26-sfvc784-2LV-c, 100 MHz.
#
# Run from this directory with the Vitis environment set up:
#   vitis-run --mode hls --tcl run_golden.tcl
# Optional environment variables:
#   REFIT_MODEL_DIR   model artifacts dir with weights_fixed.h and golden/fixed/ (default: <repo>/artifacts/rnn)
#   REFIT_CSYNTH      0 = C simulation only (default 1)
# Output: <repo>/build/hls_top/golden/
#
# The weights are compiled in from <model_dir>/weights_fixed.h (python/export.py), so switching to the
# ESN is REFIT_MODEL_DIR=<repo>/artifacts/esn/a1-32 (or esn/a1-64). This script runs csim (+ csynth); the
# top has ap_ctrl_hs, so C/RTL co-simulation works too (add cosim_design after csynth_design).

set here [file dirname [file normalize [info script]]]
set repo [file normalize [file join $here .. ..]]

set model_dir [file join $repo artifacts rnn]
if {[info exists ::env(REFIT_MODEL_DIR)]} { set model_dir [file normalize $::env(REFIT_MODEL_DIR)] }
set do_csynth 1
if {[info exists ::env(REFIT_CSYNTH)]} { set do_csynth $::env(REFIT_CSYNTH) }

set cflags "-std=c++14 -I[file join $repo hls common] -I$model_dir"
set build_dir [file join $repo build hls_top]
file mkdir $build_dir

puts "=== top IP golden check (model dir $model_dir) ==="
open_project -reset [file join $build_dir golden]
add_files [file join $here esn_top.cpp] -cflags $cflags
add_files [file join $repo hls readout readout_kernel.cpp] -cflags $cflags
add_files -tb [file join $here golden_tb.cpp] -cflags $cflags
set_top esn_accelerator

open_solution -reset solution1
set_part xck26-sfvc784-2LV-c
create_clock -period 10.0 -name default

csim_design -argv $model_dir
if {$do_csynth} { csynth_design }

close_project
puts "Reports: $build_dir/golden/solution1/{csim,syn}/report/"
exit
