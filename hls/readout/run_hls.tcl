# ReFIT readout kernel: csim -> csynth -> cosim, one project per pragma variant.
# Vitis HLS 2026.1, part xck26-sfvc784-2LV-c, 100 MHz.
#
# Run from this directory with the Vitis environment set up:
#   vitis-run --mode hls --tcl run_hls.tcl
# Optional environment variables:
#   REFIT_MODEL_DIR   model artifacts dir (default: <repo>/artifacts/rnn)
#   READOUT_VARIANTS  space-separated variant list (default: "0 1 2")
# Output: <repo>/build/hls_readout/readout_v<N>/

set here [file dirname [file normalize [info script]]]
set repo [file normalize [file join $here .. ..]]

set model_dir [file join $repo artifacts rnn]
if {[info exists ::env(REFIT_MODEL_DIR)]} { set model_dir [file normalize $::env(REFIT_MODEL_DIR)] }
set variants {0 1 2}
if {[info exists ::env(READOUT_VARIANTS)]} { set variants $::env(READOUT_VARIANTS) }

set part "xck26-sfvc784-2LV-c"
set clk_period 10.0
set build_dir [file join $repo build hls_readout]
file mkdir $build_dir

foreach v $variants {
    puts "=== readout variant $v (model dir $model_dir) ==="
    set cflags "-std=c++14 -DREADOUT_VARIANT=$v"

    open_project -reset [file join $build_dir readout_v$v]
    add_files [file join $here readout_kernel.cpp] -cflags $cflags
    add_files -tb [file join $here readout_tb.cpp] -cflags $cflags
    set_top readout_kernel

    open_solution -reset solution1
    set_part $part
    create_clock -period $clk_period -name default

    csim_design -argv $model_dir
    csynth_design
    cosim_design -argv $model_dir

    close_project
}

puts "Reports: $build_dir/readout_v<N>/solution1/{syn,sim}/report/"
exit
