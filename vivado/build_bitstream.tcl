# ReFIT Vivado Bitstream Build Script
# Automated synthesis, implementation, and bitstream generation

# Paths are relative to this script, so it works from any working directory.
set repo [file normalize [file join [file dirname [file normalize [info script]]] ..]]
set proj_dir [file join $repo build vivado]
set proj_name "refit_esn"

file mkdir [file join $proj_dir reports]
puts "=== Opening ReFIT ESN Project ==="
open_project ${proj_dir}/${proj_name}.xpr

# Open block design
open_bd_design ${proj_dir}/${proj_name}.srcs/sources_1/bd/esn_system/esn_system.bd

# Generate HDL wrapper
puts "=== Generating HDL Wrapper ==="
set wrapper_path [make_wrapper -files [get_files ${proj_dir}/${proj_name}.srcs/sources_1/bd/esn_system/esn_system.bd] -top]
add_files -norecurse $wrapper_path
update_compile_order -fileset sources_1

# Set top module
set_property top esn_system_wrapper [current_fileset]

# Run synthesis
puts "=== Running Synthesis ==="
reset_run synth_1
launch_runs synth_1 -jobs 8
wait_on_run synth_1

# Check synthesis results
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
    puts "ERROR: Synthesis failed"
    exit 1
}

puts "Synthesis complete"
open_run synth_1
report_utilization -file ${proj_dir}/reports/post_synth_util.rpt
report_timing_summary -file ${proj_dir}/reports/post_synth_timing.rpt

# Run implementation
puts "=== Running Implementation ==="
reset_run impl_1
launch_runs impl_1 -jobs 8
wait_on_run impl_1

# Check implementation results
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    puts "ERROR: Implementation failed"
    exit 1
}

puts "Implementation complete"
open_run impl_1
report_utilization -hierarchical -file ${proj_dir}/reports/post_impl_util.rpt
report_timing_summary -file ${proj_dir}/reports/post_impl_timing.rpt
report_power -file ${proj_dir}/reports/post_impl_power.rpt

# Generate bitstream
puts "=== Generating Bitstream ==="
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1

# XSA with the bitstream, for generating the device-tree overlay (board/kria_app/refit_esn.dtso)
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} { puts "ERROR: write_bitstream failed"; exit 1 }
write_hw_platform -fixed -include_bit -force -file [file join $proj_dir refit_esn.xsa]
puts "=== Build Complete ==="
puts "Bitstream: ${proj_dir}/${proj_name}.runs/impl_1/esn_system_wrapper.bit"
puts "Reports: ${proj_dir}/reports/"
puts ""
puts "To program the KR260:"
puts "  1. Copy .bit and .hwh files to the board"
puts "  2. Load with xmutil or PYNQ"
puts "  3. Run host driver: sudo ./test_accel_arm 0xA0000000"
