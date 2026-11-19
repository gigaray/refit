# ReFIT Vivado Constraints
# Timing and placement constraints for KR260 ESN accelerator

# ============================================================================
# Clock Constraints
# ============================================================================

# PL clock from PS (100 MHz)
create_clock -period 10.000 -name pl_clk0 [get_pins */zynq_ultra_ps_e_0/pl_clk0]

# Constrain clock uncertainty
set_clock_uncertainty 0.1 [get_clocks pl_clk0]

# ============================================================================
# Input/Output Delays
# ============================================================================

# AXI interface timing (relative to pl_clk0)
set_input_delay -clock pl_clk0 2.0 [all_inputs]
set_output_delay -clock pl_clk0 2.0 [all_outputs]

# ============================================================================
# False Paths
# ============================================================================

# Asynchronous reset paths
set_false_path -from [get_pins */proc_sys_reset_0/PR/peripheral_aresetn]

# ============================================================================
# Multi-Cycle Paths (if needed)
# ============================================================================

# Uncomment if ESN accelerator has multi-cycle paths
# set_multicycle_path -setup 2 -from [get_pins ...] -to [get_pins ...]
# set_multicycle_path -hold 1 -from [get_pins ...] -to [get_pins ...]

# ============================================================================
# Physical Constraints (KR260-specific)
# ============================================================================

# No external I/O constraints needed (PS-PL only)
# Add here if using PL GPIO, sensors, or other external interfaces

# ============================================================================
# Power Optimization
# ============================================================================

# Enable power optimization
set_property POWER_OPT_DESIGN.IS_ENABLED true [current_design]

# ============================================================================
# Notes
# ============================================================================

# Timing closure tips:
# - Target: Meet timing at 100 MHz (10 ns period)
# - If failing: Try PERFORMANCE_OPTIMIZED synthesis strategy
# - If still failing: Consider reducing clock to 80-90 MHz
# - Pipeline critical paths in HLS (increase II if needed)

# Resource optimization:
# - BRAM: Keep weight storage under ~50% of available
# - DSP: ~64-128 DSPs for MAC operations
# - LUT/FF: Aim for <30% utilization for routing
