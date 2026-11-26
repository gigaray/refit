# ReFIT Vivado Block Design Creation Script
# Creates Zynq UltraScale+ block design with ESN accelerator IP for KR260

# Project settings
# Paths are relative to this script, so it works from any working directory.
set repo [file normalize [file join [file dirname [file normalize [info script]]] ..]]
set proj_name "refit_esn"
set proj_dir [file join $repo build vivado]
set part "xck26-sfvc784-2LV-c"
set board_part "xilinx.com:kr260_som:part0:1.1"

# HLS IP location (unpacked by export_design in hls/top/run_hls.tcl)
set hls_ip_repo [file join $repo build hls_top esn_top solution1 impl ip]
if {![file exists [file join $hls_ip_repo component.xml]]} {
    error "HLS IP not found at $hls_ip_repo. Run hls/top/run_hls.tcl first (it synthesizes and exports the IP)."
}

puts "=== Creating ReFIT ESN Block Design ==="
puts "Part: $part"
puts "Board: $board_part"

# Create project
create_project $proj_name $proj_dir -part $part -force
set_property board_part $board_part [current_project]

# Add HLS IP repository
set_property ip_repo_paths $hls_ip_repo [current_project]
update_ip_catalog

# Create block design
create_bd_design "esn_system"

# ============================================================================
# Add Zynq UltraScale+ MPSoC IP
# ============================================================================

puts "Adding Zynq UltraScale+ MPSoC..."
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 zynq_ultra_ps_e_0

# Apply KR260 board preset
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH {32} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {64} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__SRCSEL {IOPLL} \
] [get_bd_cells zynq_ultra_ps_e_0]

# Enable PL clock
set_property -dict [list CONFIG.PSU__FPGA_PL0_ENABLE {1}] [get_bd_cells zynq_ultra_ps_e_0]

# ============================================================================
# Add ESN Accelerator IP (from HLS)
# ============================================================================

puts "Adding ESN accelerator IP..."

# Check if HLS IP exists
if {[file exists $hls_ip_repo]} {
    # Create ESN accelerator instance
    create_bd_cell -type ip -vlnv xilinx.com:hls:esn_accelerator:1.0 esn_accelerator_0

    # Configure accelerator (if parameters exist)
    # set_property -dict [list ...] [get_bd_cells esn_accelerator_0]
} else {
    puts "WARNING: HLS IP not found at $hls_ip_repo"
    puts "Run HLS synthesis and export first: cd hls/top && vitis-run --mode hls --tcl run_hls.tcl"
    puts "Creating placeholder AXI slave for demonstration..."

    # Create placeholder AXI GPIO for testing
    create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 esn_accelerator_placeholder
    set_property -dict [list CONFIG.C_GPIO_WIDTH {32}] [get_bd_cells esn_accelerator_placeholder]
}

# ============================================================================
# Add AXI Interconnects
# ============================================================================

puts "Adding AXI interconnects..."

# GP interconnect: PS master to accelerator control (s_axilite)
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_interconnect_gp
set_property -dict [list \
    CONFIG.NUM_MI {1} \
    CONFIG.NUM_SI {1} \
] [get_bd_cells axi_interconnect_gp]

# HP interconnect: Accelerator m_axi masters to PS HP0 slave (DDR access)
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_interconnect_hp
set_property -dict [list \
    CONFIG.NUM_MI {1} \
    CONFIG.NUM_SI {2} \
] [get_bd_cells axi_interconnect_hp]

# ============================================================================
# Add Processor System Reset
# ============================================================================

puts "Adding reset controller..."
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 proc_sys_reset_0

# ============================================================================
# Make connections
# ============================================================================

puts "Connecting components..."

# Clock connections - all to PL clock 0 (100 MHz)
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] \
               [get_bd_pins zynq_ultra_ps_e_0/maxihpm0_fpd_aclk] \
               [get_bd_pins zynq_ultra_ps_e_0/saxihp0_fpd_aclk] \
               [get_bd_pins axi_interconnect_gp/ACLK] \
               [get_bd_pins axi_interconnect_gp/S00_ACLK] \
               [get_bd_pins axi_interconnect_gp/M00_ACLK] \
               [get_bd_pins axi_interconnect_hp/ACLK] \
               [get_bd_pins axi_interconnect_hp/S00_ACLK] \
               [get_bd_pins axi_interconnect_hp/S01_ACLK] \
               [get_bd_pins axi_interconnect_hp/M00_ACLK] \
               [get_bd_pins proc_sys_reset_0/slowest_sync_clk]

if {[file exists $hls_ip_repo]} {
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] \
                   [get_bd_pins esn_accelerator_0/ap_clk]
} else {
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] \
                   [get_bd_pins esn_accelerator_placeholder/s_axi_aclk]
}

# Reset connections
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] \
               [get_bd_pins proc_sys_reset_0/ext_reset_in]

connect_bd_net [get_bd_pins proc_sys_reset_0/peripheral_aresetn] \
               [get_bd_pins axi_interconnect_gp/ARESETN] \
               [get_bd_pins axi_interconnect_gp/S00_ARESETN] \
               [get_bd_pins axi_interconnect_gp/M00_ARESETN] \
               [get_bd_pins axi_interconnect_hp/ARESETN] \
               [get_bd_pins axi_interconnect_hp/S00_ARESETN] \
               [get_bd_pins axi_interconnect_hp/S01_ARESETN] \
               [get_bd_pins axi_interconnect_hp/M00_ARESETN]

if {[file exists $hls_ip_repo]} {
    connect_bd_net [get_bd_pins proc_sys_reset_0/peripheral_aresetn] \
                   [get_bd_pins esn_accelerator_0/ap_rst_n]
} else {
    connect_bd_net [get_bd_pins proc_sys_reset_0/peripheral_aresetn] \
                   [get_bd_pins esn_accelerator_placeholder/s_axi_aresetn]
}

# GP AXI connections: PS master -> accelerator s_axilite control
connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_FPD] \
                    [get_bd_intf_pins axi_interconnect_gp/S00_AXI]

if {[file exists $hls_ip_repo]} {
    connect_bd_intf_net [get_bd_intf_pins axi_interconnect_gp/M00_AXI] \
                        [get_bd_intf_pins esn_accelerator_0/s_axi_control]

    # HP AXI connections: Accelerator m_axi masters -> PS HP0 slave (DDR)
    connect_bd_intf_net [get_bd_intf_pins esn_accelerator_0/m_axi_gmem0] \
                        [get_bd_intf_pins axi_interconnect_hp/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins esn_accelerator_0/m_axi_gmem1] \
                        [get_bd_intf_pins axi_interconnect_hp/S01_AXI]
    connect_bd_intf_net [get_bd_intf_pins axi_interconnect_hp/M00_AXI] \
                        [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]
} else {
    connect_bd_intf_net [get_bd_intf_pins axi_interconnect_gp/M00_AXI] \
                        [get_bd_intf_pins esn_accelerator_placeholder/S_AXI]
}

# ============================================================================
# Address assignment
# ============================================================================

puts "Assigning addresses..."
assign_bd_address

# Set accelerator base address (adjust if needed)
if {[file exists $hls_ip_repo]} {
    set_property offset 0xA0000000 [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_esn_accelerator_0_Reg}]
    set_property range 64K [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_esn_accelerator_0_Reg}]
} else {
    set_property offset 0xA0000000 [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_esn_accelerator_placeholder_Reg}]
    set_property range 64K [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_esn_accelerator_placeholder_Reg}]
}

# ============================================================================
# Validate and save
# ============================================================================

puts "Validating design..."
validate_bd_design

puts "Saving block design..."
save_bd_design
close_bd_design [get_bd_designs esn_system]

puts "=== Block Design Created Successfully ==="
puts "Design: ${proj_dir}/${proj_name}.srcs/sources_1/bd/esn_system"
puts ""
puts "Next steps:"
puts "  1. Open project in Vivado GUI: vivado ${proj_dir}/${proj_name}.xpr"
puts "  2. Generate block design: make_wrapper -top"
puts "  3. Run synthesis and implementation"
puts "  4. Generate bitstream"
puts ""
puts "Or run automated build: vivado -mode batch -source build_bitstream.tcl"
