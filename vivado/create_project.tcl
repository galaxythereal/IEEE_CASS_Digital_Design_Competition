##==============================================================================
## IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation
## Vivado Project Creation Script (TCL)
##==============================================================================
##
## Usage:
##   cd /home/galaxy/cass/vivado
##   vivado -mode batch -source create_project.tcl
##
## Or in Vivado GUI:
##   source create_project.tcl
##
## Author: IEEE CASS 2025 Competition Entry
## Date: January 2026
##==============================================================================

# Configuration - Modify these for your setup
set project_name "lenet5_cnn"
set project_dir  "./lenet5_cnn"
set rtl_dir      "../rtl"
set tb_dir       "../tb"
set constr_dir   "../constraints"
set mem_dir      "../mem"

# FPGA Part - Choose one:
# Arty A7-35T: xc7a35ticsg324-1L
# Arty A7-100: xc7a100tcsg324-1
set fpga_part    "xc7a100tcsg324-1"

# Board part (optional)
# set board_part   "digilentinc.com:arty-a7-100:part0:1.1"

##==============================================================================
## Create Project
##==============================================================================
puts "=============================================="
puts "Creating Vivado Project: $project_name"
puts "Target FPGA: $fpga_part"
puts "=============================================="

# Create project
create_project $project_name $project_dir -part $fpga_part -force

# Set project properties
set_property target_language Verilog [current_project]
set_property simulator_language Verilog [current_project]

##==============================================================================
## Add RTL Source Files
##==============================================================================
puts "Adding RTL source files..."

set rtl_files [list \
    "$rtl_dir/processing_element.v" \
    "$rtl_dir/mac_unit.v" \
    "$rtl_dir/pe_matrix_5x5.v" \
    "$rtl_dir/conv_layer.v" \
    "$rtl_dir/maxpool_layer.v" \
    "$rtl_dir/fc_layer.v" \
    "$rtl_dir/control_unit.v" \
    "$rtl_dir/uart_rx.v" \
    "$rtl_dir/uart_tx.v" \
    "$rtl_dir/lenet5_top.v" \
]

foreach file $rtl_files {
    if {[file exists $file]} {
        add_files -norecurse $file
        puts "  Added: $file"
    } else {
        puts "  WARNING: File not found - $file"
    }
}

# Set top module
set_property top lenet5_top [current_fileset]

##==============================================================================
## Add Constraint Files
##==============================================================================
puts "Adding constraint files..."

set constr_files [list \
    "$constr_dir/arty_a7.xdc" \
]

foreach file $constr_files {
    if {[file exists $file]} {
        add_files -fileset constrs_1 -norecurse $file
        puts "  Added: $file"
    } else {
        puts "  WARNING: File not found - $file"
    }
}

##==============================================================================
## Add Testbench Files (Simulation)
##==============================================================================
puts "Adding testbench files..."

set tb_files [list \
    "$tb_dir/tb_pe.v" \
]

foreach file $tb_files {
    if {[file exists $file]} {
        add_files -fileset sim_1 -norecurse $file
        puts "  Added: $file"
    } else {
        puts "  WARNING: File not found - $file"
    }
}

# Set testbench top module for simulation
set_property top tb_pe [get_filesets sim_1]

##==============================================================================
## Add Memory Initialization Files
##==============================================================================
puts "Adding memory initialization files..."

if {[file isdirectory $mem_dir]} {
    set mem_files [glob -nocomplain -directory $mem_dir *.mem]
    foreach file $mem_files {
        add_files -norecurse $file
        puts "  Added: $file"
    }
} else {
    puts "  Note: Memory directory not found. Generate weights after training."
}

##==============================================================================
## Configure Synthesis Settings
##==============================================================================
puts "Configuring synthesis settings..."

# Optimization for area
set_property strategy Flow_AreaOptimized_high [get_runs synth_1]

# Use distributed RAM for small memories (per reference paper recommendation)
set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value {-mode out_of_context} -objects [get_runs synth_1]

##==============================================================================
## Configure Implementation Settings  
##==============================================================================
puts "Configuring implementation settings..."

# Balanced optimization
set_property strategy Vivado Implementation Defaults [get_runs impl_1]

# Enable power optimization
set_property STEPS.POWER_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]

##==============================================================================
## Configure Bitstream Generation
##==============================================================================
puts "Configuring bitstream settings..."

set_property BITSTREAM.CONFIG.SPI_BUSWIDTH 4 [current_design]
set_property BITSTREAM.CONFIG.CONFIGRATE 33 [current_design]
set_property CONFIG_MODE SPIx4 [current_design]

##==============================================================================
## Create Simulation Run for Each Testbench
##==============================================================================
puts "Configuring simulation..."

set_property runtime 1000ns [get_filesets sim_1]
set_property xsim.simulate.log_all_signals true [get_filesets sim_1]

##==============================================================================
## Summary
##==============================================================================
puts ""
puts "=============================================="
puts "Project created successfully!"
puts "=============================================="
puts "Project location: $project_dir"
puts "Top module: lenet5_top"
puts "FPGA part: $fpga_part"
puts ""
puts "Next steps:"
puts "  1. Run training script to generate weights"
puts "  2. Add weight .mem files to project"
puts "  3. Run synthesis: launch_runs synth_1 -jobs 4"
puts "  4. Run implementation: launch_runs impl_1 -jobs 4"
puts "  5. Generate bitstream: write_bitstream"
puts "=============================================="

# Update compile order
update_compile_order -fileset sources_1
update_compile_order -fileset sim_1

puts "Project setup complete!"
