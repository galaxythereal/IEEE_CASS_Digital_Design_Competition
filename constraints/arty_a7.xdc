##==============================================================================
## IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation
## Arty A7 Constraints File (XDC)
##==============================================================================
##
## Target Board: Digilent Arty A7-35T or Arty A7-100T
## Reference: Arty A7 Reference Manual
##
## Author: IEEE CASS 2025 Competition Entry
## Date: January 2026
##==============================================================================

##------------------------------------------------------------------------------
## Clock Signal
##------------------------------------------------------------------------------
## 100 MHz oscillator on pin E3
set_property -dict { PACKAGE_PIN E3    IOSTANDARD LVCMOS33 } [get_ports { CLK100MHZ }];
create_clock -add -name sys_clk_pin -period 10.00 -waveform {0 5} [get_ports { CLK100MHZ }];

##------------------------------------------------------------------------------
## Reset Button
##------------------------------------------------------------------------------
## CK_RST button (directly active-low reset)
set_property -dict { PACKAGE_PIN C2    IOSTANDARD LVCMOS33 } [get_ports { ck_rst }];

##------------------------------------------------------------------------------
## UART / USB-UART Bridge
##------------------------------------------------------------------------------
## Connected to FT2232HQ on-board USB-UART
## NOTE: The naming is from the FPGA perspective
##   uart_txd_in  = Data FROM the PC (FPGA receives)
##   uart_rxd_out = Data TO the PC (FPGA transmits)
set_property -dict { PACKAGE_PIN A9    IOSTANDARD LVCMOS33 } [get_ports { uart_txd_in }];
set_property -dict { PACKAGE_PIN D10   IOSTANDARD LVCMOS33 } [get_ports { uart_rxd_out }];

##------------------------------------------------------------------------------
## Push Buttons
##------------------------------------------------------------------------------
## BTN0-BTN3 (directly active high)
set_property -dict { PACKAGE_PIN D9    IOSTANDARD LVCMOS33 } [get_ports { btn[0] }];
set_property -dict { PACKAGE_PIN C9    IOSTANDARD LVCMOS33 } [get_ports { btn[1] }];
set_property -dict { PACKAGE_PIN B9    IOSTANDARD LVCMOS33 } [get_ports { btn[2] }];
set_property -dict { PACKAGE_PIN B8    IOSTANDARD LVCMOS33 } [get_ports { btn[3] }];

##------------------------------------------------------------------------------
## Slide Switches
##------------------------------------------------------------------------------
## SW0-SW3
set_property -dict { PACKAGE_PIN A8    IOSTANDARD LVCMOS33 } [get_ports { sw[0] }];
set_property -dict { PACKAGE_PIN C11   IOSTANDARD LVCMOS33 } [get_ports { sw[1] }];
set_property -dict { PACKAGE_PIN C10   IOSTANDARD LVCMOS33 } [get_ports { sw[2] }];
set_property -dict { PACKAGE_PIN A10   IOSTANDARD LVCMOS33 } [get_ports { sw[3] }];

##------------------------------------------------------------------------------
## LEDs (Active High)
##------------------------------------------------------------------------------
## LD0-LD3 (Green LEDs)
set_property -dict { PACKAGE_PIN H5    IOSTANDARD LVCMOS33 } [get_ports { led[0] }];
set_property -dict { PACKAGE_PIN J5    IOSTANDARD LVCMOS33 } [get_ports { led[1] }];
set_property -dict { PACKAGE_PIN T9    IOSTANDARD LVCMOS33 } [get_ports { led[2] }];
set_property -dict { PACKAGE_PIN T10   IOSTANDARD LVCMOS33 } [get_ports { led[3] }];

##------------------------------------------------------------------------------
## RGB LEDs (Active High, accent via PWM recommended)
##------------------------------------------------------------------------------
## RGB LED 0
set_property -dict { PACKAGE_PIN E1    IOSTANDARD LVCMOS33 } [get_ports { led0_r }];
set_property -dict { PACKAGE_PIN F6    IOSTANDARD LVCMOS33 } [get_ports { led0_g }];
set_property -dict { PACKAGE_PIN G6    IOSTANDARD LVCMOS33 } [get_ports { led0_b }];

## RGB LED 1
set_property -dict { PACKAGE_PIN G4    IOSTANDARD LVCMOS33 } [get_ports { led1_r }];
set_property -dict { PACKAGE_PIN J4    IOSTANDARD LVCMOS33 } [get_ports { led1_g }];
set_property -dict { PACKAGE_PIN G3    IOSTANDARD LVCMOS33 } [get_ports { led1_b }];

##------------------------------------------------------------------------------
## Configuration Options
##------------------------------------------------------------------------------
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]

##------------------------------------------------------------------------------
## Bitstream Options
##------------------------------------------------------------------------------
set_property BITSTREAM.CONFIG.SPI_BUSWIDTH 4 [current_design]
set_property BITSTREAM.CONFIG.CONFIGRATE 33 [current_design]
set_property CONFIG_MODE SPIx4 [current_design]

##------------------------------------------------------------------------------
## Additional Timing Constraints
##------------------------------------------------------------------------------
## UART timing constraints (115200 baud = ~8.68us per bit)
## No special constraints needed as UART operates at much slower than system clock

## False path for reset synchronization
set_false_path -from [get_ports {ck_rst}] -to [all_registers]

##------------------------------------------------------------------------------
## Pmod Connectors (Reserved for future use / debugging)
##------------------------------------------------------------------------------
## Uncomment if needed for external debugging

## Pmod JA
#set_property -dict { PACKAGE_PIN G13   IOSTANDARD LVCMOS33 } [get_ports { ja[0] }];
#set_property -dict { PACKAGE_PIN B11   IOSTANDARD LVCMOS33 } [get_ports { ja[1] }];
#set_property -dict { PACKAGE_PIN A11   IOSTANDARD LVCMOS33 } [get_ports { ja[2] }];
#set_property -dict { PACKAGE_PIN D12   IOSTANDARD LVCMOS33 } [get_ports { ja[3] }];

## Pmod JB (High-Speed)
#set_property -dict { PACKAGE_PIN E15   IOSTANDARD LVCMOS33 } [get_ports { jb[0] }];
#set_property -dict { PACKAGE_PIN E16   IOSTANDARD LVCMOS33 } [get_ports { jb[1] }];
#set_property -dict { PACKAGE_PIN D15   IOSTANDARD LVCMOS33 } [get_ports { jb[2] }];
#set_property -dict { PACKAGE_PIN C15   IOSTANDARD LVCMOS33 } [get_ports { jb[3] }];

##==============================================================================
## End of Constraints File
##==============================================================================
