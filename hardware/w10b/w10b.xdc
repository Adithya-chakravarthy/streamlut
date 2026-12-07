## w10b.xdc: the Cmod A7-35T pins of the Week 10b energy test (Digilent's CmodA7_Master.xdc)
set_property -dict { PACKAGE_PIN L17 IOSTANDARD LVCMOS33 } [get_ports sysclk]
create_clock -name sysclk -period 83.333 [get_ports sysclk]
## the mode, to the Nano: DIP 26 (pio26), 27 (pio27), 28 (pio28) -> D2, D3, D4
set_property -dict { PACKAGE_PIN R3  IOSTANDARD LVCMOS33 } [get_ports {mode_pin[0]}]
set_property -dict { PACKAGE_PIN T3  IOSTANDARD LVCMOS33 } [get_ports {mode_pin[1]}]
set_property -dict { PACKAGE_PIN R2  IOSTANDARD LVCMOS33 } [get_ports {mode_pin[2]}]
## the checksum parity, once per second: DIP 29 (pio29), left unconnected
set_property -dict { PACKAGE_PIN T1  IOSTANDARD LVCMOS33 } [get_ports chk_pin]
## LEDs (active high), the RGB LED (active low), the SRAM's CE#, OE#, WE#: all held off
set_property -dict { PACKAGE_PIN A17 IOSTANDARD LVCMOS33 } [get_ports {led[0]}]
set_property -dict { PACKAGE_PIN C16 IOSTANDARD LVCMOS33 } [get_ports {led[1]}]
set_property -dict { PACKAGE_PIN B17 IOSTANDARD LVCMOS33 } [get_ports {rgb_n[0]}]
set_property -dict { PACKAGE_PIN B16 IOSTANDARD LVCMOS33 } [get_ports {rgb_n[1]}]
set_property -dict { PACKAGE_PIN C17 IOSTANDARD LVCMOS33 } [get_ports {rgb_n[2]}]
set_property -dict { PACKAGE_PIN N19 IOSTANDARD LVCMOS33 } [get_ports {ram_n[0]}]
set_property -dict { PACKAGE_PIN P19 IOSTANDARD LVCMOS33 } [get_ports {ram_n[1]}]
set_property -dict { PACKAGE_PIN R19 IOSTANDARD LVCMOS33 } [get_ports {ram_n[2]}]
## every output is constant or changes at most once per second
set_false_path -to [get_ports {mode_pin[*] chk_pin led[*] rgb_n[*] ram_n[*]}]
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]
