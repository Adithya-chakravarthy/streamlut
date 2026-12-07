# w10b_program.tcl: programs the Cmod A7 (the first xc7a35t found) over its USB cable. Run by w10b_host.py:
#   vivado -mode batch -source tcl/w10b_program.tcl -tclargs <file.bit>
set bit [lindex $argv 0]
open_hw_manager
connect_hw_server
open_hw_target
set dev [lindex [get_hw_devices xc7a35t*] 0]
current_hw_device $dev
set_property PROGRAM.FILE $bit $dev
program_hw_devices $dev
puts "PROGRAMMED OK: $bit"
close_hw_target
disconnect_hw_server
close_hw_manager
