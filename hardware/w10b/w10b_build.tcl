# w10b_build.tcl: StreamLUT Week 10b - check the energy-test design in simulation, then build its bitstream
# for the Cmod A7-35T. Run by w10b_host.py:
#   vivado -mode batch -source tcl/w10b_build.tcl -tclargs <folder> <CNN IP folder> <simulate 0/1> <seconds per slot>
# <folder>/hdl holds w10b_top.v, cs_f0.v and w10b.xdc; <folder>/build holds w10b_rom.v and w10b_tb.v (generated).
set here   [file normalize [lindex $argv 0]]
set ipdir  [file normalize [lindex $argv 1]]
set do_sim [lindex $argv 2]
set slot_s [lindex $argv 3]
set part   xc7a35tcpg236-1
set bdir   $here/build
set proj   $bdir/proj

proc stage {msg} {
    puts "W10B STAGE: $msg"
    flush stdout
}
proc fail {code msg} {
    puts "W10B ERROR: $msg"
    flush stdout
    exit $code
}

stage "project and CNN IP"
file delete -force $proj
create_project w10b $proj -part $part -force
set_property target_language Verilog [current_project]
set_property ip_repo_paths [list $ipdir] [current_project]
update_ip_catalog -rebuild
set defs [get_ipdefs -all *cnn_top*]
if {[llength $defs] == 0} {
    fail 2 "no CNN IP (cnn_top) found in $ipdir"
}
set vlnv [get_property VLNV [lindex $defs 0]]
stage "CNN IP $vlnv"
create_ip -vlnv $vlnv -module_name cnn_rt2
generate_target all [get_ips cnn_rt2]
add_files -norecurse [list $here/hdl/w10b_top.v $here/hdl/cs_f0.v $bdir/w10b_rom.v]
add_files -fileset constrs_1 -norecurse $here/hdl/w10b.xdc
set_property top w10b_top [get_filesets sources_1]
update_compile_order -fileset sources_1

if {$do_sim} {
    stage "simulation: 11 short slots with the real StreamLUT and CNN (about 1-10 minutes)"
    add_files -fileset sim_1 -norecurse $bdir/w10b_tb.v
    set_property top w10b_tb [get_filesets sim_1]
    set_property top_lib xil_defaultlib [get_filesets sim_1]
    set_property verilog_define {SIM=1} [get_filesets sim_1]
    set_property -name {xsim.simulate.runtime} -value {all} -objects [get_filesets sim_1]
    update_compile_order -fileset sim_1
    file delete -force $bdir/w10b_sim_result.txt
    if {[catch {launch_simulation -simset sim_1 -mode behavioral} err]} {
        puts "W10B SIMULATION TOOL MESSAGE: $err"
    }
    catch {close_sim -force}
    if {![file exists $bdir/w10b_sim_result.txt]} {
        fail 3 "the simulation wrote no result; see the simulation log in $proj/w10b.sim"
    }
    set f [open $bdir/w10b_sim_result.txt r]
    set txt [read $f]
    close $f
    puts $txt
    if {![string match "*RESULT PASS*" $txt]} {
        fail 3 "the simulation check failed (build/w10b_sim_result.txt)"
    }
    stage "simulation PASS"
}

stage "synthesis (about 5-10 minutes), $slot_s s per mode"
set_property generic "SLOT_S=$slot_s" [get_filesets sources_1]
launch_runs synth_1 -jobs 4
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
    fail 4 "synthesis failed; see $proj/w10b.runs/synth_1/runme.log"
}
stage "implementation and bitstream (about 5-15 minutes)"
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    fail 5 "implementation failed; see $proj/w10b.runs/impl_1/runme.log"
}
open_run impl_1
report_utilization -file $bdir/w10b_util.txt
report_utilization -hierarchical -file $bdir/w10b_util_hier.txt
report_timing_summary -max_paths 5 -file $bdir/w10b_timing.txt
report_power -file $bdir/w10b_power.txt
set bits [glob -nocomplain $proj/w10b.runs/impl_1/*.bit]
if {[llength $bits] == 0} {
    fail 6 "no bitstream was written"
}
file copy -force [lindex $bits 0] $bdir/w10b.bit
set wns [get_property SLACK [lindex [get_timing_paths -max_paths 1 -nworst 1 -setup] 0]]
puts "W10B BUILD DONE: worst setup slack $wns ns, bitstream $bdir/w10b.bit"
exit 0
