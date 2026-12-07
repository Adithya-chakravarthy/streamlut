# Run in the Vivado Tcl Shell:   cd C:/streamlut_hw   then   source run_all.tcl
# Out-of-context builds (no I/O pins): resources, timing at the target clock, vectorless power.
set here [pwd]
proc build {here name part period} {
    cd $here/$name
    set out ${name}_${part}
    set f [open clock.xdc w]
    puts $f "create_clock -period $period -name clk \[get_ports clk\]"
    close $f
    create_project -in_memory -part $part
    read_verilog ${name}.v
    read_xdc -mode out_of_context clock.xdc
    synth_design -top $name -part $part -mode out_of_context
    opt_design
    place_design
    route_design
    report_utilization -file ${out}_util.txt
    report_utilization -hierarchical -file ${out}_util_hier.txt
    report_timing_summary -file ${out}_timing.txt
    report_power -file ${out}_power.txt
    close_project
    cd $here
}
set failed {}
if {[catch {build $here cs_f0 xc7a35tcpg236-1 10.000} err]} { puts "BUILD FAILED: cs_f0 xc7a35tcpg236-1: $err"; lappend failed cs_f0_a35t; catch {close_project}; cd $here }
if {[catch {build $here cs_f1 xc7a35tcpg236-1 10.000} err]} { puts "BUILD FAILED: cs_f1 xc7a35tcpg236-1: $err"; lappend failed cs_f1_a35t; catch {close_project}; cd $here }
if {[catch {build $here cs_f2 xc7a35tcpg236-1 10.000} err]} { puts "BUILD FAILED: cs_f2 xc7a35tcpg236-1: $err"; lappend failed cs_f2_a35t; catch {close_project}; cd $here }
if {[catch {build $here cenv_f0 xc7a35tcpg236-1 10.000} err]} { puts "BUILD FAILED: cenv_f0 xc7a35tcpg236-1: $err"; lappend failed cenv_f0_a35t; catch {close_project}; cd $here }
if {[catch {build $here cenv_f1 xc7a35tcpg236-1 10.000} err]} { puts "BUILD FAILED: cenv_f1 xc7a35tcpg236-1: $err"; lappend failed cenv_f1_a35t; catch {close_project}; cd $here }
if {[catch {build $here cenv_f2 xc7a35tcpg236-1 10.000} err]} { puts "BUILD FAILED: cenv_f2 xc7a35tcpg236-1: $err"; lappend failed cenv_f2_a35t; catch {close_project}; cd $here }
if {[catch {build $here cs_f0 xc7s15csga225-1 10.000} err]} { puts "BUILD FAILED: cs_f0 xc7s15csga225-1: $err"; lappend failed cs_f0_s15; catch {close_project}; cd $here }
if {[catch {build $here cenv_f0 xc7s15csga225-1 10.000} err]} { puts "BUILD FAILED: cenv_f0 xc7s15csga225-1: $err"; lappend failed cenv_f0_s15; catch {close_project}; cd $here }
puts "ALL BUILDS DONE; failed: $failed"
