# StreamLUT Week 10a: StreamLUT out of context on the XC7S6 at 100 MHz, with Week 7's build procedure.
# Run by w10a_host.py:  vivado -mode batch -source run_w10a.tcl  (in this folder).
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
if {[catch {build $here cs_f0 xc7s6csga225-1 10.000} err]} { puts "BUILD FAILED: cs_f0 xc7s6csga225-1: $err"; lappend failed cs_f0_s6; catch {close_project}; cd $here }
if {[catch {build $here cenv_f0 xc7s6csga225-1 10.000} err]} { puts "BUILD FAILED: cenv_f0 xc7s6csga225-1: $err"; lappend failed cenv_f0_s6; catch {close_project}; cd $here }
puts "ALL BUILDS DONE; failed: $failed"
