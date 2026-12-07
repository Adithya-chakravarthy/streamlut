#!/usr/bin/env python3
"""StreamLUT Week 10b, the PC side of the energy test: build the design and program the Cmod A7.
Windows, Python 3.9 or later; nothing to install for this script.

In C:\\streamlut_w10b (from streamlut_w10b.zip):

    python w10b_host.py              # check in simulation, then build the bitstream (about 20-40 min)
    python w10b_host.py --program    # program the Cmod A7 over its own USB cable (about 1 min)

The design (hdl/w10b_top.v) holds StreamLUT (cs_f0: raw input, fold 0) and the real-time CNN (the RT2 HLS IP
that Week 9 built for the XC7A35T: C:\\streamlut_cnn\\es_f0_rt2_a35t), both at 100 MHz, fed from the CNN's
test stimulus (C:\\streamlut_cnn\\es_f0\\stim.txt: real test samples of fold 0) stored on chip. Every 20 s it
switches between idle, StreamLUT at 16 kHz and at 100 MS/s, the memory alone, and the CNN at 16 kHz and back
to back, and shows the mode on DIP pins 26-28 for the INA219 logger (w10b_log.py).

Steps of the build:
1. build/w10b_rom.v (the samples) and build/w10b_tb.v (the testbench) are written from stim.txt.
2. Vivado (batch, tcl/w10b_build.tcl): a project with the CNN IP; an xsim run of 11 short slots with the real
   StreamLUT and CNN checks the mode pins and how many samples and results each core handles in each mode;
   then synthesis, implementation and the bitstream build/w10b.bit, with utilisation, timing and power reports.
3. w10b_build.json and w10b_reports.zip (send both back).
If the CNN IP is missing, it is rebuilt first with Vitis HLS (C:\\streamlut_cnn\\tcl\\es_f0_rt2_a35t.tcl).

Options:
  --vivado PATH    vivado.bat (otherwise found automatically)
  --vitis PATH     vitis-run.bat (only needed if the CNN IP has to be rebuilt)
  --cnn-dir DIR    the Week 9 CNN folder (default C:\\streamlut_cnn)
  --skip-sim       build without the simulation check
  --slot-s N       seconds per mode (default 20)
  --program        program the Cmod A7 with build\\w10b.bit
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL, COMP = "es_f0", "es_f0_rt2_a35t"
MODES = {0: "IDLE", 1: "S16K", 2: "S100M", 3: "REPLAY", 4: "C16K", 5: "CMAX"}
VGLOBS = ["C:/Xilinx/*/Vivado/bin/vivado.bat", "C:/Xilinx/Vivado/*/bin/vivado.bat", "C:/AMDDesignTools/*/Vivado/bin/vivado.bat",
          "C:/AMD/*/Vivado/bin/vivado.bat", "D:/Xilinx/*/Vivado/bin/vivado.bat", "D:/Xilinx/Vivado/*/bin/vivado.bat",
          "D:/AMDDesignTools/*/Vivado/bin/vivado.bat"]
HGLOBS = ["C:/Xilinx/*/Vitis/bin/vitis-run.bat", "C:/Xilinx/Vitis/*/bin/vitis-run.bat", "C:/AMDDesignTools/*/Vitis/bin/vitis-run.bat",
          "C:/AMD/*/Vitis/bin/vitis-run.bat", "D:/Xilinx/*/Vitis/bin/vitis-run.bat", "D:/AMDDesignTools/*/Vitis/bin/vitis-run.bat"]
SIM = dict(sec=4000, slot=10, tick=6250, nslot=11)          # the testbench: 11 slots of 40 000 cycles


def _first_existing(cands):
    for c in cands:
        if c and Path(c).exists():
            return str(Path(c))
    return None


def find_vivado(given):
    cands = [given] if given else []
    vp = Path("C:/streamlut_board/vivado_path.txt")                 # written by Week 8's build_board.tcl
    if vp.exists():
        cands.append(vp.read_text().strip())
    if os.environ.get("XILINX_VIVADO"):
        cands.append(os.path.join(os.environ["XILINX_VIVADO"], "bin", "vivado.bat"))
    for g in VGLOBS:
        cands += sorted(glob.glob(g), reverse=True)
    cands.append(shutil.which("vivado"))
    return _first_existing(cands)


def find_vitis(given, vivado=None):
    cands = [given] if given else []
    if vivado:
        v = vivado.replace("\\", "/")
        cands.append(re.sub(r"/Vivado(/[^/]*)?/bin/vivado\.bat$", lambda m: "/Vitis" + (m.group(1) or "") + "/bin/vitis-run.bat", v))
    for env in ("XILINX_VITIS", "XILINX_HLS"):
        if os.environ.get(env):
            cands.append(os.path.join(os.environ[env], "bin", "vitis-run.bat"))
    for g in HGLOBS:
        cands += sorted(glob.glob(g), reverse=True)
    cands.append(shutil.which("vitis-run"))
    return _first_existing(cands)


# ----------------------------------------------------------------------------- generated Verilog
def stim_words(text):
    """stim.txt (one sample per line: code first mark speed) -> 15-bit words {mark, speed, first, code[11:0]}."""
    words = []
    for k, line in enumerate(text.splitlines()):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 4:
            raise ValueError(f"stim.txt line {k + 1}: expected 'code first mark speed', got {line!r}")
        code, first, mark, speed = (int(v) for v in parts[:4])
        if not -2048 <= code <= 2047:
            raise ValueError(f"stim.txt line {k + 1}: code {code} is not a 12-bit sample")
        words.append(((mark & 1) << 14) | ((speed & 1) << 13) | ((first & 1) << 12) | (code & 0xFFF))
    if not 2 <= len(words) <= 4096:
        raise ValueError(f"stim.txt has {len(words)} samples; 2 to 4096 fit the memory")
    return words


def rom_verilog(words, source="stim.txt"):
    n = len(words)
    body = "\n".join(f"        mem[{i}] = 15'h{w:04X};" for i, w in enumerate(words))
    return f"""// w10b_rom.v: generated by w10b_host.py from {source} ({n} samples). Do not edit.
// word = {{mark, speed, first, code[11:0]}}. Two read ports; each steps to the next word when enabled and wraps
// after the last one; qa and qb hold word 0 until their first step.
`timescale 1ns / 1ps
module w10b_rom (
    input  wire        clk,
    input  wire        ena,
    output reg  [14:0] qa = 15'h{words[0]:04X},
    input  wire        enb,
    output reg  [14:0] qb = 15'h{words[0]:04X}
);
    localparam integer N = {n};
    (* rom_style = "block" *) reg [14:0] mem [0:4095];
    reg [11:0] aa = 12'd1, ab = 12'd1;                                   // the next word of each port
    integer i;
    initial begin
        for (i = 0; i < 4096; i = i + 1) mem[i] = 15'h0000;
{body}
    end
    always @(posedge clk) if (ena) qa <= mem[aa];
    always @(posedge clk) if (enb) qb <= mem[ab];
    always @(posedge clk) begin
        if (ena) aa <= (aa == N - 1) ? 12'd0 : aa + 12'd1;
        if (enb) ab <= (ab == N - 1) ? 12'd0 : ab + 12'd1;
    end
endmodule
"""


def testbench(result_path, sec=SIM["sec"], slot=SIM["slot"], tick=SIM["tick"], nslot=SIM["nslot"]):
    rp = str(result_path).replace("\\", "/")
    timeout_ns = (nslot + 2) * sec * slot * 10
    return f"""// w10b_tb.v: generated by w10b_host.py. Do not edit.
// Simulates w10b_top for {nslot} short slots ({sec * slot} cycles each) with the real StreamLUT and the real CNN and
// checks, slot by slot: the mode on the pins, and how many samples each core takes and how many results it gives.
// The counts are taken one cycle after the mode register, so a slot also sees the last cycle of the one before.
`timescale 1ns / 1ps
module w10b_tb;
    reg clk = 1'b0;
    always #5 clk = ~clk;                                                // 100 MHz
    wire [2:0] mode_pin, rgb_n, ram_n;
    wire       chk_pin;
    wire [1:0] led;
    localparam integer SEC = {sec}, SLOT = {slot}, TICK = {tick}, NSLOT = {nslot};
    w10b_top #(.SEC_CYCLES(SEC), .SLOT_S(SLOT), .TICK_CYCLES(TICK)) dut (
        .sysclk(clk), .mode_pin(mode_pin), .chk_pin(chk_pin), .led(led), .rgb_n(rgb_n), .ram_n(ram_n));
    integer fd, n_slot, cyc, total, n_sin, n_sout, n_cdone, n_cdec, n_bad, last_done, ii, ii_min, ii_max, ok;
    reg [2:0] cur;
    initial begin
        n_slot = 0; cyc = 0; total = 0; n_sin = 0; n_sout = 0; n_cdone = 0; n_cdec = 0; n_bad = 0;
        last_done = -1; ii = 0; ii_min = 1000000; ii_max = 0; cur = 3'd0; ok = 0;
        fd = $fopen("{rp}", "w");
        $fdisplay(fd, "slot mode cycles s_in s_out c_done c_dec ok");
    end
    initial begin
        #{timeout_ns};
        $fdisplay(fd, "RESULT FAIL timeout");
        $display("W10B SIM: RESULT FAIL (timeout)");
        $fclose(fd);
        $finish;
    end
    always @(posedge clk) begin
        if (dut.mode !== cur) begin
            case (cur)
                3'd0: ok = (n_sin <= 1) && (n_cdone <= 2);                                    // IDLE
                3'd1: ok = (n_sin >= cyc / TICK - 1) && (n_sin <= cyc / TICK + 1)             // S16K
                           && (n_sout >= n_sin - 1) && (n_cdone == 0);
                3'd2: ok = (n_sin >= cyc - 2) && (n_sout >= cyc - 20) && (n_cdone == 0);      // S100M
                3'd3: ok = (n_sin == 0) && (n_cdone == 0);                                    // REPLAY
                3'd4: ok = (n_cdone >= cyc / TICK - 1) && (n_cdone <= cyc / TICK + 1)         // C16K
                           && (n_sin == 0) && (n_cdec >= n_cdone - 1) && (n_cdec <= n_cdone + 1);
                3'd5: ok = (n_cdone >= cyc / 3400) && (n_cdone <= cyc / 3200 + 1)              // CMAX
                           && (n_sin == 0) && (n_cdec >= n_cdone - 1) && (n_cdec <= n_cdone + 1);
                default: ok = 0;
            endcase
            if (mode_pin !== cur) ok = 0;
            if (!ok) n_bad = n_bad + 1;
            $fdisplay(fd, "%0d %0d %0d %0d %0d %0d %0d %0d", n_slot, cur, cyc, n_sin, n_sout, n_cdone, n_cdec, ok);
            $display("W10B SIM: slot %0d mode %0d: %0d cycles, StreamLUT %0d in / %0d out, CNN %0d done, %s",
                     n_slot, cur, cyc, n_sin, n_sout, n_cdone, ok ? "ok" : "WRONG");
            n_slot = n_slot + 1;
            cur = dut.mode; cyc = 0; n_sin = 0; n_sout = 0; n_cdone = 0; n_cdec = 0; last_done = -1;
            if (n_slot == NSLOT) begin
                if (ii_min < 3200 || ii_max > 3400) n_bad = n_bad + 1;
                if (dut.chk_s == 32'd0 || dut.chk_c == 32'd0) n_bad = n_bad + 1;
                $fdisplay(fd, "cnn_interval_min %0d", ii_min);
                $fdisplay(fd, "cnn_interval_max %0d", ii_max);
                $fdisplay(fd, "checksums %h %h", dut.chk_s, dut.chk_c);
                $fdisplay(fd, "RESULT %s %0d", (n_bad == 0) ? "PASS" : "FAIL", n_bad);
                $display("W10B SIM: CNN interval %0d-%0d cycles; RESULT %s", ii_min, ii_max, (n_bad == 0) ? "PASS" : "FAIL");
                $fclose(fd);
                $finish;
            end
        end
        cyc = cyc + 1;
        total = total + 1;
        if (dut.s_valid === 1'b1) n_sin = n_sin + 1;
        if (dut.s_ov === 1'b1) n_sout = n_sout + 1;
        if (dut.c_dec_v === 1'b1) n_cdec = n_cdec + 1;
        if (dut.c_done === 1'b1) begin
            n_cdone = n_cdone + 1;
            if (cur == 3'd5) begin
                if (last_done >= 0) begin
                    ii = total - last_done;
                    if (ii < ii_min) ii_min = ii;
                    if (ii > ii_max) ii_max = ii;
                end
                last_done = total;
            end
        end
    end
endmodule
"""


def parse_sim(text):
    rows, extra = [], {}
    for line in text.splitlines():
        p = line.split()
        if len(p) == 8 and all(re.fullmatch(r"-?\d+", v) for v in p):
            s, m, cyc, si, so, cd, cdec, ok = (int(v) for v in p)
            rows.append(dict(slot=s, mode=MODES.get(m, str(m)), cycles=cyc, s_in=si, s_out=so, c_done=cd, c_dec=cdec, ok=bool(ok)))
        elif p[:1] in (["cnn_interval_min"], ["cnn_interval_max"]) and len(p) == 2:
            extra[p[0]] = int(p[1])
        elif p[:1] == ["RESULT"]:
            extra["result"] = " ".join(p[1:])
    return dict(passed=extra.get("result", "").startswith("PASS"), slots=rows, **extra)


# ----------------------------------------------------------------------------- reports
def _num(text, pat, cast=float):
    m = re.search(pat, text, re.S)
    return cast(m.group(1)) if m else None


def csynth_interval(comp_dir):
    """Latency and interval of cnn_top (clock cycles), from the HLS synthesis report."""
    for r in sorted(Path(comp_dir).rglob("csynth.rpt")):
        t = r.read_text(errors="replace")
        m = re.search(r"\|\+ cnn_top\s*\|[^|]*\|[^|]*\|\s*(\d+)\|[^|]*\|[^|]*\|\s*(\d+)\|", t)
        if m:
            return dict(latency=int(m.group(1)), interval=int(m.group(2)), file=str(r))
    return None


def parse_build(bdir):
    out = {}
    u = bdir / "w10b_util.txt"
    if u.exists():
        t = u.read_text(errors="replace")
        cell = lambda label: _num(t, r"\|\s*" + re.escape(label) + r"\s*\|\s*([\d.]+)")  # noqa: E731
        out.update(lut=cell("Slice LUTs"), ff=cell("Slice Registers"), bram=cell("Block RAM Tile"), dsp=cell("DSPs"))
    h = bdir / "w10b_util_hier.txt"
    if h.exists():
        t = h.read_text(errors="replace")
        for inst in ("u_s", "u_c", "u_rom"):
            m = re.search(r"\|\s+" + inst + r"\s+\|[^|]*\|\s*(\d+)\s*\|", t)
            if m:
                out[f"lut_{inst}"] = int(m.group(1))
    tm = bdir / "w10b_timing.txt"
    if tm.exists():
        wns = _num(tm.read_text(errors="replace"), r"WNS\(ns\).*?\n.*?\n\s*(-?[\d.]+)")
        out.update(wns_ns=wns, timing_met=(wns is not None and wns >= 0))
    pw = bdir / "w10b_power.txt"
    if pw.exists():
        t = pw.read_text(errors="replace")
        cell = lambda label: _num(t, r"\|\s*" + re.escape(label) + r"\s*\|\s*([\d.]+)")  # noqa: E731
        out.update(power_w=cell("Total On-Chip Power (W)"), dynamic_w=cell("Dynamic (W)"), static_w=cell("Device Static (W)"))
    bit = bdir / "w10b.bit"
    if bit.exists():
        out.update(bitstream=str(bit), bit_sha256=hashlib.sha256(bit.read_bytes()).hexdigest(), bit_bytes=bit.stat().st_size)
    return out


def run_streamed(cmd, cwd, log_path, show):
    """Runs a tool, writes everything to log_path, prints the lines that `show` selects; returns (text, code)."""
    lines = []
    try:
        p = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    except Exception as e:                                              # noqa: BLE001
        text = f"could not run {cmd[0]}: {e!r}"
        Path(log_path).write_text(text)
        return text, -1
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        for line in p.stdout:
            log.write(line)
            lines.append(line)
            if show(line):
                print("   " + line.rstrip(), flush=True)
    p.wait()
    return "".join(lines), p.returncode


def _show(line):
    return line.startswith("W10B") or "ERROR:" in line or "CRITICAL WARNING: [Timing" in line


def save(summary, path):
    path.write_text(json.dumps(summary, indent=1))


# ----------------------------------------------------------------------------- main
def main(argv=None, vivado_runner=None, vitis_runner=None, program_runner=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vivado", default=None)
    ap.add_argument("--vitis", default=None)
    ap.add_argument("--cnn-dir", default="C:/streamlut_cnn")
    ap.add_argument("--skip-sim", action="store_true")
    ap.add_argument("--slot-s", type=int, default=20)
    ap.add_argument("--program", action="store_true")
    ap.add_argument("--folder", default=str(HERE))
    args = ap.parse_args(argv)
    here = Path(args.folder).resolve()
    bdir = here / "build"
    bdir.mkdir(exist_ok=True)
    spath = here / "w10b_build.json"
    summary = json.loads(spath.read_text()) if spath.exists() else {}
    vivado = find_vivado(args.vivado)
    if vivado is None and (program_runner if args.program else vivado_runner) is None:
        print("ERROR: vivado.bat not found. Search for vivado.bat under C:\\Xilinx, right-click -> Copy as path, then:\n"
              '   python w10b_host.py --vivado "<paste>"' + (" --program" if args.program else ""))
        return 2
    print(f"Vivado: {vivado}")

    if args.program:                                                    # ------------------------- program the board
        bit = bdir / "w10b.bit"
        if not bit.exists():
            print("ERROR: build\\w10b.bit is missing. Run   python w10b_host.py   first.")
            return 2
        print("Programming the Cmod A7 over its USB cable ...", flush=True)
        if program_runner is not None:
            text, code = program_runner(bit)
        else:
            text, code = run_streamed([vivado, "-mode", "batch", "-nojournal", "-log", str(bdir / "vivado_program.log"),
                                       "-source", str(here / "tcl" / "w10b_program.tcl"), "-tclargs", str(bit).replace("\\", "/")],
                                      here, bdir / "program_console.log", lambda ln: "PROGRAMMED" in ln or "ERROR" in ln)
        ok = "PROGRAMMED OK" in text
        summary.setdefault("programmed", []).append(dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), ok=ok,
                                                         bit_sha256=hashlib.sha256(bit.read_bytes()).hexdigest()))
        save(summary, spath)
        if ok:
            print("\nPROGRAMMED. The design now runs: idle for its first 20 s (LED 0 lights for 2 s), then the schedule.\n"
                  "Next: unplug the Cmod A7's USB cable (the Nano keeps it powered), close the Arduino Serial Monitor,\n"
                  "and run   python w10b_log.py")
            return 0
        print("\nNOT PROGRAMMED. Is the Cmod A7's USB cable plugged in and the board powered? "
              "Send build\\vivado_program.log if it fails again.")
        return 1

    # ----------------------------------------------------------------------------- build
    t0 = time.time()
    cnn = Path(args.cnn_dir)
    comp, stim = cnn / COMP, cnn / MODEL / "stim.txt"
    ipdir = comp / "hls" / "impl" / "ip"
    summary = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), host=platform.platform(), python=sys.version.split()[0],
                   vivado=vivado, cnn_ip=str(ipdir), stim=str(stim), slot_s=args.slot_s,
                   schedule=["IDLE", "S100M", "IDLE", "CMAX", "IDLE", "S16K", "IDLE", "C16K", "IDLE", "REPLAY"])
    if not stim.exists():
        print(f"ERROR: {stim} not found (Week 9). Send me a screenshot of {cnn}.")
        return 2
    if not (ipdir / "component.xml").exists():
        print(f"The CNN IP is not in {ipdir}; rebuilding it with Vitis HLS (about 10 minutes) ...", flush=True)
        tcl = cnn / "tcl" / f"{COMP}.tcl"
        if not tcl.exists():
            print(f"ERROR: {tcl} not found either. Send me a screenshot of {cnn} and {cnn / 'tcl'}.")
            return 2
        if vitis_runner is not None:
            vitis_runner(cnn, tcl)
        else:
            vitis = find_vitis(args.vitis, vivado)
            if vitis is None:
                print('ERROR: vitis-run.bat not found. Search for it under C:\\Xilinx, then add  --vitis "<path>"')
                return 2
            run_streamed([vitis, "--mode", "hls", "--tcl", str(tcl).replace("\\", "/")], cnn, bdir / "vitis_rebuild.log",
                         lambda ln: "ERROR" in ln or "Finished Command export_design" in ln)
        summary["cnn_ip_rebuilt"] = True
        if not (ipdir / "component.xml").exists():
            print(f"ERROR: the rebuild did not produce {ipdir}\\component.xml; send build\\vitis_rebuild.log.")
            save(summary, spath)
            return 2
    summary["cnn_hls"] = csynth_interval(comp)
    words = stim_words(stim.read_text())
    (bdir / "w10b_rom.v").write_text(rom_verilog(words, str(stim).replace("\\", "/")))
    result_path = bdir / "w10b_sim_result.txt"
    (bdir / "w10b_tb.v").write_text(testbench(result_path))
    summary["samples"] = dict(n=len(words), marked=sum((w >> 14) & 1 for w in words), first=sum((w >> 12) & 1 for w in words))
    print(f"[1/2] {len(words)} test samples from {stim} -> build\\w10b_rom.v; testbench -> build\\w10b_tb.v", flush=True)
    if summary["cnn_hls"]:
        print(f"      CNN IP: {ipdir} (latency {summary['cnn_hls']['latency']}, interval {summary['cnn_hls']['interval']} cycles)")
    print("[2/2] Vivado: " + ("" if args.skip_sim else "simulation check, then ") +
          "synthesis, implementation and the bitstream (20-40 minutes) ...", flush=True)
    if vivado_runner is not None:
        text, code = vivado_runner(here, ipdir, not args.skip_sim, args.slot_s)
    else:
        text, code = run_streamed([vivado, "-mode", "batch", "-nojournal", "-log", str(bdir / "vivado_w10b.log"),
                                   "-source", str(here / "tcl" / "w10b_build.tcl"), "-tclargs",
                                   str(here).replace("\\", "/"), str(ipdir).replace("\\", "/"),
                                   "0" if args.skip_sim else "1", str(args.slot_s)],
                                  here, bdir / "vivado_console.log", _show)
    summary["vivado_exit"] = code
    if result_path.exists():
        summary["sim"] = parse_sim(result_path.read_text(errors="replace"))
    summary["build"] = parse_build(bdir)
    summary["errors"] = [ln for ln in text.splitlines()
                         if not ln.lstrip().startswith("#") and ("W10B ERROR" in ln or ln.startswith("ERROR:"))][-15:]
    summary["seconds"] = round(time.time() - t0, 1)
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save(summary, spath)
    with zipfile.ZipFile(here / "w10b_reports.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("w10b_sim_result.txt", "w10b_util.txt", "w10b_util_hier.txt", "w10b_timing.txt", "w10b_power.txt",
                  "w10b_tb.v", "vivado_console.log", "vivado_w10b.log", "vitis_rebuild.log"):
            if (bdir / f).exists():
                z.write(bdir / f, f"build/{f}")
        z.write(spath, "w10b_build.json")
        for sim_log in sorted((bdir / "proj").glob("w10b.sim/sim_1/behav/xsim/*.log"))[:6]:
            z.write(sim_log, f"build/xsim/{sim_log.name}")

    b, s = summary["build"], summary.get("sim")
    print()
    if s is not None:
        print(f"Simulation: {'PASS' if s['passed'] else 'FAIL'} ({len(s['slots'])} slots; CNN interval "
              f"{s.get('cnn_interval_min')}-{s.get('cnn_interval_max')} cycles)")
    if b.get("bitstream"):
        print(f"Bitstream: build\\w10b.bit | LUT {b.get('lut')}, FF {b.get('ff')}, BRAM {b.get('bram')}, DSP {b.get('dsp')} | "
              f"WNS {b.get('wns_ns')} ns ({'met' if b.get('timing_met') else 'NOT met'})")
        print(f"\nSaved {spath.name} and w10b_reports.zip - send both back.\n"
              "Next: wire the board (paper2-w10b-steps.md), plug in the Cmod A7's USB cable, then   python w10b_host.py --program")
        return 0
    print("NO BITSTREAM. " + ("; ".join(summary["errors"][-3:]) or "See build\\vivado_console.log.") +
          f"\nSend {spath.name} and w10b_reports.zip.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
