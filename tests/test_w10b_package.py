"""Week 10b package: python tests/test_w10b_package.py (from the repository root).

Checks without Vivado, the board or the Nano:
- The zip holds every file; the generated ROM holds stim.txt word for word; the testbench writes where the
  build script looks.
- The Verilog fits together: every port the top connects exists on cs_f0, on the generated w10b_rom and on
  the HLS IP (ports from the CNN's synthesis report), every top-level port has a pin in the XDC, and the
  begin/end, case/endcase and module/endmodule counts balance.
- A cycle model of the top's control logic (schedule, tick, StreamLUT valid, the ap_ctrl_hs handshake with an
  HLS block of latency 3306) passes the testbench's own checks, and a broken design does not.
- w10b_host.py: the build path (with the IP present, and with it rebuilt by Vitis) and the program path, with
  fake tool runners.
- w10b_log.py: a synthetic 22-minute log with known extra powers, drift and noise gives back the energies.
- The Arduino sketch compiles with g++ against a small Arduino stub (if g++ is present).
"""
import io
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import build_w10b_package as pkg  # noqa: E402
from streamlut import w10b_host as host  # noqa: E402
from streamlut import w10b_log as wlog  # noqa: E402

CSYNTH = ROOT / "results" / "vitis_cnn" / "es_f0_rt2_a35t" / "csynth.rpt"


def fake_stim(n=3864, seed=1):
    rnd = random.Random(seed)
    lines = []
    for k in range(n):
        stream_pos = k % (n // 2)
        lines.append(f"{rnd.randint(-2048, 2047)} {int(stream_pos == 682)} {int(stream_pos < 682)} {int(k >= n // 2)}")
    return "\n".join(lines) + "\n"


def _nocomment(v):
    return re.sub(r"//[^\n]*", "", v)


def ports(verilog, module):
    verilog = _nocomment(verilog)
    m = re.search(r"module\s+" + module + r"\s*(#\s*\(.*?\))?\s*\((.*?)\);", verilog, re.S)
    assert m, module
    return set(re.findall(r"(?:input|output)\s+(?:wire|reg)?\s*(?:signed\s*)?(?:\[[^\]]+\]\s*)?(\w+)", m.group(2)))


def connections(verilog, module, inst):
    verilog = _nocomment(verilog)
    m = re.search(module + r"\s*(?:#\s*\((?:[^()]|\([^()]*\))*\))?\s*" + inst + r"\s*\((.*?)\);", verilog, re.S)
    assert m, inst
    return set(re.findall(r"\.(\w+)\s*\(", m.group(1)))


def check_verilog(top, rom, cs, tb):
    assert connections(top, "cs_f0", "u_s") == ports(cs, "cs_f0"), "cs_f0 ports"
    assert connections(top, "w10b_rom", "u_rom") == ports(rom, "w10b_rom"), "w10b_rom ports"
    t = CSYNTH.read_text()
    hls = set(re.findall(r"^\|\s*(\w+)\s*\|\s*ap_(?:none|vld)\s*\|", t, re.M))
    hls |= {f"{p}_ap_vld" for p in re.findall(r"^\|\s*(\w+)\s*\|\s*ap_vld\s*\|", t, re.M)}
    hls |= {"ap_clk", "ap_rst", "ap_start", "ap_done", "ap_idle", "ap_ready"}
    assert connections(top, "cnn_rt2", "u_c") == hls, sorted(connections(top, "cnn_rt2", "u_c") ^ hls)
    xdc = (ROOT / "hardware" / "w10b" / "w10b.xdc").read_text()
    pinned = {re.sub(r"\[\d+\]", "", p) for p in re.findall(r"get_ports \{?(\w+(?:\[\d+\])?)\}?\]", xdc)}
    assert pinned == ports(top, "w10b_top"), pinned ^ ports(top, "w10b_top")
    assert connections(tb, "w10b_top", "dut") == ports(top, "w10b_top")
    for name, v in (("top", top), ("rom", rom), ("tb", tb)):
        code = re.sub(r"//.*", "", v)
        assert len(re.findall(r"\bbegin\b", code)) == len(re.findall(r"\bend\b", code)), name
        assert len(re.findall(r"\bcase\b", code)) == len(re.findall(r"\bendcase\b", code)), name
        assert len(re.findall(r"\bmodule\b", code)) == len(re.findall(r"\bendmodule\b", code)), name
        assert code.count("(") == code.count(")"), name
    for sig in ("mode", "s_valid", "s_ov", "c_done", "c_dec_v", "chk_s", "chk_c"):      # what the testbench reads
        assert re.search(r"\b(reg|wire)\b[^;]*\b" + sig + r"\b", top), sig


# ----------------------------------------------------------------------------- a cycle model of w10b_top
def model(sec, slot_s, tick_n, nslot, latency=3306, s_lat=12, bug=None):
    """Runs the control logic of w10b_top cycle by cycle and applies the testbench's checks; returns its rows."""
    rst_sh, sec_cnt, sec_in_slot, slot, mode, tick_cnt = 0b1111, 0, 0, 0, 0, 0
    mode_pin, s_valid, c_start = 0, 0, 0
    busy_t0, sv_hist = None, [0] * (s_lat + 1)
    sched = {1: 2, 3: 5, 5: 1, 7: 4, 9: 3}
    cur, cyc, total, cnt, rows, last_done, iis = 0, 0, 0, dict(si=0, so=0, cd=0, cv=0), [], -1, []
    k = 0
    while True:
        rst = (rst_sh >> 3) & 1
        sec_end = sec_cnt == sec - 1
        slot_end = sec_end and sec_in_slot == slot_s - 1
        tick = tick_cnt == tick_n - 1
        in_state1 = busy_t0 is None or k > busy_t0 + latency
        c_done = busy_t0 is not None and k == busy_t0 + latency
        c_ready = c_done
        c_accept = c_start and c_ready
        s_ov = sv_hist[-1 - s_lat] if len(sv_hist) > s_lat else 0
        # ---- the testbench, at this clock edge
        if mode != cur:
            n = cyc
            c = {0: cnt["si"] <= 1 and cnt["cd"] <= 2,
                 1: n // tick_n - 1 <= cnt["si"] <= n // tick_n + 1 and cnt["so"] >= cnt["si"] - 1 and cnt["cd"] == 0,
                 2: cnt["si"] >= n - 2 and cnt["so"] >= n - 20 and cnt["cd"] == 0,
                 3: cnt["si"] == 0 and cnt["cd"] == 0,
                 4: n // tick_n - 1 <= cnt["cd"] <= n // tick_n + 1 and cnt["si"] == 0 and abs(cnt["cv"] - cnt["cd"]) <= 1,
                 5: n // 3400 <= cnt["cd"] <= n // 3200 + 1 and cnt["si"] == 0 and abs(cnt["cv"] - cnt["cd"]) <= 1}[cur]
            ok = c and mode_pin == cur
            rows.append((len(rows), cur, n, cnt["si"], cnt["so"], cnt["cd"], cnt["cv"], int(ok)))
            cur, cyc, cnt, last_done = mode, 0, dict(si=0, so=0, cd=0, cv=0), -1
            if len(rows) == nslot:
                return rows, iis
        cyc += 1
        total += 1
        cnt["si"] += s_valid
        cnt["so"] += s_ov
        cnt["cv"] += int(c_done)
        if c_done:
            cnt["cd"] += 1
            if cur == 5:
                if last_done >= 0:
                    iis.append(total - last_done)
                last_done = total
        # ---- the design's registers at this edge
        if in_state1 and c_start:
            busy_t0 = k
        n_rst_sh = ((rst_sh << 1) & 0b1111) | 0
        if rst:
            n_sec, n_sis, n_slot, n_mode, n_tick = 0, 0, 0, 0, 0
        else:
            n_sec = 0 if sec_end else sec_cnt + 1
            n_tick = 0 if tick else tick_cnt + 1
            n_sis = (0 if sec_in_slot == slot_s - 1 else sec_in_slot + 1) if sec_end else sec_in_slot
            n_slot, n_mode = slot, mode
            if slot_end:
                n_slot = 0 if slot == 9 else slot + 1
                n_mode = sched.get(n_slot, 0)
        sv_next = int((not rst) and (mode == 2 or (mode == 1 and tick)))
        if bug == "s16k_every_cycle":
            sv_next = int((not rst) and mode in (1, 2))
        if rst:
            cs_next = 0
        elif mode == 5:
            cs_next = 1
        elif mode == 4 and tick:
            cs_next = 1
        elif c_accept:
            cs_next = 0
        else:
            cs_next = c_start
        if bug == "cnn_never_stops":
            cs_next = 1 if mode in (4, 5) else cs_next
        mode_pin = mode
        sv_hist.append(s_valid)
        rst_sh, sec_cnt, sec_in_slot, slot, mode, tick_cnt = n_rst_sh, n_sec, n_sis, n_slot, n_mode, n_tick
        s_valid, c_start = sv_next, cs_next
        k += 1


def check_model():
    rows, iis = model(host.SIM["sec"], host.SIM["slot"], host.SIM["tick"], host.SIM["nslot"])
    assert [r[1] for r in rows] == [0, 2, 0, 5, 0, 1, 0, 4, 0, 3, 0], rows
    assert all(r[7] for r in rows), rows
    assert iis and min(iis) == max(iis) == 3307, iis
    for bug in ("s16k_every_cycle", "cnn_never_stops"):
        bad, _ = model(host.SIM["sec"], host.SIM["slot"], host.SIM["tick"], host.SIM["nslot"], bug=bug)
        assert not all(r[7] for r in bad), bug
    print("  cycle model: 11 slots pass the testbench's checks (CNN interval 3307); two broken variants fail")
    return rows


# ----------------------------------------------------------------------------- the host with fake tools
def fake_reports(bdir):
    src = ROOT / "results" / "vivado_streamlut" / "cs_f0"
    shutil.copy(src / "cs_f0_xc7a35tcpg236-1_util.txt", bdir / "w10b_util.txt")
    shutil.copy(src / "cs_f0_xc7a35tcpg236-1_util_hier.txt", bdir / "w10b_util_hier.txt")
    shutil.copy(src / "cs_f0_xc7a35tcpg236-1_timing.txt", bdir / "w10b_timing.txt")
    shutil.copy(src / "cs_f0_xc7a35tcpg236-1_power.txt", bdir / "w10b_power.txt")
    (bdir / "w10b.bit").write_bytes(b"\x00\x09bitstream" * 100)


def check_host(tmp):
    pdir = tmp / "pkg"
    with zipfile.ZipFile(pkg.main([str(tmp / "streamlut_w10b.zip")])) as z:
        names = set(z.namelist())
        z.extractall(pdir)
    want = {f"streamlut_w10b/{n}" for n in pkg.files()}
    assert names == want, names ^ want
    here = pdir / "streamlut_w10b"
    cnn = tmp / "streamlut_cnn"
    (cnn / "es_f0").mkdir(parents=True)
    stim = fake_stim()
    (cnn / "es_f0" / "stim.txt").write_text(stim)
    comp = cnn / "es_f0_rt2_a35t"
    (comp / "hls" / "syn" / "report").mkdir(parents=True)
    shutil.copy(CSYNTH, comp / "hls" / "syn" / "report" / "csynth.rpt")
    (cnn / "tcl").mkdir()
    (cnn / "tcl" / "es_f0_rt2_a35t.tcl").write_text("# fake\n")
    calls = []

    def vitis_runner(cdir, tcl):
        calls.append(("vitis", tcl.name))
        (comp / "hls" / "impl" / "ip").mkdir(parents=True)
        (comp / "hls" / "impl" / "ip" / "component.xml").write_text("<fake/>")

    def vivado_runner(h, ipdir, sim, slot_s):
        calls.append(("vivado", sim, slot_s))
        bdir = h / "build"
        assert (bdir / "w10b_rom.v").exists() and (bdir / "w10b_tb.v").exists()
        rows, _ = model(host.SIM["sec"], host.SIM["slot"], host.SIM["tick"], host.SIM["nslot"])
        res = ["slot mode cycles s_in s_out c_done c_dec ok"] + [" ".join(str(v) for v in r) for r in rows]
        res += ["cnn_interval_min 3307", "cnn_interval_max 3307", "checksums 1234abcd 5678ef01", "RESULT PASS 0"]
        tbtext = (bdir / "w10b_tb.v").read_text()
        rp = re.search(r'\$fopen\("([^"]+)"', tbtext).group(1)
        assert Path(rp) == (bdir / "w10b_sim_result.txt"), rp
        Path(rp).write_text("\n".join(res) + "\n")
        fake_reports(bdir)
        return "W10B STAGE: done\nW10B BUILD DONE: worst setup slack 1.2 ns\n", 0

    fake_vivado = tmp / "vivado.bat"
    fake_vivado.write_text("rem fake\n")
    out = io.StringIO()
    old = sys.stdout
    sys.stdout = out
    try:
        code = host.main(["--folder", str(here), "--cnn-dir", str(cnn), "--vivado", str(fake_vivado)],
                         vivado_runner=vivado_runner, vitis_runner=vitis_runner)
    finally:
        sys.stdout = old
    assert code == 0, out.getvalue()
    assert calls[0] == ("vitis", "es_f0_rt2_a35t.tcl") and calls[1] == ("vivado", True, 20), calls
    s = json.loads((here / "w10b_build.json").read_text())
    assert s["sim"]["passed"] and len(s["sim"]["slots"]) == 11 and s["cnn_ip_rebuilt"]
    assert s["cnn_hls"]["latency"] == 3306 and s["cnn_hls"]["interval"] == 3307, s["cnn_hls"]
    assert s["build"]["lut"] == 2044 and s["build"]["timing_met"] and s["build"]["bit_sha256"], s["build"]
    assert s["samples"]["n"] == 3864 and s["samples"]["marked"] == 2 * 682, s["samples"]
    rom = (here / "build" / "w10b_rom.v").read_text()
    words = [int(w, 16) for w in re.findall(r"mem\[\d+\] = 15'h([0-9A-F]{4});", rom)]
    assert words == host.stim_words(stim), "the ROM differs from stim.txt"
    for line, w in zip(stim.splitlines()[:50], words):
        c, f, m, sp = (int(v) for v in line.split())
        assert (w & 0xFFF) - (4096 if w & 0x800 else 0) == c and (w >> 12) & 1 == f and (w >> 14) & 1 == m and (w >> 13) & 1 == sp
    assert "localparam integer N = 3864;" in rom
    with zipfile.ZipFile(here / "w10b_reports.zip") as z:
        assert "build/w10b_sim_result.txt" in z.namelist() and "w10b_build.json" in z.namelist()
    check_verilog((here / "hdl" / "w10b_top.v").read_text(), rom, (here / "hdl" / "cs_f0.v").read_text(),
                  (here / "build" / "w10b_tb.v").read_text())
    # the program path
    sys.stdout = io.StringIO()
    try:
        code = host.main(["--folder", str(here), "--program", "--vivado", str(fake_vivado)],
                         program_runner=lambda bit: (f"PROGRAMMED OK: {bit}\n", 0))
    finally:
        sys.stdout = old
    s = json.loads((here / "w10b_build.json").read_text())
    assert code == 0 and s["programmed"][-1]["ok"] and s["sim"]["passed"]
    # bad stim
    try:
        host.stim_words("5000 0 0 0\n1 0 0 0\n")
        raise AssertionError("a 13-bit code was accepted")
    except ValueError:
        pass
    print("  host: package complete; ROM = stim.txt; IP rebuilt when missing; sim result parsed; program path; Verilog ports and pins match")
    return here


# ----------------------------------------------------------------------------- the analysis on a synthetic log
def synthetic_log(true_extra, minutes=22.0, slot_s=20, seed=3):
    import numpy as np
    rng = np.random.default_rng(seed)
    sched = [0, 2, 0, 5, 0, 1, 0, 4, 0, 3]
    lines = ["# w10b_ina219_logger: INA219 at 0x40, R_shunt = 0.1 ohm", "# INA219 configured: 0x19F", "t_ms,n,sum_shunt,sum_bus,mode"]
    t, t_end = 1000, int(minutes * 60000)
    phase = 7.3                                                         # the log starts inside a slot
    while t < t_end:
        tsec = t / 1000 + phase
        mode = sched[int(tsec // slot_s) % 10]
        p_true = 300.0 + 1.5 * (t / t_end) + true_extra.get(mode, 0.0)      # mW, with a slow drift
        v = 4.75 - 0.0004 * (p_true / 4.7)                                   # V at the board
        i_ma = p_true / v
        n = int(rng.integers(228, 240))
        sh = np.round(i_ma * 10 + rng.normal(0, 1.5, n)).astype(int)        # counts of 0.1 mA
        bus = np.round(v / 0.004 + rng.normal(0, 0.8, n)).astype(int)
        nxt = t + 250
        nxt_mode = sched[int((nxt / 1000 + phase) // slot_s) % 10]
        if nxt_mode != mode:                                                 # the Nano closes the window at the change
            nxt = int(((tsec // slot_s + 1) * slot_s - phase) * 1000) + 1
        lines.append(f"{nxt},{n},{int(sh.sum())},{int(bus.sum())},{mode}")
        t = nxt
    return lines


def check_analysis(tmp):
    extra = {2: 45.0, 3: 3.0, 5: 30.0, 1: 0.0075, 4: 15.9}
    lines = synthetic_log(extra)
    rows, notes = wlog.parse_lines(lines)
    res = wlog.analyze(rows, ii=3307, notes=notes)
    m = res["modes"]
    for name, mode in (("S100M", 2), ("REPLAY", 3), ("CMAX", 5), ("C16K", 4)):
        d, se = m[name]["delta_mw"], m[name]["delta_se_mw"]
        assert abs(d - extra[mode]) < max(0.05, 4 * se), (name, d, se)
        assert m[name]["segments"] >= 5, (name, m[name]["segments"])
    e = res["energy_per_decision"]
    assert abs(e["streamlut_core_100msps_nj"] - 0.42) < 0.005, e
    assert abs(e["cnn_16khz_nj"] - 15.9e6 / 16000) < 10, e
    assert abs(e["cnn_max_nj"] - 30e6 / (1e8 / 3307)) < 10, e
    s16 = m["S16K"]
    assert abs(s16["delta_mw"] - extra[1]) < max(0.01, 4 * s16["delta_se_mw"]), s16        # 7.5 uW: at the resolution
    assert s16["resolved"] or s16["energy_bound_nj"] < 5, s16
    assert not res["warnings"], res["warnings"]
    txt = wlog.report(res)
    assert "StreamLUT core at 100 MS/s" in txt
    p = tmp / "w10b_log_test.csv"
    p.write_text("\n".join(lines) + "\n")
    out = io.StringIO()
    old = sys.stdout
    sys.stdout = out
    try:
        assert wlog.main(["--analyze", str(p), "--out", str(tmp / "e.json"), "--interval", "3307"]) == 0
    finally:
        sys.stdout = old
    assert json.loads((tmp / "e.json").read_text())["energy_per_decision"]["cnn16k_over_streamlut100m"] > 1000
    # an unconfigured FPGA (all pins high) and a Nano reset are reported, not silently mixed in
    bad = lines[:3] + [ln.rsplit(",", 1)[0] + ",7" for ln in lines[3:200]] + lines[200:]
    rows2, _ = wlog.parse_lines(bad)
    assert any("mode 7" in w for w in wlog.analyze(rows2)["warnings"])
    print(f"  analysis: synthetic log -> StreamLUT core {e['streamlut_core_100msps_nj']:.3f} nJ, CNN 16 kHz "
          f"{e['cnn_16khz_nj']:.0f} nJ, CNN max {e['cnn_max_nj']:.0f} nJ, StreamLUT 16 kHz {s16['energy_nj']:.2f} "
          f"+- {s16['energy_se_nj']:.2f} nJ (true 0.47)")
    return txt


# ----------------------------------------------------------------------------- the sketch
STUB = r"""
#pragma once
#include <stdint.h>
#include <stdlib.h>
#define F(x) x
#define HEX 16
typedef bool boolean;
static uint8_t DDRD, PORTD, PIND;
static unsigned long millis() { return 0; }
static void delay(unsigned long) {}
struct SerialT { void begin(long) {} template <class T> void print(T) {} template <class T> void print(T, int) {}
                 template <class T> void println(T) {} void println() {} };
static SerialT Serial;
struct WireT { void begin() {} void setClock(long) {} void beginTransmission(uint8_t) {} void write(uint8_t) {}
               uint8_t endTransmission() { return 0; } uint8_t requestFrom(uint8_t, uint8_t) { return 2; }
               int read() { return 0; } };
static WireT Wire;
"""


def check_sketch(tmp):
    if not shutil.which("g++"):
        print("  (g++ not found: the sketch was not compiled)")
        return
    inc = tmp / "stub"
    inc.mkdir()
    (inc / "Wire.h").write_text(STUB)
    src = tmp / "sketch.cpp"
    src.write_text((ROOT / "streamlut" / "w10b_ina219_logger.ino").read_text() + "\nint main() { setup(); loop(); return 0; }\n")
    r = subprocess.run(["g++", "-std=c++11", "-fsyntax-only", "-Wall", "-I", str(inc), str(src)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    cfg = {"CFG_PROBE": 0x1FFF, "CFG_BASE": 0x019F}
    ino = (ROOT / "streamlut" / "w10b_ina219_logger.ino").read_text()
    for name, v in cfg.items():
        assert re.search(name + r" = 0x([0-9A-F]+);", ino).group(1) == f"{v:04X}", name
    # INA219: BRNG bit 13, PG bits 12-11, BADC 10-7, SADC 6-3, MODE 2-0
    assert (0b11 << 11) | (0b1111 << 7) | (0b1111 << 3) | 0b111 == 0x1FFF
    assert (0b0011 << 7) | (0b0011 << 3) | 0b111 == 0x019F
    print("  sketch: compiles against an Arduino stub; INA219 configuration words checked bit by bit")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="w10b_"))
    try:
        check_model()
        check_host(tmp)
        check_analysis(tmp)
        check_sketch(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_w10b_package: all checks passed")


if __name__ == "__main__":
    main()
