#!/usr/bin/env python3
"""StreamLUT board test (Week 8), the PC side: Windows, Python 3.9 or later, pyserial.

In C:\\streamlut_board, once build_board.tcl has made the bitstreams:

    python board_host.py

For each model and fold it programs the Cmod A7 with board_<name>.bit (Vivado in batch mode),
sends every test sample of that fold to the FPGA over the USB-UART (tx.bin) and compares every byte
the board sends back with the Python reference (rx_expect.bin): one byte per sample (the class
decision and the healthy-vs-damaged decision) and, per stream, the number of outputs and a CRC-32
of every popcount and running average. Results go to board_report.json (saved after each model).

Options:
  --only cs_f0 cenv_f0   only these model-folds
  --port COM5            the board's COM port (otherwise found automatically)
  --no-program           you program the board yourself (Vivado Hardware Manager); the script waits
  --vivado PATH          vivado.bat (otherwise found automatically)
  --window N             at most N bytes in flight from the board: use 3000 if bytes go missing
"""
import argparse
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ["cs_f0", "cs_f1", "cs_f2", "cenv_f0", "cenv_f1", "cenv_f2"]
VIVADO_GLOBS = ["C:/AMDDesignTools/*/Vivado/bin/vivado.bat", "C:/Xilinx/Vivado/*/bin/vivado.bat",
                "C:/Xilinx/*/Vivado/bin/vivado.bat", "C:/AMD/*/Vivado/bin/vivado.bat",
                "D:/AMDDesignTools/*/Vivado/bin/vivado.bat", "D:/Xilinx/Vivado/*/bin/vivado.bat",
                "D:/Xilinx/*/Vivado/bin/vivado.bat"]
REPORT_FIELDS = (("head", 1), ("n_out", 4), ("crc", 4), ("n_pre", 2), ("errors", 1), ("tail", 1))


# ----------------------------------------------------------------------------- finding things
def find_port():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    ftdi = [p for p in ports if p.vid == 0x0403]
    if len(ftdi) > 1:
        b = [p for p in ftdi if (p.serial_number or "").upper().endswith("B")]
        ftdi = b if len(b) == 1 else ftdi
    if len(ftdi) == 1:
        return ftdi[0].device
    listing = "\n".join(f"  {p.device}: {p.description} ({p.hwid})" for p in ports) or "  (none)"
    raise SystemExit("Could not tell which COM port is the Cmod A7. Ports found:\n" + listing +
                     "\nIs the board plugged in? Then run again with --port COMx (Device Manager -> Ports shows it).")


def find_vivado(given, here):
    cands = [given] if given else []
    p = here / "vivado_path.txt"                     # written by build_board.tcl
    if p.exists():
        cands.append(p.read_text().strip())
    if os.environ.get("XILINX_VIVADO"):
        cands.append(os.path.join(os.environ["XILINX_VIVADO"], "bin", "vivado.bat"))
    for g in VIVADO_GLOBS:
        cands += sorted(glob.glob(g), reverse=True)
    w = shutil.which("vivado")
    if w:
        cands.append(w)
    for c in cands:
        if c and Path(c).exists():
            return str(Path(c))
    return None


def program_with_vivado(vivado, bit, here, timeout=600):
    cmd = [vivado, "-mode", "batch", "-nojournal", "-nolog", "-notrace", "-source", str(here / "program.tcl").replace("\\", "/"),
           "-tclargs", str(bit).replace("\\", "/")]                 # Tcl reads backslashes as escapes
    try:
        out = subprocess.run(cmd, cwd=str(here), capture_output=True, text=True, errors="replace", timeout=timeout)
        text = (out.stdout or "") + (out.stderr or "")
    except Exception as e:                                     # noqa: BLE001
        text = f"could not run Vivado: {e!r}"
    return "PROGRAMMED OK" in text, text[-2500:]


def open_port(port, baud):
    import serial
    ser = serial.Serial(port, baudrate=baud, timeout=0.2, write_timeout=60)
    try:
        ser.set_buffer_size(rx_size=1 << 20, tx_size=1 << 16)
    except Exception:                                          # noqa: BLE001 (not on every platform)
        pass
    return ser


# ----------------------------------------------------------------------------- the exchange
def read_exact(ser, n, timeout):
    out = bytearray()
    t0 = time.time()
    while len(out) < n and time.time() - t0 < timeout:
        out += ser.read(n - len(out))
    return bytes(out)


def make_due(index):
    """rx bytes the board has sent once tx[:o] is in (ID excluded: offsets after the ID command)."""
    R, id_len = index["R"], index["id_len"]
    starts = [(s["tx_offset"], s) for s in index["streams"]]

    def due(o):
        o += 2
        out = id_len
        for t0, s in starts:
            if o <= t0:
                break
            first = t0 + 2 + 2 * (R - 1)                      # START, then the pre-roll
            if o >= t0 + s["tx_len"]:
                out = s["rx_offset"] + s["rx_len"]
            else:
                out = s["rx_offset"] + max(0, min(s["n"], (o - first) // 2))
        return out - id_len
    return due


def exchange(ser, tx, n_expect, due=None, window=0, chunk=1 << 16, idle=6.0, label=""):
    """Send tx while a reader thread collects the bytes back. Returns (bytes back, seconds, error)."""
    got = bytearray()
    st = dict(last=time.time(), done=False, error=None)

    def reader():
        try:
            while len(got) < n_expect:
                k = ser.in_waiting
                data = ser.read(min(max(k, 1), 1 << 16))
                if data:
                    got.extend(data)
                    st["last"] = time.time()
                elif st["done"] and time.time() - st["last"] > idle:
                    break
        except Exception as e:                                 # noqa: BLE001
            st["error"] = repr(e)

    t0 = time.time()
    st["last"] = t0
    th = threading.Thread(target=reader, daemon=True)
    th.start()
    step = max(64, min(chunk, window)) if window else chunk   # a chunk's answers fit in the window
    step -= step % 2
    shown = t0
    for a in range(0, len(tx), step):
        b = min(len(tx), a + step)
        if window:
            need = due(b) - window
            while len(got) < need and th.is_alive() and time.time() - st["last"] < idle:
                time.sleep(0.0005)
        ser.write(tx[a:b])
        if time.time() - shown > 5:
            shown = time.time()
            print(f"    {label}: {100 * b / len(tx):5.1f}% sent, {len(got):,} of {n_expect:,} bytes back "
                  f"({b / (shown - t0) / 1e3:.0f} kB/s out)", flush=True)
    st["last"] = time.time()
    st["done"] = True
    th.join()
    return bytes(got), time.time() - t0, st["error"]


def locate(index, off):
    """What byte `off` of the expected answer is: the ID packet, a stream's decision or its report."""
    if off < index["id_len"]:
        return dict(where="id packet", byte=off)
    for s in index["streams"]:
        if s["rx_offset"] <= off < s["rx_offset"] + s["rx_len"]:
            k = off - s["rx_offset"]
            if k < s["n"]:
                return dict(where="decision", stream=s["stream"], label=s.get("label"), sample=k)
            return dict(where="report", stream=s["stream"], label=s.get("label"), byte=k - s["n"])
    return dict(where="past the end", byte=off)


def unpack_report(b):
    out, i = {}, 0
    for name, n in REPORT_FIELDS:
        out[name] = int.from_bytes(b[i:i + n], "little")
        i += n
    return out


def compare(got, exp, index, n_show=12):
    """Every byte against the expected answer; the first differences located; each stream's report."""
    n = min(len(got), len(exp))
    bad, first = 0, []
    if got[:n] != exp[:n]:
        step = 1 << 16
        for a in range(0, n, step):
            g, e = got[a:a + step], exp[a:a + step]
            if g != e:
                for j in range(len(g)):
                    if g[j] != e[j]:
                        bad += 1
                        if len(first) < n_show:
                            first.append(dict(offset=a + j, got=f"{g[j]:02X}", expected=f"{e[j]:02X}", **locate(index, a + j)))
    bad += abs(len(got) - len(exp))
    crc_ok, err_flags, n_dec = 0, [], 0
    for s in index["streams"]:
        a = s["rx_offset"] + s["n"]
        if len(got) >= a + index["report_len"]:
            r = unpack_report(got[a:a + index["report_len"]])
            e = unpack_report(exp[a:a + index["report_len"]])
            crc_ok += int(r == e)
            if r["errors"]:
                err_flags.append(dict(stream=s["stream"], errors=[b for i, b in enumerate(index["err_bits"]) if r["errors"] >> i & 1]))
        lo, hi = s["rx_offset"], s["rx_offset"] + s["n"]
        if len(got) >= hi and got[lo:hi] == exp[lo:hi]:
            n_dec += s["n"]
    return dict(mismatches=bad, first_mismatches=first, streams_report_ok=crc_ok, decisions_ok=n_dec, error_flags=err_flags[:10])


def run_one(name, ser, folder, index, window=0):
    tx = (folder / "tx.bin").read_bytes()
    exp = (folder / "rx_expect.bin").read_bytes()
    assert len(tx) == index["tx_bytes"] and len(exp) == index["rx_bytes"], "tx.bin / rx_expect.bin do not match index.json"
    time.sleep(0.3)
    ser.reset_input_buffer()
    ser.write(tx[:2])                                          # ID
    idp = read_exact(ser, index["id_len"], 3.0)
    res = dict(name=name, design_id=index["design_id"], baud=index["baud"], streams=len(index["streams"]),
               samples=index["samples"], tx_bytes=len(tx), rx_expected=len(exp))
    if idp != exp[:index["id_len"]]:
        res.update(passed=False, id_ok=False, id_got=idp.hex(), id_expected=exp[:index["id_len"]].hex(),
                   note=f"the board did not answer as board_{name}: is it programmed with board_{name}.bit?")
        return res
    due = make_due(index)
    got, secs, err = exchange(ser, tx[2:], len(exp) - index["id_len"], due=due, window=window, label=name)
    got = idp + got
    cmp_ = compare(got, exp, index)
    res.update(id_ok=True, rx_received=len(got), seconds=round(secs, 1), reader_error=err, window=window, **cmp_)
    res["passed"] = bool(cmp_["mismatches"] == 0 and len(got) == len(exp) and err is None)
    if not res["passed"] and len(got) < len(exp):
        res["note"] = (f"{len(exp) - len(got):,} bytes missing: if the first mismatch is a shift, bytes were lost on the "
                       "USB link; run this one again with --window 3000")
    return res


# ----------------------------------------------------------------------------- Vivado's reports
def build_info(folder, name):
    out = {}
    t = folder / f"board_{name}_timing.txt"
    if t.exists():
        text = t.read_text(errors="replace")
        out["timing_met"] = "All user specified timing constraints are met." in text
        lines = text.splitlines()
        for i, l in enumerate(lines):
            if "WNS(ns)" in l and "TNS(ns)" in l and i + 2 < len(lines):
                v = lines[i + 2].split()
                try:
                    out["wns_ns"], out["whs_ns"] = float(v[0]), float(v[4])
                except (ValueError, IndexError):
                    pass
                break
    u = folder / f"board_{name}_util.txt"
    if u.exists():
        text = u.read_text(errors="replace")
        for key, pat in (("lut", r"\|\s*Slice LUTs\*?\s*\|\s*(\d+)"), ("ff", r"\|\s*Slice Registers\s*\|\s*(\d+)"),
                         ("lutram", r"\|\s*LUT as Memory\s*\|\s*(\d+)"), ("bram", r"\|\s*Block RAM Tile\s*\|\s*([\d.]+)"),
                         ("dsp", r"\|\s*DSPs\s*\|\s*(\d+)")):
            m = re.search(pat, text)
            if m:
                out[key] = float(m.group(1)) if "." in m.group(1) else int(m.group(1))
    return out


# ----------------------------------------------------------------------------- main
def main(argv=None, opener=open_port, programmer=None, port=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--port", default=None)
    ap.add_argument("--no-program", action="store_true")
    ap.add_argument("--vivado", default=None)
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--folder", default=None)
    args = ap.parse_args(argv)
    here = Path(args.folder) if args.folder else HERE
    names = args.only or [n for n in NAMES if (here / n / "index.json").exists()]
    if not names:
        raise SystemExit(f"No test files in {here} (the Week 8 notebook writes them).")
    missing = [n for n in names if not (here / n / f"board_{n}.bit").exists()]
    if missing:
        raise SystemExit("Bitstreams not found for " + ", ".join(missing) + ": run build_board.tcl in Vivado first "
                         "(Tcl Console: cd C:/streamlut_board   then   source build_board.tcl).")
    vivado = None
    if programmer is None and not args.no_program:
        vivado = find_vivado(args.vivado, here)
        if vivado is None:
            print("Vivado not found: you will program the board yourself for each model (or pass --vivado PATH).")
    port = port or args.port or find_port()
    print(f"Board on {port}. Models: {', '.join(names)}." + (f" Programming with {vivado}." if vivado else ""))
    try:
        import serial
        pyserial = serial.__version__
    except Exception:                                          # noqa: BLE001
        pyserial = None
    report = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), host=dict(python=platform.python_version(),
                  platform=platform.platform(), pyserial=pyserial), port=port, vivado=vivado, window=args.window, results={})
    out_path = here / "board_report.json"
    for name in names:
        folder = here / name
        index = json.loads((folder / "index.json").read_text())
        bit = folder / f"board_{name}.bit"
        print(f"\n== {name}: {index['samples']:,} samples in {len(index['streams'])} streams")
        if programmer is not None:
            ok, note = programmer(name, bit)
        elif vivado:
            print(f"  programming {bit.name} ...", flush=True)
            ok, note = program_with_vivado(vivado, bit, here)
        else:
            ans = input(f"  Program the board with {bit} (Vivado: Open Hardware Manager -> Open Target -> Auto Connect -> "
                        "Program Device), then press Enter here (s + Enter skips this one): ")
            ok, note = ans.strip().lower() != "s", "programmed by hand"
        if not ok:
            print("  programming FAILED; Vivado said:\n" + note)
            report["results"][name] = dict(name=name, passed=False, programmed=False, note=note[-1500:])
            out_path.write_text(json.dumps(report, indent=1))
            continue
        ser = opener(port, index["baud"])
        try:
            res = run_one(name, ser, folder, index, args.window)
        finally:
            ser.close()
        res["programmed"] = True
        res["build"] = build_info(folder, name)
        report["results"][name] = res
        report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        out_path.write_text(json.dumps(report, indent=1))
        if res["passed"]:
            print(f"  PASS: all {res['samples']:,} decisions and all {res['streams']} stream reports (count, CRC-32 of every "
                  f"popcount and running average) as expected, {res['seconds']:.0f} s")
        elif not res.get("id_ok", True):
            print("  FAIL: " + res["note"])
        else:
            print(f"  FAIL: {res.get('mismatches', '?')} bytes differ. {res.get('note', '')}")
            for m in res.get("first_mismatches", [])[:6]:
                print("   ", m)
    allp = all(r.get("passed") for r in report["results"].values()) and len(report["results"]) == len(names)
    report["all_passed"] = allp
    out_path.write_text(json.dumps(report, indent=1))
    print("\n" + ("ALL PASS: the board is bit-exact on every test sample of " + ", ".join(names) if allp
                  else "NOT ALL PASSED: see above") + f"\nSaved {out_path} - send this file back.")
    return report


if __name__ == "__main__":
    main()
