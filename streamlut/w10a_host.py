#!/usr/bin/env python3
"""StreamLUT Week 10a, the PC side: two extra hardware comparisons, no training.
Windows, Python 3.9 or later; nothing to install.

In C:\\streamlut_w10a (from streamlut_w10a.zip):

    python w10a_host.py

1. Vivado in batch mode: StreamLUT, raw and envelope (fold 0), out of context on the XC7S6, the
   smallest Spartan-7, at 100 MHz, with the same flow as Week 7 (vivado/run_w10a.tcl).
2. Vitis HLS: the real-time CNN (RT2) with its delay lines and weights in LUT memory and its
   multipliers in logic ("LUT only": -DRT2 -DLUTONLY), raw and envelope, on the XC7S15. The C
   simulation runs first, bit for bit against the integer model, with Week 9's cnn_params.h,
   testbench and test vectors from C:\\streamlut_cnn (hls_host.py, as in Week 9).
Then it writes w10a_summary.json and w10a_reports.zip (send both back).

Options:
  --vivado PATH    vivado.bat (otherwise found automatically)
  --vitis PATH     vitis-run.bat (otherwise found automatically)
  --skip-vivado    only the CNN builds
  --skip-hls       only the StreamLUT builds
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
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CNN_DIR = Path("C:/streamlut_cnn")
VIVADO_BUILDS = [("cs_f0", "xc7s6csga225-1"), ("cenv_f0", "xc7s6csga225-1")]
CNN_FILES = ("cnn_params.h", "cnn_tb.cpp", "tb_paths.h", "stim.txt", "expect.txt")
VGLOBS = ["C:/Xilinx/*/Vivado/bin/vivado.bat", "C:/Xilinx/Vivado/*/bin/vivado.bat", "C:/AMDDesignTools/*/Vivado/bin/vivado.bat",
          "C:/AMD/*/Vivado/bin/vivado.bat", "D:/Xilinx/*/Vivado/bin/vivado.bat", "D:/Xilinx/Vivado/*/bin/vivado.bat",
          "D:/AMDDesignTools/*/Vivado/bin/vivado.bat"]


def find_vivado(given):
    cands = [given] if given else []
    vp = Path("C:/streamlut_board/vivado_path.txt")                 # written by Week 8's build_board.tcl
    if vp.exists():
        cands.append(vp.read_text().strip())
    if os.environ.get("XILINX_VIVADO"):
        cands.append(os.path.join(os.environ["XILINX_VIVADO"], "bin", "vivado.bat"))
    for g in VGLOBS:
        cands += sorted(glob.glob(g), reverse=True)
    w = shutil.which("vivado")
    if w:
        cands.append(w)
    for c in cands:
        if c and Path(c).exists():
            return str(Path(c))
    return None


def _num(text, pat, cast=float):
    m = re.search(pat, text, re.S)
    return cast(m.group(1)) if m else None


def parse_vivado(vdir, name, part, log_text=""):
    """Resources, timing and vectorless power of one out-of-context build, from its reports."""
    stem = vdir / name / f"{name}_{part}"
    out = dict(design=name, part=part)
    files = {k: Path(f"{stem}_{k}.txt") for k in ("util", "timing", "power")}
    if not all(f.exists() for f in files.values()):
        errs = [ln for ln in log_text.splitlines() if "ERROR" in ln or "BUILD FAILED" in ln]
        out.update(built=False, errors=errs[-12:])
        return out
    u, t, p = (files[k].read_text(errors="replace") for k in ("util", "timing", "power"))
    cell = lambda txt, label: _num(txt, r"\|\s*" + re.escape(label) + r"\s*\|\s*([\d.]+)")  # noqa: E731
    wns = _num(t, r"WNS\(ns\).*?\n.*?\n\s*(-?[\d.]+)")
    out.update(built=True, lut=cell(u, "Slice LUTs"), ff=cell(u, "Slice Registers"), dsp=cell(u, "DSPs"),
               bram=cell(u, "Block RAM Tile"), lut_srl=cell(u, "LUT as Shift Register"), lut_mem=cell(u, "LUT as Memory"),
               lut_avail=_num(u, r"\|\s*Slice LUTs\s*\|(?:[^|\n]*\|){3}\s*(\d+)\s*\|", int),
               lut_pct=_num(u, r"\|\s*Slice LUTs\s*\|(?:[^|\n]*\|){4}\s*([\d.<]+)\s*\|", str),
               wns_ns=wns, fmax_mhz=round(1000 / (10 - wns), 1) if wns is not None else None,
               timing_met=(wns is not None and wns >= 0),
               power_w=cell(p, "Total On-Chip Power (W)"), static_w=cell(p, "Device Static (W)"))
    return out


def hls_power(cdir):
    for r in sorted(cdir.rglob("*power_routed.rpt")):
        v = _num(r.read_text(errors="replace"), r"\|\s*Total On-Chip Power \(W\)\s*\|\s*([\d.]+)")
        if v is not None:
            return v
    return None


def run_vivado(vivado, here, runner=None):
    vdir = here / "vivado"
    t0 = time.time()
    if runner is not None:
        text = runner(vdir)
    else:
        try:
            p = subprocess.run([vivado, "-mode", "batch", "-nojournal", "-log", "vivado_w10a.log", "-source", "run_w10a.tcl"],
                               cwd=str(vdir), capture_output=True, text=True, errors="replace", timeout=4 * 3600)
            text = (p.stdout or "") + (p.stderr or "")
        except Exception as e:                                          # noqa: BLE001
            text = f"could not run Vivado: {e!r}"
    (here / "logs").mkdir(exist_ok=True)
    (here / "logs" / "vivado_w10a_console.log").write_text(text)
    res = {f"{n}_s6": parse_vivado(vdir, n, p, text) for n, p in VIVADO_BUILDS}
    return res, round(time.time() - t0, 1)


def main(argv=None, vivado_runner=None, hls_runner=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vivado", default=None)
    ap.add_argument("--vitis", default=None)
    ap.add_argument("--skip-vivado", action="store_true")
    ap.add_argument("--skip-hls", action="store_true")
    ap.add_argument("--folder", default=None)
    ap.add_argument("--cnn-dir", default=None)
    args = ap.parse_args(argv)
    here = Path(args.folder) if args.folder else HERE
    cnn_dir = Path(args.cnn_dir) if args.cnn_dir else CNN_DIR
    summary = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), host=dict(python=platform.python_version(), platform=platform.platform()),
                   vivado=None, vivado_builds={}, hls_builds={})
    spath = here / "w10a_summary.json"

    if not args.skip_hls:                                           # check Week 9's files before anything runs
        missing = [str(cnn_dir / m / f) for m in ("es_f0", "eenv_f0") for f in CNN_FILES if not (cnn_dir / m / f).exists()]
        if missing:
            raise SystemExit("Week 9's CNN files are missing (they are written by the Week 9 notebook):\n  " + "\n  ".join(missing)
                             + "\nIf C:\\streamlut_cnn is elsewhere, run:  python w10a_host.py --cnn-dir \"D:\\...\\streamlut_cnn\"")

    if not args.skip_vivado:
        vivado = None
        if vivado_runner is None:
            vivado = find_vivado(args.vivado)
            if vivado is None:
                raise SystemExit("vivado.bat not found. Find it in File Explorer (Vivado install folder, under Vivado\\bin), "
                                 "then run:  python w10a_host.py --vivado \"C:\\...\\vivado.bat\"")
            print("Vivado:", vivado)
        summary["vivado"] = vivado
        print("[1/2] StreamLUT on the XC7S6 (2 builds, about 10-20 min) ...", flush=True)
        res, secs = run_vivado(vivado, here, vivado_runner)
        summary["vivado_builds"], summary["vivado_seconds"] = res, secs
        spath.write_text(json.dumps(summary, indent=1))
        for k, r in res.items():
            if r["built"]:
                print(f"    {k}: LUT {r['lut']:.0f} ({r['lut_pct']} %), FF {r['ff']:.0f}, DSP {r['dsp']:.0f}, BRAM {r['bram']:g}, "
                      f"WNS {r['wns_ns']} ns (fmax {r['fmax_mhz']} MHz), timing {'met' if r['timing_met'] else 'NOT met'}, "
                      f"power {r['power_w']} W", flush=True)
            else:
                print(f"    {k}: NOT BUILT - {(r['errors'] or ['see logs/vivado_w10a_console.log'])[-1][:160]}", flush=True)

    if not args.skip_hls:
        print("[2/2] The real-time CNN with LUTs only on the XC7S15 (2 builds, about 20-40 min) ...", flush=True)
        sys.path.insert(0, str(here))
        import hls_host                                             # the Week 9 runner, shipped next to this file
        hargs = ["--folder", str(here)] + (["--vitis", args.vitis] if args.vitis else [])
        hs = hls_host.main(hargs, runner=hls_runner, final_note=False)
        for name, r in hs["results"].items():
            r["power_w"] = hls_power(here / name)
        summary["hls_builds"], summary["vitis"] = hs["results"], hs.get("vitis")

    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    spath.write_text(json.dumps(summary, indent=1))
    with zipfile.ZipFile(here / "w10a_reports.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(spath, "w10a_summary.json")
        for f in sorted((here / "logs").glob("*.log")) if (here / "logs").exists() else []:
            z.write(f, f"logs/{f.name}")
        vdir = here / "vivado"
        for f in sorted(vdir.glob("*/*.txt")) + sorted(vdir.glob("*.log")):
            z.write(f, f"vivado/{f.relative_to(vdir).as_posix()}")
        for name in summary["hls_builds"]:
            for f in sorted((here / name).rglob("*.rpt")) + sorted((here / name).rglob("csynth.xml")):
                z.write(f, f"{name}/{f.relative_to(here / name).as_posix()}")
    print(f"\nSaved {spath} and {here / 'w10a_reports.zip'} - send both back.")
    return summary


if __name__ == "__main__":
    main()
