#!/usr/bin/env python3
"""StreamLUT Week 9, the PC side: builds the CNN baseline with Vitis HLS (2025.1) and collects
the numbers. Windows, Python 3.9 or later; nothing to install.

In C:\\streamlut_cnn (written by the Week 9 notebook):

    python hls_host.py

For each component in components.json (model x variant x chip) it runs
    vitis-run --mode hls --tcl tcl/<component>.tcl
which does the C simulation (once per model: the C++ against the Python integer model, bit for
bit), the synthesis, and the Vivado implementation out of context at 100 MHz. Then it reads the
reports and writes hls_summary.json and hls_reports.zip (send both back).

Options:
  --vitis PATH    vitis-run.bat (otherwise found automatically)
  --only NAME...  only these components (for example es_f0_rt_a35t)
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
GLOBS = ["C:/AMDDesignTools/*/Vitis/bin/vitis-run.bat", "C:/Xilinx/Vitis/*/bin/vitis-run.bat",
         "C:/Xilinx/*/Vitis/bin/vitis-run.bat", "C:/AMD/*/Vitis/bin/vitis-run.bat",
         "D:/AMDDesignTools/*/Vitis/bin/vitis-run.bat", "D:/Xilinx/Vitis/*/bin/vitis-run.bat",
         "D:/Xilinx/*/Vitis/bin/vitis-run.bat"]


def find_vitis(given):
    cands = [given] if given else []
    vp = Path("C:/streamlut_board/vivado_path.txt")                 # written by Week 8's build_board.tcl
    if vp.exists():
        v = vp.read_text().strip().replace("\\", "/")
        cands.append(re.sub(r"/Vivado(/[^/]*)?/bin/vivado\.bat$", lambda m: "/Vitis" + (m.group(1) or "") + "/bin/vitis-run.bat", v))
    for env in ("XILINX_VITIS", "XILINX_HLS"):
        if os.environ.get(env):
            cands.append(os.path.join(os.environ[env], "bin", "vitis-run.bat"))
    for g in GLOBS:
        cands += sorted(glob.glob(g), reverse=True)
    w = shutil.which("vitis-run")
    if w:
        cands.append(w)
    for c in cands:
        if c and Path(c).exists():
            return str(Path(c))
    return None


def _num(text, pat, cast=float):
    m = re.search(pat, text)
    return cast(m.group(1)) if m else None


def parse_component(cdir, log_text):
    """What the reports say: C simulation, the synthesis estimate (latency = clocks per sample),
    and the post-implementation resources and timing."""
    out = dict(csim=None)
    m = re.search(r"RESULT: (\d+) samples in, (\d+) checked, (\d+) MISMATCHES", log_text)
    if m:
        out["csim"] = dict(samples=int(m.group(1)), checked=int(m.group(2)), mismatches=int(m.group(3)),
                           passed="PASS: bit-exact" in log_text)
    for x in sorted(cdir.rglob("csynth.xml")):
        t = x.read_text(errors="replace")
        out["synth"] = dict(latency_best=_num(t, r"<Best-caseLatency>(\d+)<", int), latency_worst=_num(t, r"<Worst-caseLatency>(\d+)<", int),
                            interval_min=_num(t, r"<Interval-min>(\d+)<", int), interval_max=_num(t, r"<Interval-max>(\d+)<", int),
                            est_clock_ns=_num(t, r"<EstimatedClockPeriod>([\d.]+)<"),
                            lut=_num(t, r"<LUT>(\d+)</LUT>", int), ff=_num(t, r"<FF>(\d+)</FF>", int),
                            dsp=_num(t, r"<DSP(?:48E)?>(\d+)</DSP(?:48E)?>", int), bram18=_num(t, r"<BRAM_18K>(\d+)</BRAM_18K>", int),
                            file=str(x.relative_to(cdir)))
        break
    impl = {}
    for r in sorted(cdir.rglob("*.rpt")):
        if "impl" not in str(r).replace("\\", "/"):
            continue
        t = r.read_text(errors="replace")
        if "Post-Implementation Resource usage" in t or "CP achieved post-implementation" in t:
            impl = dict(lut=_num(t, r"\bLUT:\s+(\d+)", int), ff=_num(t, r"\bFF:\s+(\d+)", int), dsp=_num(t, r"\bDSP:\s+(\d+)", int),
                        bram=_num(t, r"\bBRAM:\s+([\d.]+)"), srl=_num(t, r"\bSRL:\s+(\d+)", int), slice=_num(t, r"\bSLICE:\s+(\d+)", int),
                        cp_required=_num(t, r"CP required:\s+([\d.]+)"), cp_post_impl=_num(t, r"CP achieved post-implementation:\s+([\d.]+)"),
                        timing_met=("Timing met" in t) and "Timing not met" not in t, file=str(r.relative_to(cdir)))
            break
    out["impl"] = impl or None
    return out


def main(argv=None, runner=None, final_note=True):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vitis", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--folder", default=None)
    args = ap.parse_args(argv)
    here = Path(args.folder) if args.folder else HERE
    comps = json.loads((here / "components.json").read_text())
    if args.only:
        comps = [c for c in comps if c["name"] in args.only]
    vitis = None
    if runner is None:
        vitis = find_vitis(args.vitis)
        if vitis is None:
            raise SystemExit("vitis-run.bat not found. Find it in File Explorer (it is in the Vitis install folder, under "
                             "Vitis\\bin), then run:  python hls_host.py --vitis \"C:\\...\\vitis-run.bat\"")
        print("Vitis:", vitis)
    (here / "logs").mkdir(exist_ok=True)
    summary_path = here / "hls_summary.json"
    summary = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), host=dict(python=platform.python_version(), platform=platform.platform()),
                   vitis=vitis, results={})
    if summary_path.exists():
        try:
            old = json.loads(summary_path.read_text())
            summary["results"].update(old.get("results", {}))
        except Exception:                                           # noqa: BLE001
            pass
    for i, c in enumerate(comps):
        name = c["name"]
        print(f"[{i + 1}/{len(comps)}] {name}: {'C simulation, ' if c['csim'] else ''}synthesis, implementation ...", flush=True)
        t0 = time.time()
        tcl = here / "tcl" / f"{name}.tcl"
        if runner is not None:
            text = runner(c, here)
        else:
            try:
                p = subprocess.run([vitis, "--mode", "hls", "--tcl", str(tcl).replace("\\", "/")], cwd=str(here),
                                   capture_output=True, text=True, errors="replace", timeout=4 * 3600)
                text = (p.stdout or "") + (p.stderr or "")
            except Exception as e:                                  # noqa: BLE001
                text = f"could not run vitis-run: {e!r}"
        (here / "logs" / f"{name}.log").write_text(text)
        res = parse_component(here / name, text)
        res.update({k: v for k, v in c.items() if k != "csim"}, csim_run=bool(c["csim"]),
                   seconds=round(time.time() - t0, 1), log_tail=text.strip().splitlines()[-25:])
        summary["results"][name] = res
        summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        summary_path.write_text(json.dumps(summary, indent=1))
        im, sy, cs = res.get("impl") or {}, res.get("synth") or {}, res.get("csim")
        line = f"    {time.time() - t0:.0f} s"
        if cs:
            line += f" | C simulation {'PASS' if cs['passed'] else 'FAIL'} ({cs['checked']:,} samples, {cs['mismatches']} mismatches)"
        if sy:
            line += f" | {sy.get('interval_max') or sy.get('latency_worst')} clocks per sample"
        if im:
            line += (f" | LUT {im.get('lut')} FF {im.get('ff')} DSP {im.get('dsp')} BRAM {im.get('bram')} | "
                     f"{im.get('cp_post_impl')} ns, timing {'met' if im.get('timing_met') else 'NOT met'}")
        else:
            line += " | no implementation report found (see logs)"
        print(line, flush=True)
    with zipfile.ZipFile(here / "hls_reports.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((here / "logs").glob("*.log")):
            z.write(f, f"logs/{f.name}")
        for c in comps:
            cdir = here / c["name"]
            for f in list(cdir.rglob("*.rpt")) + list(cdir.rglob("csynth.xml")):
                z.write(f, f"{c['name']}/{f.relative_to(cdir)}")
    if final_note:
        print(f"\nSaved {summary_path} and {here / 'hls_reports.zip'} - send both back.")
    return summary


if __name__ == "__main__":
    main()
