"""Week 10a: writes streamlut_w10a.zip. Extract it to C:\\ ; it holds one folder, streamlut_w10a.

Two extra hardware comparisons, no training (run on Windows with `python w10a_host.py`):
  1. StreamLUT, raw and envelope (fold 0), out of context on the XC7S6, the smallest Spartan-7,
     at 100 MHz: the Week 7 Verilog (hardware/streamlut_verilog) and the Week 7 Vivado flow.
  2. The real-time CNN (RT2) with every memory in LUTs and the multipliers in logic (-DRT2
     -DLUTONLY), raw and envelope, on the XC7S15, with Week 9's cnn_params.h, testbench and test
     vectors from C:\\streamlut_cnn. The new cnn.cpp is Week 9's plus the LUTONLY lines.
Also in the zip: the Arduino logger for the INA219 (Week 10b).

Run from the repository root:  python build_w10a_package.py [streamlut_w10a.zip]
"""
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from streamlut import cnn_hls  # noqa: E402

ROOT, CNN = "C:/streamlut_w10a", "C:/streamlut_cnn"
# Front ends of the Week 9 fold-0 CNNs (E-S: the code; Eenv: the code, the envelope and the speed bit).
# With these, cnn_hls.top_cpp reproduces hardware/cnn_hls/<model>/cnn.cpp exactly, plus the LUTONLY lines.
MODELS = {"es_f0": dict(raw=1, env=0, speed=0), "eenv_f0": dict(raw=1, env=1, speed=1)}
DESIGNS = ("cs_f0", "cenv_f0")
PART = "xc7s6csga225-1"

README = r"""StreamLUT Week 10a (7 Dec 2026): two extra hardware comparisons, no training.

Needs: Vivado and Vitis 2025.1 (as in Weeks 7 and 9) and C:\streamlut_cnn from Week 9.

Run in a Command Prompt:
    cd C:\streamlut_w10a
    python w10a_host.py
About 40-60 minutes, unattended. Then send back:
    C:\streamlut_w10a\w10a_summary.json
    C:\streamlut_w10a\w10a_reports.zip

What it builds:
  1. StreamLUT raw and envelope (fold 0) on the XC7S6 (Vivado, out of context, 100 MHz).
  2. The real-time CNN with LUTs only (no DSP slice, no block RAM) on the XC7S15 (Vitis HLS),
     raw and envelope, with a C simulation first.

Folder:
  w10a_host.py, hls_host.py      the runners
  vivado\                        run_w10a.tcl and the two StreamLUT Verilog files
  es_f0\, eenv_f0\               cnn.cpp (Week 9's, plus the LUT-only lines)
  tcl\, components.json          the two Vitis HLS builds
  arduino\w10_ina219_logger\     the INA219 logger for Week 10b (Arduino IDE)
"""


def vivado_tcl():
    """Week 7's run_all.tcl with the same build procedure, for the XC7S6 only."""
    src = (HERE / "results" / "vivado_streamlut" / "run_all.tcl").read_text()
    proc = src[src.index("set here [pwd]"):src.index("set failed {}")]
    lines = ["# StreamLUT Week 10a: StreamLUT out of context on the XC7S6 at 100 MHz, with Week 7's build procedure.",
             "# Run by w10a_host.py:  vivado -mode batch -source run_w10a.tcl  (in this folder).",
             proc.rstrip(), "set failed {}"]
    for d in DESIGNS:
        lines.append(f"if {{[catch {{build $here {d} {PART} 10.000}} err]}} {{ puts \"BUILD FAILED: {d} {PART}: $err\"; "
                     f"lappend failed {d}_s6; catch {{close_project}}; cd $here }}")
    lines.append('puts "ALL BUILDS DONE; failed: $failed"')
    return "\n".join(lines) + "\n"


def files():
    """{path in the zip: bytes}"""
    out = {}
    p = "streamlut_w10a/"
    out[p + "README_W10A.txt"] = README.replace("\n", "\r\n").encode()
    out[p + "w10a_host.py"] = (HERE / "streamlut" / "w10a_host.py").read_bytes()
    out[p + "hls_host.py"] = (HERE / "streamlut" / "hls_host.py").read_bytes()
    out[p + "vivado/run_w10a.tcl"] = vivado_tcl().encode()
    for d in DESIGNS:
        out[p + f"vivado/{d}/{d}.v"] = (HERE / "hardware" / "streamlut_verilog" / f"{d}.v").read_bytes()
    comps = []
    for m, fe in MODELS.items():
        out[p + f"{m}/cnn.cpp"] = cnn_hls.top_cpp(dict(n_classes=3, layers=[None] * 5, fe=fe), m).encode()
        out[p + f"tcl/{m}_rt2lut_s15.tcl"] = cnn_hls.component_tcl(ROOT, m, "rt2lut", "s15", csim=True, params_dir=CNN).encode()
        comps.append(dict(model=m, variant="rt2lut", part="s15", name=f"{m}_rt2lut_s15", csim=True))
    out[p + "components.json"] = json.dumps(comps, indent=1).encode()
    out[p + "arduino/w10_ina219_logger/w10_ina219_logger.ino"] = (HERE / "streamlut" / "w10_ina219_logger.ino").read_bytes()
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    dest = Path(argv[0]) if argv else HERE / "streamlut_w10a.zip"
    fs = files()
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in fs.items():
            z.writestr(name, data)
    print(f"wrote {dest} ({len(fs)} files)")
    return dest


if __name__ == "__main__":
    main()
