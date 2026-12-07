"""Runs every cell of the Week 9 notebook on the Week 6b glue-test root (synthetic Week 3 data and
the tiny E-S / Eenv models), with the NumPy stand-in for torch, 3 validation and 4 test episodes
per fold (those of the Week 6b glue test). Then hls_host.py runs on the folder the notebook wrote, with Vitis replaced by a stand-in
that writes reports in the formats Vitis HLS uses; the summary must read them. The C++ itself is
compiled and checked with g++ by the notebook (cell 10) and by cnn_hls.self_test.
Needs nbtest_root_w6b (tests/test_w6b_glue.py)."""
import json
import runpy
import shutil
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import fake_torch  # noqa: E402

W6B = HERE.parent / "nbtest_root_w6b"
if not (W6B / "w6b/w6b_report.json").exists():
    runpy.run_path(str(HERE / "test_w6b_glue.py"), run_name="__main__")
ROOT = HERE.parent / "nbtest_root_w9"
shutil.rmtree(ROOT, ignore_errors=True)
for d in ("w3", "w4/models", "w5d/models"):
    shutil.copytree(W6B / d, ROOT / d)
for m in [k for k in sys.modules if k == "streamlut" or k.startswith("streamlut.")]:
    del sys.modules[m]
fake_torch.install()
import build_w9_notebook as bn  # noqa: E402

TINY = {"E": {"S": dict(channels=4), "M": dict(channels=6)}}


def show(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj)


ns = {"__name__": "__main__", "display": show}
W9 = ROOT / "w9"
exec("import os, sys, json, time, platform\nfrom pathlib import Path\nimport torch", ns)
ns.update(ROOT=ROOT, CODE=str(ROOT / "code_w9/streamlut"), W9=W9, HLS=W9 / "hls", HLS_WIN=str(W9 / "hls"), DEVICE="cuda",
          REPORT={"started": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": "laptop"})
for d in (Path(ns["CODE"]), W9, W9 / "hls"):
    d.mkdir(parents=True, exist_ok=True)

for kind, src, tag in bn.cells():
    if kind != "code":
        continue
    if tag.startswith("write:"):
        first, body = src.split("\n", 1)
        assert first == "%%writefile {CODE}/" + tag.split(":", 1)[1], first
        (Path(ns["CODE"]) / tag.split(":", 1)[1]).write_text(body)
        continue
    if tag == "local":
        continue
    t0 = time.time()
    exec(compile(src, "<cell>", "exec"), ns)
    head = src.splitlines()[0]
    print(f"--- cell '{head[:70]}' ok ({time.time() - t0:.1f} s)")
    if head.startswith("# 4."):
        ns["pilot_np"].SIZES_PU.update(TINY)
    if head.startswith("# 5."):                 # the episodes Week 6b's glue test scored (Week 9b compares with it)
        for f, d in ns["DATA"].items():
            for k, n in (("val", 3), ("val_bin", 3), ("val_speed", 3), ("test", 4), ("test_bin", 4), ("test_speed", 4)):
                d[k] = d[k][:n]

rep = json.loads((W9 / "w9_report.json").read_text())
assert rep["width"] in (8, 16) and rep["code_version"] == ns["streamlut"].__version__
assert max(rep["float_check"].values()) < 1e-4
assert set(rep["accuracy"]) == {f"{lab} fold {f}" for lab in ("E-S", "Eenv") for f in range(3)}
for k, v in rep["accuracy"].items():
    assert set(v) == {"float", "8", "16"} and v["8"]["decisions_vs_float"]["samples"] > 0
assert set(rep["hls"]) == {"es_f0", "eenv_f0"} and all(all(g["gxx"].values()) for g in rep["hls"].values())
assert all(set(g["gxx"]) == {"rt", "rt2", "fast"} for g in rep["hls"].values())
HLS = W9 / "hls"
comps = json.loads((HLS / "components.json").read_text())
assert len(comps) == 12 and sum(c["csim"] for c in comps) == 4
for c in comps:
    t = (HLS / "tcl" / f"{c['name']}.tcl").read_text()
    assert f"open_component -reset {c['name']}" in t and ("-DFAST" in t) == (c["variant"] == "fast") and ("csim_design" in t) == c["csim"]
    assert ("-DRT2" in t) == (c["variant"] == "rt2")
for name in ("es_f0", "eenv_f0"):
    for f in ("cnn.cpp", "cnn_params.h", "cnn_tb.cpp", "tb_paths.h", "stim.txt", "expect.txt"):
        assert (HLS / name / f).exists(), (name, f)
    assert str(HLS / name) in (HLS / name / "tb_paths.h").read_text()
assert "ENV 1" in (HLS / "eenv_f0" / "cnn_params.h").read_text() and "ENV 0" in (HLS / "es_f0" / "cnn_params.h").read_text()

# hls_host.py on that folder, with a stand-in for Vitis that writes reports as Vitis HLS does
CSYNTH = """<profile><PerformanceEstimates><SummaryOfTimingAnalysis><EstimatedClockPeriod>7.123</EstimatedClockPeriod></SummaryOfTimingAnalysis>
<SummaryOfOverallLatency><Best-caseLatency>3301</Best-caseLatency><Worst-caseLatency>3301</Worst-caseLatency>
<Interval-min>3302</Interval-min><Interval-max>3302</Interval-max></SummaryOfOverallLatency></PerformanceEstimates>
<AreaEstimates><Resources><BRAM_18K>6</BRAM_18K><DSP>1</DSP><FF>900</FF><LUT>1200</LUT></Resources></AreaEstimates></profile>"""
IMPL = """#=== Post-Implementation Resource usage ===
SLICE:          312
LUT:            906
FF:             1027
DSP:              1
SRL:             28
BRAM:             3
#=== Final timing ===
CP required:                     10.000
CP achieved post-synthesis:      6.208
CP achieved post-implementation: 7.345
Timing met
"""


def fake_runner(c, here):
    cdir = here / c["name"]
    (cdir / "hls/syn/report").mkdir(parents=True, exist_ok=True)
    (cdir / "hls/syn/report/csynth.xml").write_text(CSYNTH)
    (cdir / "hls/impl/report/verilog").mkdir(parents=True, exist_ok=True)
    (cdir / "hls/impl/report/verilog/export_impl.rpt").write_text(IMPL)
    log = "INFO: [HLS] csynth done\n"
    if c["csim"]:
        log += "RESULT: 4896 samples in, 2500 checked, 0 MISMATCHES\nPASS: bit-exact\n"
    return log


hh = sys.modules["streamlut.hls_host"] if "streamlut.hls_host" in sys.modules else None
if hh is None:
    import importlib
    hh = importlib.import_module("streamlut.hls_host")
s = hh.main(["--folder", str(HLS)], runner=fake_runner)
assert set(s["results"]) == {c["name"] for c in comps}
r = s["results"]["es_f0_rt_a35t"]
assert r["csim"]["passed"] and r["csim"]["checked"] == 2500 and r["synth"]["interval_max"] == 3302 and r["synth"]["dsp"] == 1
assert r["impl"] == dict(lut=906, ff=1027, dsp=1, bram=3.0, srl=28, slice=312, cp_required=10.0, cp_post_impl=7.345,
                         timing_met=True, file=r["impl"]["file"]), r["impl"]
assert s["results"]["es_f0_fast_s15"]["csim"] is None
assert (HLS / "hls_reports.zip").exists() and json.loads((HLS / "hls_summary.json").read_text())["results"]
# the Vitis path from Week 8's vivado_path.txt, both install layouts
import re  # noqa: E402
for v, want in (("C:/AMDDesignTools/2025.1/Vivado/bin/vivado.bat", "C:/AMDDesignTools/2025.1/Vitis/bin/vitis-run.bat"),
                ("C:/Xilinx/Vivado/2025.1/bin/vivado.bat", "C:/Xilinx/Vitis/2025.1/bin/vitis-run.bat")):
    got = re.sub(r"/Vivado(/[^/]*)?/bin/vivado\.bat$", lambda m: "/Vitis" + (m.group(1) or "") + "/bin/vitis-run.bat", v)
    assert got == want, (got, want)
print("W9 NOTEBOOK GLUE TEST: PASS")
