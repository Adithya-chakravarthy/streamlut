"""Runs every cell of the Week 7 notebook on the Week 6b glue-test root (synthetic Week 3 data and
the tiny seed-0 models of the Week 4 / 5d glue tests), with the simulators replaced by the
Python testbench (rtl.check_files: the same stim.txt / expect.txt files, the hardware-arithmetic
model in place of the RTL). This tests everything but the Verilog itself: the files, the wiring
check, the result parsing, the Vivado script and the report.

A deliberately wrong expect.txt must be caught. Needs nbtest_root_w6b (tests/test_w6b_glue.py)."""
import json
import runpy
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

W6B = HERE.parent / "nbtest_root_w6b"
if not (W6B / "w6b/w6b_report.json").exists():
    runpy.run_path(str(HERE / "test_w6b_glue.py"), run_name="__main__")
ROOT = HERE.parent / "nbtest_root_w7"
shutil.rmtree(ROOT, ignore_errors=True)
for d in ("w3", "w4/models", "w5d/models"):
    shutil.copytree(W6B / d, ROOT / d)
for m in [k for k in sys.modules if k == "streamlut" or k.startswith("streamlut.")]:
    del sys.modules[m]

import build_w7_notebook as bn  # noqa: E402

ns = {"__name__": "__main__", "display": print}
W7 = ROOT / "w7"
exec("import os, sys, json, time, platform\nfrom pathlib import Path", ns)
ns.update(ROOT=ROOT, CODE=str(ROOT / "code_w7/streamlut"), W7=W7, HW=W7 / "hw",
          REPORT={"started": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": "laptop"})
for d in (Path(ns["CODE"]), W7 / "rtl", W7 / "sim", W7 / "hw"):
    d.mkdir(parents=True, exist_ok=True)
calls = []


def fake_sim(tool, wdir, name, timeout=7200):
    """The testbench's job in Python on the files the notebook wrote."""
    calls.append((tool, name))
    rtl, pn = ns["rtl"], ns["pilot_np"]
    key, f = name.split("_f")
    ex = pn.load_export(ns["FILES"][(key, int(f))])
    assert (W7 / "rtl" / name / f"{name}.v").exists() and (W7 / "rtl" / name / "tb.v").exists()
    return "compiled\n" + rtl.check_files(rtl.structure(ex), wdir / "stim.txt", wdir / "expect.txt") + "\n"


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
    if head.startswith("# 5."):
        for f in ns["TEST"]:
            ns["TEST"][f] = ns["TEST"][f][:3]
    if head.startswith("# 7."):
        ns["simulate_rtl"] = fake_sim

rep = json.loads((W7 / "w7_report.json").read_text())
assert rep["all_bit_exact"] is True and rep["code_version"] == ns["streamlut"].__version__
assert set(rep["generated"]) == {f"{k}_f{f}" for k in ("cs", "cenv") for f in range(3)}
assert all(g["wiring_check"] for g in rep["generated"].values())
assert set(rep["smoke"]) == {f"{t}:{k}_f0" for t in ("iverilog", "verilator") for k in ("cs", "cenv")}
for name, v in rep["full"].items():
    r = v["result"]
    assert r["passed"] and r["mismatches"] == 0 and r["checked"] == v["files"]["checked"]
    assert r["samples"] == v["files"]["samples"] and r["preroll"] == r["samples"] - r["checked"] > 0
    R = rep["generated"][name]["R"]
    assert r["preroll"] == v["episodes"] * (R - 1)
    assert not (W7 / "sim" / f"full_{name}" / "stim.txt").exists()            # the big files are removed
assert sorted(calls) == sorted([(t, f"{k}_f0") for t in ("iverilog", "verilator") for k in ("cs", "cenv")]
                               + [("verilator", f"{k}_f{f}") for k in ("cs", "cenv") for f in range(3)])
tcl = (W7 / "hw" / "run_all.tcl").read_text()
assert tcl.count("\nif {[catch {build $here") == 8 and "xc7s15csga225-1" in tcl and "xc7a35tcpg236-1" in tcl
for name in ("cs_f0", "cs_f1", "cs_f2", "cenv_f0", "cenv_f1", "cenv_f2"):
    v = (W7 / "hw" / name / f"{name}.v").read_text()
    assert f"module {name} (" in v and v.rstrip().endswith("endmodule")
assert "envelope, stage E2" in (W7 / "hw" / "cenv_f0" / "cenv_f0.v").read_text()
assert "envelope, stage" not in (W7 / "hw" / "cs_f0" / "cs_f0.v").read_text()
# a wrong expectation must be caught by the same path
rtl, pn = ns["rtl"], ns["pilot_np"]
ex = pn.load_export(ns["FILES"][("cenv", 1)])
e = ns["TEST"][1][0]
wdir = W7 / "sim" / "wrong"
wdir.mkdir(parents=True, exist_ok=True)
streams_ = [(e["x"], pn.speed_bit(e["cond"]))]
stim, exp = rtl.stimulus(ex["R"], streams_), rtl.expected(ex, streams_)
exp["pc"] = exp["pc"].copy()
exp["pc"][100, 1] += 1
rtl.write_stimulus(wdir / "stim.txt", wdir / "expect.txt", stim, exp)
res = rtl.parse_result(rtl.check_files(rtl.structure(ex), wdir / "stim.txt", wdir / "expect.txt"))
assert res["mismatches"] == 1 and not res["passed"]
# the speed bit matters for Cenv: the same stream with the other speed gives other outputs (in general)
alt = rtl.expected(ex, [(e["x"], 1 - pn.speed_bit(e["cond"]))])
print("speed bit changes", int((alt["pc"] != rtl.expected(ex, streams_)["pc"]).any(axis=1).sum()), "of", len(alt["pc"]), "outputs")
print("W7 NOTEBOOK GLUE TEST: PASS")
