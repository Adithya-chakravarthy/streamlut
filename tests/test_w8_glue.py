"""Runs every cell of the Week 8 notebook on the Week 6b glue-test root (synthetic Week 3 data and the
tiny seed-0 models of the Week 4 / 5d glue tests), with the Verilog simulators replaced by the
board's Python model (board.emulate on the same tx.hex, compared with the same rx_expect.hex).
This tests everything but the Verilog itself: the files, the excerpts, the expected bytes, the
emulation check, the Vivado files and the report. Then the Windows script runs on the folder the
notebook wrote, against the fake board of test_board_host.py. Needs nbtest_root_w6b."""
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
ROOT = HERE.parent / "nbtest_root_w8"
shutil.rmtree(ROOT, ignore_errors=True)
for d in ("w3", "w4/models", "w5d/models"):
    shutil.copytree(W6B / d, ROOT / d)
for m in [k for k in sys.modules if k == "streamlut" or k.startswith("streamlut.")]:
    del sys.modules[m]

import build_w8_notebook as bn  # noqa: E402

ns = {"__name__": "__main__", "display": print}
W8 = ROOT / "w8"
exec("import os, sys, json, time, platform, subprocess\nfrom pathlib import Path", ns)
ns.update(ROOT=ROOT, CODE=str(ROOT / "code_w8/streamlut"), W8=W8, BOARD=W8 / "board",
          REPORT={"started": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": "laptop"})
for d in (Path(ns["CODE"]), W8 / "sim", W8 / "board"):
    d.mkdir(parents=True, exist_ok=True)
calls = []


def fake_sim(tool, wdir, name, timeout=3600):
    """The testbench's job in Python: the board's answer to tx.hex against rx_expect.hex."""
    calls.append((tool, name))
    board, rtl, pn = ns["board"], ns["rtl"], ns["pilot_np"]
    for f in (wdir / "tb_board.v", ns["BOARD"] / name / f"board_{name}.v", ns["BOARD"] / name / f"{name}.v", ns["BOARD"] / "uart.v"):
        assert f.exists(), f
    key, fo = name.split("_f")
    st = rtl.structure(pn.load_export(ns["FILES"][(key, int(fo))]))
    tx = bytes(int(v, 16) for v in (wdir / "tx.hex").read_text().split())
    rx = bytes(int(v, 16) for v in (wdir / "rx_expect.hex").read_text().split())
    assert tx[:2] == board.STRAY and f"localparam NTX = {len(tx)};" in (wdir / "tb_board.v").read_text()
    got, _ = board.emulate(st, tx, ns["DIDS"][name])
    bad = sum(a != b for a, b in zip(got, rx)) + abs(len(got) - len(rx))
    return (f"compiled\nBOARD RESULT: {len(tx)} bytes in, {len(got)} bytes back, {len(rx)} expected, {bad} MISMATCHES, error led 0\n"
            + ("PASS: board bit-exact at the UART pins" if bad == 0 else "FAIL") + "\n")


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
        ns["simulate_board"] = fake_sim

BOARD = W8 / "board"
rep = json.loads((W8 / "w8_report.json").read_text())
names = [f"{k}_f{f}" for k in ("cs", "cenv") for f in range(3)]
assert rep["names"] == names and rep["code_version"] == ns["streamlut"].__version__ and rep["baud"] == 2_000_000
assert set(rep["sims"]) == {f"{t}:{k}_f0" for t in ("iverilog", "verilator") for k in ("cs", "cenv")}
assert all(v["result"]["passed"] for v in rep["sims"].values())
assert sorted(calls) == sorted((t, f"{k}_f0") for t in ("iverilog", "verilator") for k in ("cs", "cenv"))
assert all(v["same"] for v in rep["emulate_check"].values()) and set(rep["emulate_check"]) == set(names)
for name in names:
    idx = json.loads((BOARD / name / "index.json").read_text())
    assert idx["tx_bytes"] == (BOARD / name / "tx.bin").stat().st_size and idx["rx_bytes"] == (BOARD / name / "rx_expect.bin").stat().st_size
    assert len(idx["streams"]) == 3 and idx["streams"][0]["label"].startswith("ep0 cluster")
    assert rep["files"][name]["samples"] == idx["samples"] == sum(len(e["x"]) for e in ns["TEST"][int(name[-1])])
    v = (BOARD / name / f"board_{name}.v").read_text()
    assert f"module board_{name} (" in v and f"{name} core (" in v and f"32'h{rep['generated'][name]['design_id']}" in v
    assert (BOARD / name / f"{name}.v").read_text() == ns["rtl"].verilog(ns["rtl"].structure(ns["pilot_np"].load_export(
        ns["FILES"][(name.split("_f")[0], int(name[-1]))])), name)
for f in ("uart.v", "cmod_a7.xdc", "program.tcl", "build_board.tcl", "board_host.py", "README.txt"):
    assert (BOARD / f).exists(), f
assert "foreach name {" + " ".join(names) + "}" in (BOARD / "build_board.tcl").read_text()
assert (BOARD / "board_host.py").read_text() == (HERE.parent / "streamlut" / "board_host.py").read_text()
# the Windows script on the folder the notebook wrote, against the fake board
import test_board_host as tbh  # noqa: E402
board, rtl, pn = ns["board"], ns["rtl"], ns["pilot_np"]
models = {}
for name in names:
    (BOARD / name / f"board_{name}.bit").write_bytes(b"fake")
    st = rtl.structure(pn.load_export(ns["FILES"][(name.split("_f")[0], int(name[-1]))]))
    models[name] = (st, ns["DIDS"][name], (BOARD / name / "tx.bin").read_bytes())
fb = tbh.FakeBoard(models)
r = sys.modules["streamlut.board_host"].main(["--folder", str(BOARD)], opener=fb.open, programmer=fb.program, port="FAKE")
assert r["all_passed"] and set(r["results"]) == set(names)
print("W8 NOTEBOOK GLUE TEST: PASS")
