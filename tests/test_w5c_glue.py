"""Runs every cell of the Week 5c notebook, in order, on the Week 5b glue-test output (synthetic
Week 3 data, tiny Week 4 and Week 5b models) with the NumPy stand-in for torch.

Colab-only cells are skipped; %%writefile cells are written as the notebook would write them.
Needs nbtest_root_w5b from tests/test_w5b_glue.py (it is run first if missing)."""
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

W5B = HERE.parent / "nbtest_root_w5b"
if not (W5B / "w5b/w5b_report.json").exists():
    runpy.run_path(str(HERE / "test_w5b_glue.py"), run_name="__main__")
ROOT = HERE.parent / "nbtest_root_w5c"
shutil.rmtree(ROOT, ignore_errors=True)
for d in ("w3", "w4", "w5b"):
    shutil.copytree(W5B / d, ROOT / d)
for d in ("code/streamlut", "w5c/runs"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)

fake_torch.install()
import build_w5c_notebook as bn  # noqa: E402

TINY_E = {"S": dict(channels=4), "M": dict(channels=6)}          # as in test_w4_glue.py


def show(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj)


ns = {"__name__": "__main__", "display": show}
exec("import os, sys, json, time, platform\nfrom pathlib import Path\nimport torch", ns)
ns.update(ROOT=ROOT, CODE=str(ROOT / "code/streamlut"), DEVICE="cuda",
          REPORT={"started": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": "fake"})
for m in [k for k in sys.modules if k == "streamlut" or k.startswith("streamlut.")]:
    del sys.modules[m]

for kind, src, tag in bn.cells():
    if kind != "code":
        continue
    if tag.startswith("write:"):
        first, body = src.split("\n", 1)
        assert first == "%%writefile {CODE}/" + tag.split(":", 1)[1], first
        (ROOT / "code/streamlut" / tag.split(":", 1)[1]).write_text(body)
        continue
    if tag == "colab":
        continue
    t0 = time.time()
    exec(compile(src, "<cell>", "exec"), ns)
    head = src.splitlines()[0]
    print(f"--- cell '{head[:70]}' ok ({time.time() - t0:.1f} s)")
    if head.startswith("# 4."):
        ns["pilot_np"].SIZES_PU["E"] = TINY_E
    if head.startswith("# 5."):
        for f, d in ns["DATA"].items():
            for key, n in (("val", 3), ("val_bin", 3), ("test", 4), ("test_bin", 4)):
                d[key] = d[key][:n]

# the main loop again: everything is loaded, nothing re-scored
ns["score_one"] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a saved model was re-scored"))
exec(compile(next(src for _, src, _ in bn.cells() if src.startswith("# 7.")), "<rerun>", "exec"), ns)
assert len(ns["RUNS"]) == 19 * 3

rep = json.loads((ROOT / "w5c/w5c_report.json").read_text())
assert len(rep["runs"]) == 57 and rep["v14"] == {"ema_bits": 12, "theta": 0.0, "k": 1}
labels = {r["label"] for r in rep["runs"]}
assert labels == {"A'-S", "A'-M", "C-S", "C-M", "A-S", "A-M", "Fd0-S", "Fd0-M", "E-S", "E-M", "F36", "F96", "F192",
                  "Fd0.01", "Fd0.04", "Fd0.16", "Fd0.64", "Cr", "D"}
w4 = {(r["fold"], r["label"]): r for r in json.loads((ROOT / "w4/w4_report.json").read_text())["runs"]}
for r in rep["runs"]:
    for task, C in (("binary", 2), ("three", 3)):
        t = r[task]
        assert t["stage"] == {"ema_bits": 12, "theta": 0.0, "k": 1} and len(t["episode_stats"]) == len(t["episode_stats_raw"]) == 4
        assert len(t["curve_bits"]) == 4 and [c["ema_bits"] for c in t["curve_bits"]] == [0, 8, 10, 12]
        assert abs(t["curve_bits"][0]["macro_f1"] - t["test_raw"]["macro_f1"]) < 1e-12
        assert abs(t["curve_bits"][-1]["macro_f1"] - t["test"]["macro_f1"]) < 1e-12
        assert len(t["test_confusion"]) == C
    if r["label"] in ("A-S", "A-M", "C-S", "C-M"):     # the 3-class result with no decision stage = Week 4's plain argmax
        assert abs(r["three"]["test_raw"]["macro_f1"] - w4[(r["fold"], r["label"])]["test_argmax"]["macro_f1"]) < 1e-12
assert rep["w5b_decision"]["verdict"] in ("learned delays win", "fixed delays win", "no difference shown")
assert len(rep["comparisons"]) == 11 and all(set(c) == {"v14", "no_stage"} for c in rep["comparisons"].values())
for name in ("pu_f1_vs_cost_v14.png", "pu_running_average.png"):
    assert (ROOT / "w5c" / name).exists(), name
print("W5C NOTEBOOK GLUE TEST: PASS")
