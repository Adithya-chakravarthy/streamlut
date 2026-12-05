"""Runs every cell of the Week 5a notebook, in order, on the Week 4 glue-test output (synthetic
Week 3 data, 24 tiny Week 4 models) with the NumPy stand-in for torch.

Colab-only cells are skipped; %%writefile cells are written as the notebook would write them.
Needs nbtest_root_w4 from tests/test_w4_glue.py (it is run first if missing)."""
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

W4ROOT = HERE.parent / "nbtest_root_w4"
if not (W4ROOT / "w4/w4_report.json").exists():
    runpy.run_path(str(HERE / "test_w4_glue.py"), run_name="__main__")
ROOT = HERE.parent / "nbtest_root_w5a"
shutil.rmtree(ROOT, ignore_errors=True)
for d in ("w3", "w4"):
    shutil.copytree(W4ROOT / d, ROOT / d)
for d in ("code/streamlut", "w5a/runs"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)

fake_torch.install()
import build_w5a_notebook as bn  # noqa: E402

TINY = {"A'": {"S": dict(w1=18, w2=9), "M": dict(w1=24, w2=12)},       # as in test_w4_glue.py
        "A": {"S": dict(w1=18, w2=9), "M": dict(w1=24, w2=12)},
        "C": {"S": dict(widths=(8, 8, 8, 8, 8), head=9), "M": dict(widths=(12, 12, 8, 8, 8), head=12)},
        "E": {"S": dict(channels=4), "M": dict(channels=6)}}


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
        ns["pilot_np"].SIZES_PU.clear()
        ns["pilot_np"].SIZES_PU.update(TINY)
    if head.startswith("# 5."):                   # the Week 4 glue test used 3 + 4 episodes
        for f, d in ns["DATA"].items():
            for key, n in (("val", 3), ("val_bin", 3), ("test", 4), ("test_bin", 4)):
                d[key] = d[key][:n]

# the main loop again: everything is loaded, nothing re-scored
ns["rescore_one"] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a saved model was re-scored"))
exec(compile(next(src for _, src, _ in bn.cells() if src.startswith("# 7.")), "<rerun>", "exec"), ns)
assert len(ns["RUNS"]) == 24 and all(r["w4_check"]["same"] for r in ns["RUNS"])

pn = ns["pilot_np"]
rep = json.loads((ROOT / "w5a/w5a_report.json").read_text())
assert len(rep["runs"]) == 24 and rep["v13"]["ema_bits"] == [0, 8, 10, 12]
w4 = {(r["fold"], r["label"]): r for r in json.loads((ROOT / "w4/w4_report.json").read_text())["runs"]}
for r in rep["runs"]:
    assert r["w4_check"]["same"] and abs(r["w4_check"]["w4_f1"] - w4[(r["fold"], r["label"])]["test"]["macro_f1"]) < 1e-12
    for task, C in (("binary", 2), ("three", 3)):
        t = r[task]
        assert t["val_op"]["ema_bits"] in (0, 8, 10, 12) and len(t["episode_stats"]) == 4
        assert {row["ema_bits"] for row in t["val_sweep"]} == {0, 8, 10, 12} and len(t["val_sweep"]) <= 4 * 4 * 9
        assert len(t["test_confusion"]) == C
        assert set(t["test_diag"]["groups"]) <= set(ns["folds"][r["fold"]]["test"])
    if r["model"] != "E":                         # corrected costs: never above Week 4's
        assert r["cost"]["lut_eq"] <= w4[(r["fold"], r["label"])]["cost"]["lut_eq"]
for task in ("binary", "three"):
    assert len(rep["comparisons"][task]) == 6 and set(rep["model_cis"][task]) == {f"{k}-{s}" for k in ("A'", "A", "C", "E") for s in "SM"}
    assert len(rep["summary"][task]) == 8
bt = ns["BEARINGS"]
assert list(bt.index.names) == ["fold", "class", "bearing"] and bt.shape[1] == 8
for name in ("pu_delay_vs_fa_binary.png", "pu_f1_vs_cost_binary.png"):
    assert (ROOT / "w5a" / name).exists(), name
print("W5A NOTEBOOK GLUE TEST: PASS")
