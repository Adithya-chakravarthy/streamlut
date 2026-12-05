"""Runs every cell of the Week 5b notebook, in order, on the Week 4 glue-test output (synthetic
Week 3 data and tiny Week 4 models) with the NumPy stand-in for torch and tiny W5b models.

Colab-only cells are skipped; %%writefile cells are written as the notebook would write them.
Needs nbtest_root_w4 from tests/test_w4_glue.py (it is run first if missing)."""
import json
import runpy
import shutil
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import fake_torch  # noqa: E402

W4ROOT = HERE.parent / "nbtest_root_w4"
if not (W4ROOT / "w4/w4_report.json").exists():
    runpy.run_path(str(HERE / "test_w4_glue.py"), run_name="__main__")
ROOT = HERE.parent / "nbtest_root_w5b"
shutil.rmtree(ROOT, ignore_errors=True)
for d in ("w3", "w4"):
    shutil.copytree(W4ROOT / d, ROOT / d)
for d in ("code/streamlut", "w5b/runs", "w5b/models"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)

fake_torch.install()
import build_w5b_notebook as bn  # noqa: E402

TINY = {"F": {"S": dict(w1=18, w2=9)}, "D": {"S": dict(widths=(8, 8, 8, 8, 8), head=9)},
        "Cr": {"S": dict(widths=(8, 8, 8, 8, 8), head=9)}}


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
        ns["pilot_np"].SIZES_PU.update(TINY)
    if head.startswith("# 5."):
        for f, d in ns["DATA"].items():
            for key, n in (("val", 3), ("val_bin", 3), ("test", 4), ("test_bin", 4)):
                d[key] = d[key][:n]
    if head.startswith("# 6."):
        ns["CFG"].update(steps=4, per_class=2, out_len=8, win_per_crop=2, decay_every=1)

# the main loop again: everything is loaded, nothing retrained
ns["run_one"] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a saved run was redone"))
exec(compile(next(src for _, src, _ in bn.cells() if src.startswith("# 8.")), "<rerun>", "exec"), ns)
n_runs = len(ns["RUNS_CFG"]) * 3
assert len(ns["RUNS"]) == n_runs == 11 * 3

pn = ns["pilot_np"]
rep = json.loads((ROOT / "w5b/w5b_report.json").read_text())
assert len(rep["runs"]) == n_runs and rep["decision"]["verdict"] in ("learned delays win", "fixed delays win", "no difference shown")
labels = {r["label"] for r in rep["runs"]}
assert labels == {"F36", "F96", "F192", "Fd0", "Fd0.01", "Fd0.04", "Fd0.16", "Fd0.64", "C", "Cr", "D"}
for r in rep["runs"]:
    b = r["binary"]
    assert len(b["episode_stats"]) == 4 and len(b["test_confusion"]) == 2
    if r["kind"] == "F":
        assert r["R"] == 683 and len(r["train_curve"]) > 0
        assert (ROOT / f"w5b/models/fold{r['fold']}_{r['label']}_int.npz").exists()
        ex = pn.load_export(ROOT / f"w5b/models/fold{r['fold']}_{r['label']}_int.npz")
        assert len(ex["layers"][0]["delays"]) == r["K"]
        if r["lam"]:
            assert len(r["decay_log"]) > 0
    if r["label"] in ("Fd0", "C"):                    # Week 4 models, not retrained
        assert r["kind"] == "W4" and not r["train_curve"]
w4 = {(r["fold"], r["label"]): r for r in json.loads((ROOT / "w4/w4_report.json").read_text())["runs"]}
for r in rep["runs"]:
    if r["label"] == "C":                             # the corrected cost never exceeds Week 4's
        assert r["cost"]["lut_eq"] <= w4[(r["fold"], "C-S")]["cost"]["lut_eq"]
assert len(rep["comparisons"]) == 4 and (ROOT / "w5b/pu_taps_pareto.png").exists()
for f, (k, lam) in rep["decision"]["choice"].items():
    assert k in ("F36", "F96", "F192") and lam.startswith("Fd") and lam != "Fd0"
print("W5B NOTEBOOK GLUE TEST: PASS")
