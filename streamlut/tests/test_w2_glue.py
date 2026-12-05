"""Runs every cell of the Week 2 notebook, in order, on the synthetic Week 1 data, with the
NumPy stand-in for torch (tests/fake_torch.py) and tiny model sizes.

Colab-only cells (pip, Drive/GPU) are replaced by a local stand-in; %%writefile cells are
written exactly as the notebook would write them. Needs nbtest_root/w1 from
tests/test_notebook_glue.py (it is run first if missing)."""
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

ROOT = HERE.parent / "nbtest_root"
if not (ROOT / "w1/folds.json").exists():
    runpy.run_path(str(HERE / "test_notebook_glue.py"), run_name="__main__")
for d in ("w2",):
    shutil.rmtree(ROOT / d, ignore_errors=True)
for d in ("code/streamlut", "w2/runs", "w2/models"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)

fake_torch.install()
import build_w2_notebook as bn  # noqa: E402

TINY = {"A'": {"S": dict(w1=16, w2=8), "M": dict(w1=24, w2=16)},
        "C": {"S": dict(widths=(8, 8, 8, 8, 8), head=8), "M": dict(widths=(12, 12, 8, 8, 8), head=16)},
        "E": {"S": dict(channels=4), "M": dict(channels=6)}}


def show(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj)


ns = {"__name__": "__main__", "display": show}
exec("import os, sys, json, time, platform\nfrom pathlib import Path\nimport torch", ns)
ns.update(ROOT=ROOT, CODE=str(ROOT / "code/streamlut"), PLATFORM="local-test", GPU=True,
          DEVICE="cuda", REPORT={"started": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": "fake"})
for m in [k for k in sys.modules if k == "streamlut" or k.startswith("streamlut.")]:
    del sys.modules[m]                     # import the files written by the notebook

main_runs = 0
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
    if head.startswith("# 6."):                       # shrink the pilot for the stand-in
        ns["pilot_np"].SIZES.clear()
        ns["pilot_np"].SIZES.update(TINY)
        ns["CFG"].update(steps=2, per_class=2, out_len=8)
        for f in ns["DATA"]:
            ns["DATA"][f]["val"] = ns["DATA"][f]["val"][:3]
            ns["DATA"][f]["test"] = ns["DATA"][f]["test"][:4]
    if head.startswith("# 8."):
        main_runs += 1

# the main loop again: every run must be skipped, not retrained
ns["run_one"] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a saved run was retrained"))
exec(compile(next(src for _, src, _ in bn.cells() if src.startswith("# 8.")), "<rerun>", "exec"), ns)
assert len(ns["RUNS"]) == 18

rep = json.loads((ROOT / "w2/w2_report.json").read_text())
assert rep["protocol_hash"] == ns["protocol"].protocol_hash() and len(rep["runs"]) == 18
assert set(rep["g0"]) >= {"criterion_1", "criterion_2", "paired", "auto_pass"}
assert len(rep["g0"]["paired"]) == 3 * 2 + 3
assert len(list((ROOT / "w2/runs").glob("*.json"))) == 18
assert len(list((ROOT / "w2/models").glob("*_int.npz"))) == 12
assert len(list((ROOT / "w2/models").glob("*.pt"))) == 6
for name in ("pilot_f1_vs_cost.png", "pilot_f1_vs_delay.png", "protocol_v1_2.json"):
    assert (ROOT / "w2" / name).exists(), name
# an exported integer model reproduces its own cost estimate and runs on a test episode
pn = ns["pilot_np"]
ex = pn.load_export(ROOT / "w2/models/fold1_C-S_int.npz")
pc = pn.dwn_forward_np(ex, ns["DATA"][1]["test"][0]["x"][:3000])
assert pc.shape == (3000 - ex["R"] + 1, 4)
run = json.loads((ROOT / "w2/runs/fold1_C-S.json").read_text())
layers = [dict(mapping=L["mapping"], delays=tuple(L["delays"]), n_src=L["n_src"], width=L["width"])
          for L in ex["layers"]]
assert pn.dwn_cost(layers)["lut_eq"] == run["cost"]["lut_eq"]
print("W2 NOTEBOOK GLUE TEST: PASS")
