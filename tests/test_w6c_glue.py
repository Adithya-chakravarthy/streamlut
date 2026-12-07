"""Runs every cell of the Week 6c notebook on the Week 6 glue-test root (the synthetic AFDB that
test_w6_glue.py served and downloaded, its folds and its 20 tiny runs), with the NumPy
stand-in for torch and tiny models. The laptop setup cells are replaced by stand-ins.
Then the main loop again: everything must load, nothing is retrained."""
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

W6 = HERE.parent / "nbtest_root_w6"
if not (W6 / "w6/w6_report.json").exists():
    runpy.run_path(str(HERE / "test_w6_glue.py"), run_name="__main__")
ROOT = HERE.parent / "nbtest_root_w6c"
shutil.rmtree(ROOT, ignore_errors=True)
shutil.copytree(W6 / "afdb", ROOT / "afdb")
shutil.copytree(W6 / "w6/runs", ROOT / "w6/runs")
shutil.copy(W6 / "w6/w6_report.json", ROOT / "w6/w6_report.json")
for d in ("code_w6c/streamlut", "w6c/runs", "w6c/models"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
for m in [k for k in sys.modules if k == "streamlut" or k.startswith("streamlut.")]:
    del sys.modules[m]

fake_torch.install()
import build_w6c_notebook as bn  # noqa: E402

TINY = {"C": {"S": dict(widths=(8, 8, 8, 8, 8), head=10)}, "E": {"S": dict(channels=4)}}


def show(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj)


ns = {"__name__": "__main__", "display": show}
exec("import os, sys, json, time, platform\nfrom pathlib import Path\nimport torch", ns)
ns.update(ROOT=ROOT, CODE=str(ROOT / "code_w6c/streamlut"), DEVICE="cuda",
          REPORT={"started": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": "fake", "machine": "laptop"})

for kind, src, tag in bn.cells():
    if kind != "code":
        continue
    if tag.startswith("write:"):
        first, body = src.split("\n", 1)
        assert first == "%%writefile {CODE}/" + tag.split(":", 1)[1], first
        (ROOT / "code_w6c/streamlut" / tag.split(":", 1)[1]).write_text(body)
        continue
    if tag == "local":
        continue
    t0 = time.time()
    exec(compile(src, "<cell>", "exec"), ns)
    head = src.splitlines()[0]
    print(f"--- cell '{head[:70]}' ok ({time.time() - t0:.1f} s)")
    if head.startswith("# 4."):
        ns["pilot_np"].SIZES_PU.update(TINY)
    if head.startswith("# 6."):
        ns["CFG"].update(steps=4, per_class=2, out_len=8, chunk=4096)

# the difference really is the input: thresholds of d, not of x; d = 0 at a record's first sample
afdb, REC = ns["afdb"], ns["REC"]
r0 = REC[afdb.RECORDS[0]]
assert r0["d"][0] == 0 and np.array_equal(r0["d"][1:], np.diff(r0["x"]).astype(np.int16))
w6rep = json.loads((ROOT / "w6/w6_report.json").read_text())
# the main loop again: everything is loaded, nothing retrained
ns["run_one"] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a saved run was redone"))
exec(compile(next(src for _, src, _ in bn.cells() if src.startswith("# 8.")), "<rerun>", "exec"), ns)
assert len(ns["RUNS"]) == 2 * 5

rep = json.loads((ROOT / "w6c/w6c_report.json").read_text())
assert rep["folds"] == w6rep["folds"] and len(rep["runs"]) == 10 and {r["label"] for r in rep["runs"]} == {"Cd", "Ed"}
for r in rep["runs"]:
    assert r["inp"] == "d" and r["steps"] == 4 and sorted(r["per_record"]) == sorted(rep["folds"][r["fold"]])
    assert r["R"] == 683
    if r["kind"] == "C":
        ex = ns["pilot_np"].load_export(ROOT / f"w6c/models/fold{r['fold']}_Cd_int.npz")
        assert ex["n_classes"] == 2 and not ex["fe"]["env"] and ex["layers"][0]["n_src"] == 32
        assert np.allclose(ex["thr"], rep["thresholds"][str(r["fold"])])
    else:
        assert (ROOT / f"w6c/models/fold{r['fold']}_Ed.pt").exists()
P, FD, pn = ns["P"], ns["FD"], ns["pilot_np"]
for f in range(5):                                  # the thresholds are those of the training records' d
    ok = lambda r: REC[r]["valid"] & (afdb.af_label(REC[r]["rhythm"]) >= 0)
    sub_d = np.concatenate([REC[r]["d"][ok(r)][::P["thr_stride"]] for r in FD[f]["train"]])
    sub_x = np.concatenate([REC[r]["x"][ok(r)][::P["thr_stride"]] for r in FD[f]["train"]])
    assert np.allclose(rep["thresholds"][str(f)], pn.thermometer_thresholds([sub_d], 32))
    assert not np.allclose(rep["thresholds"][str(f)], pn.thermometer_thresholds([sub_x], 32))
for key in ("summary_all", "summary_without_suspect"):
    assert set(rep[key]) == {"C-S", "Cenv", "Cd", "E-S", "Eenv", "Ed"}
    for v in rep[key].values():
        assert set(v["ci"]) == set(afdb.CI_KEYS) and 0 <= v["metrics"]["macro_f1"] <= 1
q = rep["questions"]
assert set(q) == {"D1", "D2", "D3 vs E-S", "D3 vs Cenv", "D4", "loss"}
assert q["D1"]["reading"] in ("LUT better", "CNN better", "no difference shown") and isinstance(q["D2"]["fixed"], bool)
assert len(q["loss"]["Cd"]) == 5 and all(np.isfinite(q["loss"]["Cd"]))
# the Week 6 models enter unchanged: their pooled F1 equals Week 6's own summary
for lab in ("C-S", "E-S", "Cenv", "Eenv"):
    assert abs(rep["summary_all"][lab]["metrics"]["macro_f1"] - w6rep["summary_all"][lab]["metrics"]["macro_f1"]) < 1e-12
assert len(rep["af_share"]) == 23 and (ROOT / "w6c/afdb_w6c.png").exists()
print("W6C NOTEBOOK GLUE TEST: PASS")
