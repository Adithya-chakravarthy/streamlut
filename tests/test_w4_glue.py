"""Runs every cell of the Week 4 notebook, in order, on the synthetic Week 3 outputs, with the
NumPy stand-in for torch (tests/fake_torch.py) and tiny model sizes.

Colab-only cells (pip, Drive/GPU, disconnect) are skipped; %%writefile cells are written
exactly as the notebook would write them. Needs w3test/root/w3 from tests/test_w3_glue.py
(it is run first if missing)."""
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

W3 = HERE.parent / "w3test/root/w3"
if not (W3 / "w3_report.json").exists():
    runpy.run_path(str(HERE / "test_w3_glue.py"), run_name="__main__")
ROOT = HERE.parent / "nbtest_root_w4"
shutil.rmtree(ROOT, ignore_errors=True)
shutil.copytree(W3, ROOT / "w3")
for d in ("code/streamlut", "w4/runs", "w4/models"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)

fake_torch.install()
import build_w4_notebook as bn  # noqa: E402

# tiny networks; GroupSum widths stay multiples of 3
TINY = {"A'": {"S": dict(w1=18, w2=9), "M": dict(w1=24, w2=12)},
        "A": {"S": dict(w1=18, w2=9), "M": dict(w1=24, w2=12)},
        "C": {"S": dict(widths=(8, 8, 8, 8, 8), head=9), "M": dict(widths=(12, 12, 8, 8, 8), head=12)},
        "E": {"S": dict(channels=4), "M": dict(channels=6)}}
N_RUNS = 8 * 3


def show(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj)


ns = {"__name__": "__main__", "display": show}
exec("import os, sys, json, time, platform\nfrom pathlib import Path\nimport torch", ns)
ns.update(ROOT=ROOT, CODE=str(ROOT / "code/streamlut"), DEVICE="cuda",
          REPORT={"started": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": "fake"})
for m in [k for k in sys.modules if k == "streamlut" or k.startswith("streamlut.")]:
    del sys.modules[m]                     # import the files written by the notebook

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
    if head.startswith("# 5."):
        d0 = ns["DATA"][0]
        assert sorted(d0["train"]) == [0, 1, 2] and all(len(v) for v in d0["train"].values())
        folds = ns["folds"]
        for f, d in ns["DATA"].items():           # training material = training bearings only
            n = sum(len(v) for v in d["train"].values())
            z = np.load(ROOT / f"w3/pu_fold{f}_codes.npz")
            assert n == sum(ns["pu"].parse_stem(s)[1] in folds[f]["train"] for s in z.files)
    if head.startswith("# 6."):                   # shrink the runs for the stand-in
        ns["pilot_np"].SIZES_PU.clear()
        ns["pilot_np"].SIZES_PU.update(TINY)
        ns["CFG"].update(steps=2, per_class=2, out_len=8, win_per_crop=2)
        for f in ns["DATA"]:
            ns["DATA"][f]["val"] = ns["DATA"][f]["val"][:3]
            ns["DATA"][f]["test"] = ns["DATA"][f]["test"][:4]

# the main loop again: every run must be skipped, not retrained
main_src = next(src for _, src, _ in bn.cells() if src.startswith("# 8."))
real_run_one = ns["run_one"]
ns["run_one"] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a saved run was retrained"))
exec(compile(main_src, "<rerun>", "exec"), ns)
assert len(ns["RUNS"]) == N_RUNS
# a run saved without the diagnostics (an earlier notebook version) is run again, alone
old_run = ROOT / "w4/runs/fold2_C-M.json"
js = json.loads(old_run.read_text())
js.pop("test_diag")
old_run.write_text(json.dumps(js))
calls = []
ns["run_one"] = lambda *a, **k: calls.append(a) or real_run_one(*a, **k)
exec(compile(main_src, "<rerun2>", "exec"), ns)
assert calls == [(2, "C", "M")] and "test_diag" in json.loads(old_run.read_text())

pn, models, protocol, pu = ns["pilot_np"], ns["models"], ns["protocol"], ns["pu"]
rep = json.loads((ROOT / "w4/w4_report.json").read_text())
assert rep["protocol_pu_hash"] == protocol.protocol_hash(pu.PROTOCOL) and len(rep["runs"]) == N_RUNS
assert rep["data_version"] == pu.DATA_VERSION and rep["cfg"]["hop"] == 341
assert {r["label"] for r in rep["runs"]} == {f"{k}-{s}" for k in ("A'", "A", "C", "E") for s in "SM"}
assert set(rep["g0b"]) >= {"per_model", "best", "not_saturated", "no_splice_artefacts", "auto_pass"}
assert len(rep["g0b"]["per_model"]) == 8 and rep["g0b"]["best"]["n_splices"] == 2 * 4 * 3
assert len(rep["comparisons"]) == 6 and all(len(c["per_fold"]) == 3 for c in rep["comparisons"])
for c in rep["comparisons"]:
    lo, hi = c["pooled"]["ci"]["macro_f1"]
    assert c["pooled"]["n_clusters"] == [len(set(r["clusters"])) for r in rep["runs"] if r["label"] == c["a"]]
    assert lo <= c["pooled"]["point"]["macro_f1"] <= hi and abs(c["pooled"]["point"]["macro_f1"] - c["mean_diff"]["macro_f1"]) < 1e-9
assert set(rep["model_cis"]) == {f"{k}-{s}" for k in ("A'", "A", "C", "E") for s in "SM"}
for r in rep["runs"]:                          # the report alone allows any later re-analysis
    assert len(r["episode_stats"]) == len(r["clusters"]) == 4 and len(r["test_diag"]["ctrl"]) == 8
    assert set(r["test_diag"]["groups"]) <= set(ns["folds"][r["fold"]]["test"])
    assert set(r["val_diag"]["groups"]) <= set(ns["folds"][r["fold"]]["val"])
    assert all(not sp["across"] for sp in r["val_diag"]["ctrl"])     # validation: one bearing per class
bt = ns["BEARINGS"]
assert list(bt.index.names) == ["fold", "class", "bearing"] and bt.shape[1] == 8 and len(bt) >= 3
assert [(c["a"], c["b"]) for c in rep["comparisons"]][:4] == [("A'-S", "E-S"), ("A'-M", "E-M"),
                                                              ("A'-S", "A-S"), ("A'-M", "A-M")]
assert len(list((ROOT / "w4/runs").glob("*.json"))) == N_RUNS
assert len(list((ROOT / "w4/models").glob("*_int.npz"))) == 18
assert len(list((ROOT / "w4/models").glob("*.pt"))) == 6
for name in ("pu_f1_vs_cost.png", "pu_f1_vs_delay.png"):
    assert (ROOT / "w4" / name).exists(), name

# the windowed baseline: its export is a dense-tap streamed DWN whose cost equals the run's,
# and its decisions (every hop, held in between) are the integer model at those samples
ex = pn.load_export(ROOT / "w4/models/fold1_A-S_int.npz")
assert ex["R"] == 683 and tuple(ex["layers"][0]["delays"]) == tuple(range(682, -1, -1))
run = json.loads((ROOT / "w4/runs/fold1_A-S.json").read_text())
assert run["hop"] == 341 and run["cost"]["n_taps"] > 0
layers = [dict(mapping=L["mapping"], delays=tuple(L["delays"]), n_src=L["n_src"], width=L["width"])
          for L in ex["layers"]]
assert pn.dwn_cost(layers)["lut_eq"] == run["cost"]["lut_eq"]
x = ns["DATA"][1]["test"][0]["x"][:3000]
assert pn.dwn_forward_np(ex, x).shape == (3000 - 683 + 1, 3)
# A' and A at the same size have the same LUTs; A pays for its dense window in taps
ap = json.loads((ROOT / "w4/runs/fold1_Ap-S.json").read_text())
assert ap["cost"]["lut_nodes"] == run["cost"]["lut_nodes"] and run["cost"]["n_taps"] > ap["cost"]["n_taps"]
print("W4 NOTEBOOK GLUE TEST: PASS")
