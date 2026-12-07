"""Runs every cell of the Week 6b notebook, in order, on the Week 5d glue-test output (synthetic
Week 3 data, tiny Week 4 / 5d models and their scorings), with the NumPy stand-in for torch and
tiny models.

- The seed-0 check must pass exactly: the expected values are the Week 5c / 5d glue-test
  scorings of the same tiny models on the same (truncated) episodes.
- Two seeds instead of four, 4 training steps; the laptop setup cells are replaced by stand-ins.
- Then the main loop and the baseline again: everything must load, nothing is redone.
Needs nbtest_root_w5c and nbtest_root_w5d (tests/test_w5d_glue.py runs both if missing)."""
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

W5C = HERE.parent / "nbtest_root_w5c"
W5D = HERE.parent / "nbtest_root_w5d"
if not (W5D / "w5d/w5d_report.json").exists():
    runpy.run_path(str(HERE / "test_w5d_glue.py"), run_name="__main__")
ROOT = HERE.parent / "nbtest_root_w6b"
shutil.rmtree(ROOT, ignore_errors=True)
shutil.copytree(W5D / "w3", ROOT / "w3")
shutil.copytree(W5D / "w4/models", ROOT / "w4/models")
shutil.copytree(W5D / "w5d/models", ROOT / "w5d/models")
for d in ("code/streamlut", "w6b/runs", "w6b/models"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
for m in [k for k in sys.modules if k == "streamlut" or k.startswith("streamlut.")]:
    del sys.modules[m]

# the glue tests' own seed-0 values: Week 5c (C-S, E-S) and Week 5d (Cenv, Eenv) on the same tiny models
EXPECTED = {}
for lab, src in (("C-S", W5C / "w5c/runs"), ("E-S", W5C / "w5c/runs"), ("Cenv", W5D / "w5d/runs"), ("Eenv", W5D / "w5d/runs")):
    EXPECTED[lab] = {}
    for f in range(3):
        r = json.loads((src / f"fold{f}_{lab}.json").read_text())
        EXPECTED[lab][str(f)] = {t: r[t]["test"]["macro_f1"] for t in ("binary", "three")}

fake_torch.install()
import build_w6b_notebook as bn  # noqa: E402

TINY = {"C": {"S": dict(widths=(8, 8, 8, 8, 8), head=9)}, "E": {"S": dict(channels=4), "M": dict(channels=6)}}


def show(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj)


ns = {"__name__": "__main__", "display": show}
exec("import os, sys, json, time, platform\nfrom pathlib import Path\nimport torch", ns)
ns.update(ROOT=ROOT, CODE=str(ROOT / "code/streamlut"), DEVICE="cuda",
          REPORT={"started": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": "fake", "machine": "laptop"})

for kind, src, tag in bn.cells():
    if kind != "code":
        continue
    if tag.startswith("write:"):
        first, body = src.split("\n", 1)
        assert first == "%%writefile {CODE}/" + tag.split(":", 1)[1], first
        (ROOT / "code/streamlut" / tag.split(":", 1)[1]).write_text(body)
        continue
    if tag == "local":
        continue
    t0 = time.time()
    exec(compile(src, "<cell>", "exec"), ns)
    head = src.splitlines()[0]
    print(f"--- cell '{head[:70]}' ok ({time.time() - t0:.1f} s)")
    if head.startswith("# 4."):
        ns["pilot_np"].SIZES_PU.update(TINY)
    if head.startswith("# 5."):
        for f, d in ns["DATA"].items():
            for key, n in (("val", 3), ("val_bin", 3), ("val_speed", 3), ("test", 4), ("test_bin", 4), ("test_speed", 4)):
                d[key] = d[key][:n]
    if head.startswith("# 6."):
        ns["CFG"].update(steps=4, per_class=2, out_len=8, seeds=[1, 2])
        ns["EXPECTED_S0"].clear()
        ns["EXPECTED_S0"].update(EXPECTED)
        ns["P"] = dict(ns["P"], n_boot=60)

pn = ns["pilot_np"]
VERSION = ns["streamlut"].__version__
assert VERSION.startswith("w")
# the main loop and the baseline again: everything is loaded, nothing retrained or re-scored
for name in ("run_one", "rescore0"):
    ns[name] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a saved run was redone"))
real_thr = pn.baseline_thresholds
pn.baseline_thresholds = lambda *a, **k: (_ for _ in ()).throw(AssertionError("the baseline was redone"))
for start in ("# 8.", "# 10."):
    exec(compile(next(src for _, src, _ in bn.cells() if src.startswith(start)), "<rerun>", "exec"), ns)
pn.baseline_thresholds = real_thr
assert len(ns["RUNS"]) == 4 * 3 * 3 and len(ns["BASE"]) == 6 * 3

rep = json.loads((ROOT / "w6b/w6b_report.json").read_text())
assert rep["machine"] == "laptop" and rep["code_version"] == VERSION
runs = rep["runs"]
assert len(runs) == 36 and {(r["label"], r["seed"]) for r in runs} == {(l, s) for l in ("C-S", "Cenv", "E-S", "Eenv") for s in (0, 1, 2)}
for r in runs:
    for task, C in (("binary", 2), ("three", 3)):
        t = r[task]
        assert t["stage"] == {"ema_bits": 12, "theta": 0.0, "k": 1} and len(t["episode_stats"]) == 4
        assert "test_ci" not in t and "curve_theta" not in t                      # light evaluation
        assert len(t["test_confusion"]) == C
    lut = r["label"] in ("C-S", "Cenv")
    assert ("binary_int" in r) == lut and ("three_int" in r) == lut
    if lut:
        assert r["binary_int"]["stage"]["arithmetic"] == "int"
        assert set(r["int_vs_float"]) == {"binary", "three"}
        for v in r["int_vs_float"].values():
            assert 0 < v["samples"] < r["n_scored"] and 0 <= v["differ"] <= v["samples"]
    if r["seed"] == 0:
        assert r["s0_check"]["ok"], (r["label"], r["fold"], r["s0_check"])
        assert r["source"].startswith("w4/models" if r["label"] in ("C-S", "E-S") else "w5d/models")
    else:
        assert r["steps"] == 4 and r["source"] == "trained here" and len(r["train_curve"]) > 0
        name = f"fold{r['fold']}_{r['label']}_s{r['seed']}"
        assert (ROOT / "w6b/models" / (name + ("_int.npz" if lut else ".pt"))).exists(), name
        if lut:
            ex = pn.load_export(ROOT / f"w6b/models/{name}_int.npz")
            assert ex["fe"] == pn.fe_norm(pn.FE_PHYS if r["fe"] == "phys" else pn.FE_RAW)
            assert ex["R"] == r["R"] == 683 + (16 if r["fe"] == "phys" else 0)
# different seeds really are different models
m1 = pn.load_export(ROOT / "w6b/models/fold0_C-S_s1_int.npz")
m2 = pn.load_export(ROOT / "w6b/models/fold0_C-S_s2_int.npz")
assert any(not np.array_equal(a["table"], b["table"]) or not np.array_equal(a["mapping"], b["mapping"])
           for a, b in zip(m1["layers"], m2["layers"]))
q = rep["questions"]
assert set(q) == {"S1", "S2", "S3", "S4"}
assert set(q["S1"]) == {"C-S", "Cenv", "E-S", "Eenv"} and all(set(v) == {"0", "1", "2"} for v in q["S1"].values())
for lab, per in q["S1"].items():
    for f, v in per.items():
        assert len(v["bearings"]) >= 1 and all(len(x) == 3 for x in v["recall"].values()) and 0 <= v["seeds_all_ok"] <= 3
assert len(q["S2"]) == 6 and all(set(v) == {"binary", "three"} for v in q["S2"].values())
for v in q["S2"].values():
    for c in v.values():
        assert c["n_seeds"] == [3, 3] and len(c["per_fold"]) == 3 and c["ci"][0] <= c["point"] <= c["ci"][1]
assert isinstance(q["S3"]["moved"], bool) and q["S3"]["samples"] > 0
assert q["S4"]["best"] in {f"{a}/{b}" for a in pn.BASE_FEATURES for b in pn.BASE_VARIANTS}
assert set(q["S4"]) >= {"C-S", "Cenv", "best", "table"} and q["S4"]["C-S"]["n_seeds"] == [3, 1]
assert len(rep["baseline"]) == 18 and all("thresholds" in x and x["binary"]["test"]["macro_f1"] == x["binary"]["test"]["macro_f1"]
                                         for x in rep["baseline"])
# the point estimate of one model is the mean over seeds of its fold-mean test F1 (hardware view)
tab = {(row["model"], row["task"]): row for row in rep["table"]}
for lab in ("C-S", "E-S"):
    key = "binary_int" if lab == "C-S" else "binary"
    want = np.mean([r[key]["test"]["macro_f1"] for r in runs if r["label"] == lab])
    assert abs(tab[(lab, "healthy vs damaged")]["F1 (5 seeds)"] - want) < 1e-6
assert (ROOT / "w6b/pu_w6b_seeds.png").exists()
print("W6B NOTEBOOK GLUE TEST: PASS")
