"""Runs every cell of the Week 9b notebook on the Week 6b and Week 9 glue-test roots (synthetic Week 3
data, the tiny CNNs of seeds 0-2, Week 9's code and report), with the NumPy stand-in for torch and the
episodes both glue tests scored (3 validation, 4 test per fold). Checks:
- seed 0 reproduces Week 9 (activation levels and test F1 at Week 9's width);
- every run is scored once, and a second Run All loads them all without re-scoring;
- the float-CNN comparisons reproduce Week 6b's S2 exactly;
- H3's counts equal a direct count on the Week 6b runs (float CNN, LUT networks) and on the new runs;
- the report holds every run with its per-bearing rows.
Needs nbtest_root_w6b (tests/test_w6b_glue.py) and nbtest_root_w9 (tests/test_w9_glue.py)."""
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
W9 = HERE.parent / "nbtest_root_w9"
if not (W6B / "w6b/w6b_report.json").exists():
    runpy.run_path(str(HERE / "test_w6b_glue.py"), run_name="__main__")
if not (W9 / "w9/w9_report.json").exists():
    runpy.run_path(str(HERE / "test_w9_glue.py"), run_name="__main__")
ROOT = HERE.parent / "nbtest_root_w9b"
shutil.rmtree(ROOT, ignore_errors=True)
for src, d in ((W6B, "w3"), (W6B, "w4/models"), (W6B, "w5d/models"), (W6B, "w6b"), (W9, "code_w9")):
    shutil.copytree(src / d, ROOT / d)
(ROOT / "w9").mkdir(parents=True)
shutil.copy(W9 / "w9/w9_report.json", ROOT / "w9/w9_report.json")
for m in [k for k in sys.modules if k == "streamlut" or k.startswith("streamlut.")]:
    del sys.modules[m]
fake_torch.install()
import build_w9b_notebook as bn  # noqa: E402

TINY = {"E": {"S": dict(channels=4), "M": dict(channels=6)}}
EPISODES = (("val", 3), ("val_bin", 3), ("val_speed", 3), ("test", 4), ("test_bin", 4), ("test_speed", 4))


def show(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj)


def fresh_ns():
    ns = {"__name__": "__main__", "display": show}
    exec("import os, sys, json, time, platform\nfrom pathlib import Path\nimport torch", ns)
    ns.update(ROOT=ROOT, CODE=str(ROOT / "code_w9/streamlut"), W9B=ROOT / "w9b", DEVICE="cuda",
              REPORT={"started": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": "laptop"})
    (ROOT / "w9b/runs").mkdir(parents=True, exist_ok=True)
    return ns


def run_all(ns):
    for kind, src, tag in bn.cells():
        if kind != "code" or tag == "local":
            continue
        t0 = time.time()
        exec(compile(src, "<cell>", "exec"), ns)
        head = src.splitlines()[0]
        print(f"--- cell '{head[:70]}' ok ({time.time() - t0:.1f} s)")
        if head.startswith("# 3."):
            ns["pilot_np"].SIZES_PU.update(TINY)
        if head.startswith("# 4."):
            for f, d in ns["DATA"].items():
                for k, n in EPISODES:
                    d[k] = d[k][:n]
        if head.startswith("# 5."):                 # Week 6b's glue test used 60 resamples
            ns["P"] = dict(ns["P"], n_boot=60)


ns = fresh_ns()
run_all(ns)
rep = json.loads((ROOT / "w9b/w9b_report.json").read_text())
w6 = json.loads((ROOT / "w6b/w6b_report.json").read_text())
w9 = json.loads((ROOT / "w9/w9_report.json").read_text())
seeds = sorted({r["seed"] for r in w6["runs"]})
assert seeds == [0, 1, 2] and rep["seeds"] == seeds and rep["width"] == w9["width"]
assert rep["code_version"] == w9["code_version"]
assert len(rep["runs"]) == len(seeds) * 3 * 2 and max(rep["float_check"].values()) < 1e-4
assert rep["levels_vs_w9"] < 1e-9 and max(abs(v) for v in rep["seed0_vs_w9"].values()) < 1e-9
for r in rep["runs"]:
    assert r["bits"] == w9["width"] and set(r["quant"]) == {"f", "in_shift", "out_exp", "levels"}
    for t in ("binary_int", "three_int"):
        assert r[t]["stage"]["arithmetic"] == "int" and r[t]["test_diag"]["groups"]
        bearings = {g for e in w6["runs"] if e["fold"] == r["fold"] for g in e["three"]["test_diag"]["groups"]}
        assert set(r[t]["test_diag"]["groups"]) == bearings
# different seeds are different models
g = {(r["label"], r["seed"], r["fold"]): r for r in rep["runs"]}
assert any(g[("E-S", 1, f)]["quant"]["levels"] != g[("E-S", 0, f)]["quant"]["levels"] for f in range(3))
q = rep["questions"]
assert q["float_reproduces_w6b"] is True
assert set(q["H2"]) == {"C-S - E-S", "Cenv - Eenv", "C-S - Eenv", "Cenv - E-S", "Eenv - E-S"}
for k, v in q["H2"].items():
    for task in ("binary", "three"):
        c = v[task]
        assert c["verdict"] in ("better", "worse", "not significant")
        assert c["float"]["point"] == w6["questions"]["S2"][k][task]["point"]
        assert c["int8"]["n_seeds"] == [3, 3] and c["int8"]["ci"][0] <= c["int8"]["point"] <= c["int8"]["ci"][1]
        both = c["float"]["excludes_0"] and c["int8"]["excludes_0"] and (c["float"]["point"] > 0) == (c["int8"]["point"] > 0)
        assert (c["verdict"] != "not significant") == both
assert q["lut_vs_cnn"]["n"] == 8
# H1: the point estimate of the 8-bit CNN is the mean over seeds of its fold-mean test F1
for lab in ("E-S", "Eenv"):
    for task in ("binary", "three"):
        want = sum(sum(g[(lab, s, f)][f"{task}_int"]["test"]["macro_f1"] for f in range(3)) / 3 for s in seeds) / len(seeds)
        assert abs(q["H1"][lab][task]["int8"]["point"] - want) < 1e-9
# H3 against a direct count
ok = w6["cfg"]["healthy_recall_ok"]
by6 = {(r["label"], r["seed"], r["fold"]): r for r in w6["runs"]}
for name, src, key in (("C-S", by6, "binary_int"), ("Cenv", by6, "binary_int"), ("E-S float", by6, "binary"),
                       ("Eenv float", by6, "binary"), ("E-S 8-bit", g, "binary_int"), ("Eenv 8-bit", g, "binary_int")):
    lab = name.split()[0]
    n, tot = 0, 0
    for f in range(3):
        g3 = by6[(lab, 0, f)]["three"]["test_diag"]["groups"] if lab in ("E-S", "Eenv") else by6[(lab, 0, f)]["three_int"]["test_diag"]["groups"]
        for b in (b for b, v in g3.items() if v["true"] == 0):
            for s in seeds:
                n += src[(lab, s, f)][key]["test_diag"]["groups"][b]["recall"] >= ok
                tot += 1
    assert q["H3"][name]["cases"] == n and q["H3"][name]["of"] == tot, (name, q["H3"][name]["cases"], n)

# second Run All: every run is loaded from its file, nothing is re-scored
mtimes = {p.name: p.stat().st_mtime_ns for p in (ROOT / "w9b/runs").glob("*.json")}
assert len(mtimes) == len(rep["runs"])
ns2 = fresh_ns()
run_all(ns2)
assert {p.name: p.stat().st_mtime_ns for p in (ROOT / "w9b/runs").glob("*.json")} == mtimes
rep2 = json.loads((ROOT / "w9b/w9b_report.json").read_text())
assert rep2["questions"]["H2"] == q["H2"] and rep2["questions"]["H3"] == q["H3"]
print("W9b NOTEBOOK GLUE TEST: PASS")
