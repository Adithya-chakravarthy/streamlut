"""Runs every cell of the Week 5d notebook, in order, on the Week 5c glue-test output (synthetic
Week 3 data, tiny Week 4 / 5b models and their Week 5c scorings) plus synthetic artificial-
damage bearings, with the NumPy stand-in for torch and tiny W5d models.

Two Week 5c reference scorings are removed first, so the notebook must score those itself.
Colab-only cells are skipped; %%writefile cells are written as the notebook would write them.
Needs nbtest_root_w5c from tests/test_w5c_glue.py (it is run first if missing)."""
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
if not (W5C / "w5c/w5c_report.json").exists():
    runpy.run_path(str(HERE / "test_w5c_glue.py"), run_name="__main__")
ROOT = HERE.parent / "nbtest_root_w5d"
shutil.rmtree(ROOT, ignore_errors=True)
for d in ("w3", "w4", "w5b", "w5c"):
    shutil.copytree(W5C / d, ROOT / d)
for d in ("code/streamlut", "w5d/runs", "w5d/models", "pu/b16k"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
REMOVED = ("fold1_E-S", "fold2_Fd0.16")
for name in REMOVED:
    (ROOT / f"w5c/runs/{name}.json").unlink()

# synthetic artificial-damage bearings at 16 kHz (as Week 3 saves them): 2 measurements per condition
from streamlut import pu as pu0  # noqa: E402

rng = np.random.default_rng(7)
for cls in pu0.FAULTS:
    for b in pu0.ARTIFICIAL[cls]:
        sig = {}
        for ci, cond in enumerate(pu0.CONDITIONS):
            for m in (1, 2):
                x = rng.normal(0, 0.55 * (1 + 0.2 * ci), 64_000)
                x[::{"IR": 97, "OR": 144}[cls]] += 2.5 + 0.3 * (pu0.BEARING_INDEX[b] % 3)
                sig[f"{cond}_{b}_{m}"] = x.astype(np.float32)
        np.savez(ROOT / f"pu/b16k/{b}.npz", **sig)
for m in [k for k in sys.modules if k == "streamlut" or k.startswith("streamlut.")]:
    del sys.modules[m]

fake_torch.install()
import build_w5d_notebook as bn  # noqa: E402

TINY = {"C": {"S": dict(widths=(8, 8, 8, 8, 8), head=9)}, "D": {"S": dict(widths=(8, 8, 8, 8, 8), head=9)},
        "F": {"S": dict(w1=18, w2=9)}, "E": {"S": dict(channels=4), "M": dict(channels=6)}}


def show(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj)


ns = {"__name__": "__main__", "display": show}
exec("import os, sys, json, time, platform\nfrom pathlib import Path\nimport torch", ns)
ns.update(ROOT=ROOT, CODE=str(ROOT / "code/streamlut"), DEVICE="cuda",
          REPORT={"started": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": "fake"})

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
            for key, n in (("val", 3), ("val_bin", 3), ("val_speed", 3), ("test", 4), ("test_bin", 4), ("test_speed", 4)):
                d[key] = d[key][:n]
    if head.startswith("# 6."):
        ns["CFG"].update(steps=4, per_class=2, out_len=8, win_per_crop=2, decay_every=1)

pn = ns["pilot_np"]
# the main loop and the references again: everything is loaded, nothing retrained or re-scored
ns["run_one"] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a saved run was redone"))
ns["score_ref"] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a saved reference was re-scored"))
for start in ("# 8.", "# 9."):
    exec(compile(next(src for _, src, _ in bn.cells() if src.startswith(start)), "<rerun>", "exec"), ns)
assert len(ns["RUNS"]) == 9 * 3 and len(ns["REF_RUNS"]) == 3 * 3

rep = json.loads((ROOT / "w5d/w5d_report.json").read_text())
assert len(rep["runs"]) == 27 and len(rep["refs"]) == 9
labels = {r["label"] for r in rep["runs"]}
assert labels == {"Cenv-art", "Cenv", "C-art", "Eenv-art", "Fenv", "D0.16", "Eenv", "E-art", "Fenv-art"}
assert list(rep["data"]["0"]["train_art"]) == [0, 5 * 8, 7 * 8]          # 12 bearings x 8 measurements
assert len(rep["data"]["0"]["thr_env"]) == 32
for r in rep["runs"]:
    for task, C in (("binary", 2), ("three", 3)):
        t = r[task]
        assert t["stage"] == {"ema_bits": 12, "theta": 0.0, "k": 1} and len(t["episode_stats"]) == 4
        assert len(t["test_confusion"]) == C
    assert len(r["train_curve"]) > 0 and r["steps"] == 4
    n_real = rep["data"][str(r["fold"])]["train_real"]
    assert r["n_train"] == ([a + b for a, b in zip(n_real, rep["data"][str(r["fold"])]["train_art"])] if r["art"] else n_real)
    if r["kind"] == "E":
        assert (ROOT / f"w5d/models/fold{r['fold']}_{r['label']}.pt").exists() and r["cost"]["kind"] == "cnn"
        assert r["cnn"]["fe"]["env"] == (r["fe"] == "phys") and r["R"] == 683 + (16 if r["fe"] == "phys" else 0)
        continue
    ex = pn.load_export(ROOT / f"w5d/models/fold{r['fold']}_{r['label']}_int.npz")
    assert ex["fe"] == pn.fe_norm(pn.FE_PHYS if r["fe"] == "phys" else pn.FE_RAW)
    assert ex["R"] == r["R"] == 683 + (16 if r["fe"] == "phys" else 0)
    assert (ex["thr_env"] is not None) == (r["fe"] == "phys")
    if r["fe"] == "phys":
        assert ex["layers"][0]["n_src"] == 65 and r["cost"]["env_bits_used"] >= 0
    if r["lam"]:
        assert len(r["decay_log"]) == 4
    if r["kind"] == "F":
        assert len(ex["layers"][0]["delays"]) == 683
# references: two scored here (removed from Week 5c), the rest taken from Week 5c
src = rep["refs_from"]
assert src["E-S:1"] == "scored here" and src["Fd0.16:2"] == "scored here"
assert sum(v == "w5c" for v in src.values()) == 7
w5c = {(r["fold"], r["label"]): r for r in json.loads((W5C / "w5c/w5c_report.json").read_text())["runs"]}
for r in rep["refs"]:                                 # scored here = Week 5c's own numbers
    ref = w5c[(r["fold"], r["label"])]
    for task in ("binary", "three"):
        assert abs(r[task]["test"]["macro_f1"] - ref[task]["test"]["macro_f1"]) < 1e-9, (r["label"], r["fold"], task)
q = rep["questions"]
assert set(q) == {"Q1", "Q2", "Q3", "Q4", "Q5"}
assert all(isinstance(q[k]["passed"], bool) for k in ("Q1", "Q2", "Q3", "Q4"))
assert len(q["Q1"]["per_fold"]) == 3 and set(q["Q5"]) == {"selected", "binary", "three"}
assert q["Q1"]["selected"] in ("Cenv-art", "Fenv-art") and q["Q1"]["selected"] == q["Q2"]["selected"] == q["Q5"]["selected"]
v3 = q["Q1"]["val_3class"]
assert q["Q1"]["selected"] == ("Fenv-art" if v3["Fenv-art"] > v3["Cenv-art"] else "Cenv-art")
assert q["Q3"]["primary"]["n"] == rep["period"]["Fenv-art:env"]["n"]
assert set(rep["period"]) == {"Fenv:env", "Fenv:raw", "Fenv-art:env", "Fenv-art:raw", "Fd0.16:raw"}
for k, v in rep["period"].items():
    assert len(v["per_set"]) == 3 and 0 <= v["p_local"] <= 1 and v["n"] == sum(len(s) for s in rep["period_delays"][k])
assert len(rep["ablations"]) == 10 and all(set(a) == {"three", "binary"} for a in rep["ablations"].values())
for name in ("pu_period_profile.png", "pu_w5d_f1.png"):
    assert (ROOT / "w5d" / name).exists(), name
print("W5D NOTEBOOK GLUE TEST: PASS")
