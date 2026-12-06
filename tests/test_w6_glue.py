"""Runs every cell of the Week 6 notebook, in order, against a local web server that serves a
synthetic AFDB (23 records in the real WFDB formats: header, format-212 signals, MIT rhythm
annotations; 8 minutes each, regular vs irregular RR, some AFL and J, one flat block), with
the NumPy stand-in for torch and tiny models. The Paderborn map is exported from the Week 3
test data. Colab-only cells are skipped; %%writefile cells are written as the notebook would."""
import functools
import http.server
import json
import shutil
import sys
import threading
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import fake_torch  # noqa: E402
from streamlut import afdb as afdb0  # noqa: E402

W5C = HERE.parent / "nbtest_root_w5c"
assert (W5C / "w3/pu_folds.json").exists(), "run tests/test_w5c_glue.py first"
ROOT = HERE.parent / "nbtest_root_w6"
shutil.rmtree(ROOT, ignore_errors=True)
shutil.copytree(W5C / "w3", ROOT / "w3")
SERVE = HERE.parent / "nbtest_afdb_server"
shutil.rmtree(SERVE, ignore_errors=True)
SERVE.mkdir()

# synthetic AFDB: random N/AF segments (60-150 s), a few AFL and J segments, one flat block
rng = np.random.default_rng(11)
for k, rec in enumerate(afdb0.RECORDS):
    pattern, t, af = [], 0, bool(k % 2)
    while t < 8 * 60:
        sec = int(rng.integers(60, 150))
        rh = "(AFIB" if af else ("(AFL" if rng.random() < 0.15 else "(J" if rng.random() < 0.1 else "(N")
        pattern.append((sec, rh))
        t += sec
        af = not af
    sig, anns, segs = afdb0._synthetic(8, seed=100 + k, flat=(rec == "04043"), pattern=pattern)
    afdb0.write_record(SERVE, rec, sig, anns)
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SERVE))
handler.log_message = lambda *a, **k: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}/"
for m in [k for k in sys.modules if k == "streamlut" or k.startswith("streamlut.")]:
    del sys.modules[m]

fake_torch.install()
import build_w6_notebook as bn  # noqa: E402

TINY = {"C": {"S": dict(widths=(8, 8, 8, 8, 8), head=10)}, "E": {"S": dict(channels=4)}}


def show(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj)


ns = {"__name__": "__main__", "display": show}
exec("import os, sys, json, time, platform\nfrom pathlib import Path\nimport torch", ns)
for d in ("code/streamlut", "afdb/raw", "w6/runs", "w6/models"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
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
        ns["afdb"].BASE_URL = BASE
    if head.startswith("# 6."):
        ns["CFG"].update(steps=4, per_class=2, out_len=8, chunk=4096)

afdb = ns["afdb"]
assert afdb.download(ROOT / "afdb/raw", base=BASE, log=lambda m: None) == 0          # everything kept
# the main loop and the summary again: everything is loaded, nothing retrained
ns["run_one"] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a saved run was redone"))
for start in ("# 8.", "# 9."):
    exec(compile(next(src for _, src, _ in bn.cells() if src.startswith(start)), "<rerun>", "exec"), ns)
assert len(ns["RUNS"]) == 4 * 5

rep = json.loads((ROOT / "w6/w6_report.json").read_text())
assert rep["reader"] == "own" and len(rep["folds"]) == 5 and sorted(sum(rep["folds"], [])) == sorted(afdb.RECORDS)
assert [len(f) for f in rep["folds"]] == [5, 5, 5, 4, 4]
assert json.loads((ROOT / "afdb/folds.json").read_text()) == rep["folds"]
assert rep["records"]["04043"]["flat_frac"] > 0 and all(v["hours"] > 0.13 for v in rep["records"].values())
assert len(rep["runs"]) == 20 and {r["label"] for r in rep["runs"]} == {"C-S", "E-S", "Cenv", "Eenv"}
for r in rep["runs"]:
    assert sorted(r["per_record"]) == sorted(rep["folds"][r["fold"]]) and r["steps"] == 4
    assert r["R"] == 683 + (16 if r["fe"] == "env" else 0)
    if r["kind"] == "C":
        ex = ns["pilot_np"].load_export(ROOT / f"w6/models/fold{r['fold']}_{r['label']}_int.npz")
        assert ex["n_classes"] == 2 and ex["fe"]["env"] == (r["fe"] == "env") and not ex["fe"]["speed"]
        assert ex["layers"][0]["n_src"] == (64 if r["fe"] == "env" else 32)
    else:
        assert (ROOT / f"w6/models/fold{r['fold']}_{r['label']}.pt").exists() and r["cost"]["kind"] == "cnn"
for key in ("summary_all", "summary_without_suspect"):
    assert set(rep[key]) == {"C-S", "E-S", "Cenv", "Eenv"}
    for v in rep[key].values():
        assert set(v["ci"]) == set(afdb.CI_KEYS) and 0 <= v["metrics"]["macro_f1"] <= 1 and v["metrics"]["n_records"] in (23, 21)
q = rep["questions"]
assert set(q) == {"A1", "A2", "A3", "LUT vs CNN with envelope"} and isinstance(q["A2"]["helps"], bool)
assert set(rep["pu_episode_bearings"]) == {f"{f}:{s}" for f in range(3) for s in ("val", "test")}
assert all(len(b) == 4 for v in rep["pu_episode_bearings"].values() for b in v)
assert (ROOT / "w3/pu_episode_bearings.json").exists() and (ROOT / "w6/afdb_w6.png").exists()
assert len(rep["per_record_f1"]) == 23
srv.shutdown()
print("W6 NOTEBOOK GLUE TEST: PASS")
