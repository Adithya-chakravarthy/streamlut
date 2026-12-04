"""Runs every non-Colab cell of the generated notebook, in order, on the synthetic files.

Colab-only cells (pip, Drive/GPU, MNIST, download) are replaced by local stand-ins;
%%writefile cells are written exactly as the notebook would write them."""
import json
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build_notebook as bn  # noqa: E402

ROOT = HERE.parent / "nbtest_root"
if ROOT.exists():
    shutil.rmtree(ROOT)
for d in ("code/streamlut", "data/cwru/raw", "w1"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)


def show(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj)


ns = {"__name__": "__main__", "display": show}
exec("import os, sys, json, time, platform\nfrom pathlib import Path", ns)
ns["ROOT"] = ROOT
ns["REPORT"] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": "local-test",
                "mnist_1epoch_acc": None}

for kind, src, tag in bn.cells():
    if kind != "code":
        continue
    if tag.startswith("write:"):
        first, body = src.split("\n", 1)
        assert first.startswith("%%writefile " + bn.DRIVE + "/code/streamlut/")
        (ROOT / "code/streamlut" / tag.split(":", 1)[1]).write_text(body)
        continue
    if tag == "colab":
        if "cwru.download(RAW)" in src:          # stand-in for the download cell
            ns["RAW"] = ROOT / "data/cwru/raw"
            for f in (HERE.parent / "synth_raw").glob("*.mat"):
                shutil.copy(f, ns["RAW"] / f.name)
        continue
    t0 = time.time()
    exec(compile(src, "<cell>", "exec"), ns)
    print(f"--- cell '{src.splitlines()[0][:60]}' ok ({time.time() - t0:.1f} s)")

rep = json.loads((ROOT / "w1/w1_report.json").read_text())
for key in ("protocol_hash", "cwru_files_ok", "folds", "streams", "sanity_rf"):
    assert key in rep, key
assert rep["cwru_files_ok"] == 39 and rep["data_version"].startswith("cwru-v1.1") and "174" in rep["cwru_excluded"]
for name in ("fold0_codes.npz", "fold2_codes.npz", "streams_fold1_test.npz",
             "streams_fold2_val.npz", "episode_example.png", "protocol_v1.json",
             "folds.json", "cwru_meta.json", "cwru_12k_float32.npz"):
    assert (ROOT / "w1" / name).exists(), name
print("NOTEBOOK GLUE TEST: PASS")
