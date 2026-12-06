"""Runs every cell of the laptop GPU check notebook on the NumPy stand-in for torch, with tiny
models and few steps (the real numbers come from the laptop)."""
import json
import os
import shutil
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import fake_torch  # noqa: E402

OUT = HERE.parent / "nbtest_root_local"
shutil.rmtree(OUT, ignore_errors=True)
os.environ["STREAMLUT_REPO"] = str(HERE.parent)
os.environ["STREAMLUT_OUT"] = str(OUT)

fake_torch.install()
import torch  # noqa: E402  (the stand-in)

torch.cuda.is_available = lambda: True
torch.version = types.SimpleNamespace(cuda='13.0')
torch.__version__ = getattr(torch, '__version__', 'fake')
torch.cuda.synchronize = lambda *a: None
torch.cuda.get_device_properties = lambda i=0: types.SimpleNamespace(
    name="fake RTX", major=12, minor=0, total_memory=8 * 2 ** 30)
import build_local_check_notebook as bn  # noqa: E402

TINY = {"C": {"S": dict(widths=(8, 8, 8, 8, 8), head=9)}, "D": {"S": dict(widths=(8, 8, 8, 8, 8), head=9)},
        "F": {"S": dict(w1=18, w2=9)}, "E": {"S": dict(channels=4)}}
ns = {"__name__": "__main__"}
for kind, src, tag in bn.cells():
    if kind != "code":
        continue
    head = src.splitlines()[0]
    if head.startswith("# 3."):
        ns["pilot_np"].SIZES_PU.update(TINY)
        src = src.replace("BENCH_STEPS, WARMUP = 200, 20", "BENCH_STEPS, WARMUP = 4, 2")
        src = src.replace("TR['per_class']", "2").replace("TR['out_len']", "8")
    exec(compile(src, "<cell>", "exec"), ns)
    print(f"--- cell '{head[:70]}' ok")

rep = json.loads((OUT / "local_check.json").read_text())
assert rep["gpu"] == "fake RTX" and rep["capability"] == "12.0" and rep["self_check"] == "PASS"
assert set(rep["speed"]) == {"C-S", "Cenv", "Fd0.16", "Fenv", "D0.16", "E-S"}
assert set(rep["exact"]) == {"C-S/speed0", "Cenv/speed0", "Cenv/speed1", "Fenv/speed0", "Fenv/speed1", "D0.16/speed0"}
assert all(rep["exact"].values()) and rep["usable"] is True
print("LOCAL CHECK NOTEBOOK GLUE TEST: PASS")
