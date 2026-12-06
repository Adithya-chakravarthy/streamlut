"""The laptop version of the Week 6 notebook and the Paderborn map notebook.

- The laptop version differs from the Colab version (fully tested by test_w6_glue.py) only in
  its setup cells and last cell; those run here with stand-ins (no Drive, no Colab).
- The map notebook's code runs on the Week 6 glue-test root (synthetic Week 3 data and the
  code written there), with the Drive mount and the browser download replaced."""
import importlib.metadata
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

import build_pu_map_notebook as bm  # noqa: E402
import build_w6_notebook as bn  # noqa: E402

loc, col = bn.cells(local=True), bn.cells(local=False)
assert len(loc) == len(col)
assert not any("google.colab" in src or "drive.mount" in src for _, src, _ in loc)
same = [i for i, (a, b) in enumerate(zip(loc, col)) if a == b]
assert set(range(len(loc))) - set(same) == {0, 1, 2, len(loc) - 2}, set(range(len(loc))) - set(same)

# run the laptop setup cells and the last cell with stand-ins
OUT = HERE.parent / "nbtest_root_w6_local"
shutil.rmtree(OUT, ignore_errors=True)
os.environ["STREAMLUT_DATA"] = str(OUT)
fake_torch.install()
import torch  # noqa: E402  (the stand-in)

torch.cuda.is_available = lambda: True
torch.cuda.get_device_name = lambda i=0: "fake RTX"
real_version = importlib.metadata.version
importlib.metadata.version = lambda name: {"torch-dwn": "1.1.1", "wfdb": "4.3.0"}.get(name) or real_version(name)
ns = {"__name__": "__main__"}
for kind, src, tag in loc:
    if tag == "local":
        exec(compile(src, "<cell>", "exec"), ns)
        print(f"--- local cell '{src.splitlines()[0][:60]}' ok")
importlib.metadata.version = real_version
assert ns["ROOT"] == OUT and ns["DEVICE"] == "cuda" and ns["REPORT"]["machine"] == "laptop"
assert all((OUT / d).is_dir() for d in ("code/streamlut", "afdb/raw", "w6/runs", "w6/models"))

# the Paderborn map notebook on the W6 glue-test root
ROOT = HERE.parent / "nbtest_root_w6"
assert (ROOT / "w3/pu_folds.json").exists() and (ROOT / "code/streamlut/pu.py").exists(), "run tests/test_w6_glue.py first"
for m in [k for k in sys.modules if k == "streamlut" or k.startswith("streamlut.")]:
    del sys.modules[m]
(ROOT / "w3/pu_episode_bearings.json").unlink(missing_ok=True)
fake_colab = types.ModuleType("google.colab")
fake_colab.drive = types.SimpleNamespace(mount=lambda path: None)
downloaded = []
fake_colab.files = types.SimpleNamespace(download=lambda p: downloaded.append(p))
sys.modules["google"] = types.ModuleType("google")
sys.modules["google.colab"] = fake_colab
ns = {"__name__": "__main__"}
for kind, src, tag in bm.cells():
    if kind == "code":
        exec(compile(src.replace("Path('/content/drive/MyDrive/streamlut')", f"Path({str(ROOT)!r})"), "<cell>", "exec"), ns)
pm = json.loads((ROOT / "w3/pu_episode_bearings.json").read_text())
assert set(pm) == {f"{f}:{s}" for f in range(3) for s in ("val", "test")}
assert downloaded == [str(ROOT / "w3/pu_episode_bearings.json")]
print("W6 LOCAL VARIANT AND PU MAP NOTEBOOK TEST: PASS")
