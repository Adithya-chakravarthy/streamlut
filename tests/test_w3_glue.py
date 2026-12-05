"""Runs every cell of the Week 3 notebook, in order, against synthetic Paderborn-shaped data.

A fake download server (file:// URLs) serves one archive per bearing. Each archive is a RAR
signature followed by a zip, and a fake `unrar` on PATH unpacks it, so the notebook's
download, extraction and loading code runs unchanged. The .mat files follow the real
layout (a struct named after the file whose Y array holds 'vibration_1' at 64 kHz) and
include the quirks the checks must catch: another variable name, a known-excluded file, a
file missing from its archive, an unreadable file, a too-short recording, an unexpected
extra file, and a bearing that only the second (fallback) server has.

To keep it small: 2 measurements per operating condition (8 per bearing) and 2 artificial
bearings (KI01, KA08)."""
import io
import json
import os
import shutil
import stat
import sys
import time
import zipfile
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build_w3_notebook as bn  # noqa: E402
from streamlut import pu as pu0  # noqa: E402  (only for writing the synthetic files)

T = HERE.parent / "w3test"
shutil.rmtree(T, ignore_errors=True)
SERVER_A, SERVER_B, BIN = T / "server_a", T / "server_b", T / "bin"
ROOT, LOCAL = T / "root", T / "local"
for d in (SERVER_A, SERVER_B, BIN, ROOT / "code/streamlut", ROOT / "pu/b16k", ROOT / "w3",
          LOCAL / "rar"):
    d.mkdir(parents=True, exist_ok=True)

N_MEAS = 2
ARTIFICIAL = {"IR": ("KI01",), "OR": ("KA08",)}
CODES = list(pu0.HEALTHY) + list(pu0.REAL["IR"]) + list(pu0.REAL["OR"]) + ["KI01", "KA08"]
QUIRK_VAR = "N09_M07_F10_K003_2"            # stored under another variable name
MISSING = "N15_M07_F04_KI01_2"              # not in its archive
UNREADABLE = "N09_M07_F10_KA22_1"           # garbage bytes
SHORT = "N15_M01_F10_K005_1"                # 1 s instead of 4 s
ONLY_ON_B = "KI17"                          # the first server lacks this archive

# ---- fake unrar: skip the 7-byte RAR signature, unzip the rest into the output folder
(BIN / "unrar").write_text(
    "#!/usr/bin/env python3\n"
    "import io, sys, zipfile\n"
    "a = [x for x in sys.argv[1:] if not x.startswith('-') and x != 'x']\n"
    "data = open(a[0], 'rb').read()[7:]\n"
    "zipfile.ZipFile(io.BytesIO(data)).extractall(a[1])\n")
(BIN / "unrar").chmod((BIN / "unrar").stat().st_mode | stat.S_IEXEC)
os.environ["PATH"] = f"{BIN}{os.pathsep}{os.environ['PATH']}"

# ---- synthetic archives
rng = np.random.default_rng(0)
t0 = time.time()
for code in CODES:
    cls = pu0.class_of(code)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for ci, cond in enumerate(pu0.CONDITIONS):
            for m in range(1, N_MEAS + 1):
                stem = f"{cond}_{code}_{m}"
                if stem == MISSING:
                    continue
                path = T / f"{stem}.mat"
                if stem == UNREADABLE:
                    path.write_bytes(b"not a mat file" * 100)
                else:
                    n = 64_000 if stem == SHORT else 256_000
                    x = rng.normal(0, 1 + 0.2 * ci, n)
                    period = {"H": 0, "IR": 389, "OR": 577}[cls]
                    if period:
                        x[::period] += 8 + (pu0.BEARING_INDEX[code] % 3)
                    pu0.write_synthetic_mat(path, stem, x.astype(np.float32),
                                            var="X_other" if stem == QUIRK_VAR else None)
                z.write(path, f"{code}/{stem}.mat")
                path.unlink()
        if code == "KA30":
            z.writestr(f"{code}/notes_extra.mat", b"")
    blob = b"Rar!\x1a\x07\x00" + buf.getvalue()
    (SERVER_B / f"{code}.rar").write_bytes(blob)
    if code != ONLY_ON_B:
        (SERVER_A / f"{code}.rar").write_bytes(blob)
print(f"synthetic archives: {len(CODES)} bearings in {time.time() - t0:.0f} s")

# ---- run the notebook
for m in [k for k in sys.modules if k == "streamlut" or k.startswith("streamlut.")]:
    del sys.modules[m]
sys.path.remove(str(HERE.parent))                        # import the files the notebook writes


def show(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj)


ns = {"__name__": "__main__", "display": show}
exec("import os, sys, json, time, shutil, subprocess, platform\nfrom pathlib import Path", ns)
ns.update(ROOT=ROOT, CODE=str(ROOT / "code/streamlut"), LOCAL=LOCAL,
          TOOLS=("unrar", "7z", "unar", "bsdtar"),
          REPORT={"started": time.strftime("%Y-%m-%d %H:%M:%S"), "rar_tool": ["unrar"]})


def run(src):
    t = time.time()
    exec(compile(src, "<cell>", "exec"), ns)
    print(f"--- cell '{src.splitlines()[0][:60]}' ok ({time.time() - t:.1f} s)")


for kind, src, tag in bn.cells():
    if kind != "code" or tag == "colab":
        continue
    if tag.startswith("write:"):
        first, body = src.split("\n", 1)
        assert first == "%%writefile {CODE}/" + tag.split(":", 1)[1], first
        (ROOT / "code/streamlut" / tag.split(":", 1)[1]).write_text(body)
        continue
    run(src)
    if src.startswith("# 3."):                     # shrink the data set for the test
        pu = ns["pu"]
        pu.N_MEAS = N_MEAS
        pu.ARTIFICIAL = ARTIFICIAL
        pu.MIN_RAR_BYTES = 1000
        pu.URLS = (SERVER_A.as_uri() + "/{code}.rar", SERVER_B.as_uri() + "/{code}.rar")

# ---- checks
pu = ns["pu"]
checks = json.loads((ROOT / "pu/checks.json").read_text())
assert sorted(checks) == sorted(CODES)
assert checks[ONLY_ON_B]["source"] == "server_b" and checks["K001"]["source"] == "server_a"
rows = {r["stem"]: r for c in checks.values() for r in c["rows"]}
assert rows[QUIRK_VAR]["ok"] and rows[QUIRK_VAR]["note"] == "variable is X_other"
assert not rows[MISSING]["ok"] and rows[MISSING]["note"] == "missing from the archive"
assert not rows[UNREADABLE]["ok"] and rows[UNREADABLE]["note"].startswith("unreadable")
assert not rows[SHORT]["ok"] and rows[SHORT]["dur_s"] == 1.0
assert not rows["N15_M01_F10_KA08_2"]["ok"] and rows["N15_M01_F10_KA08_2"]["note"].startswith("excluded")
assert checks["KA30"]["unexpected"] == ["notes_extra"]
failed = {r["stem"] for r in ns["REPORT"]["checks"]["failed"]}
assert failed == {MISSING, UNREADABLE, SHORT, "N15_M01_F10_KA08_2"}, failed
assert not any((LOCAL / "rar").glob("*.rar")), "archives must be deleted after processing"
z = np.load(ROOT / "pu/b16k/K001.npz")
assert len(z.files) == 4 * N_MEAS and z[z.files[0]].shape == (64_000,)
# folds, codes, streams
folds = json.loads((ROOT / "w3/pu_folds.json").read_text())
for f in ("0", "1", "2"):
    codes = np.load(ROOT / f"w3/pu_fold{f}_codes.npz")
    assert SHORT not in codes.files and all(codes[k].dtype == np.int16 for k in codes.files[:3])
    for part, n in (("val", 30), ("test", 60)):
        eps = pu.load_streams(ROOT / f"w3/pu_streams_fold{f}_{part}.npz")
        assert len(eps) == n
        for e in eps:
            bearings = [pu.parse_rid(r)[0] for r, _, _ in e["sources"]]
            assert all(b in folds[f][part] for b in bearings), "a stream uses a bearing of another part"
            assert len({pu.parse_rid(r)[1] for r, _, _ in e["sources"]}) == 1
            assert e["y"][e["events"][1][0]] == pu.CLS_IDX[e["fault"]]
rep = json.loads((ROOT / "w3/w3_report.json").read_text())
assert rep["data_version"] == pu.DATA_VERSION and set(rep["difficulty_rf"]) == {"0", "1", "2"}
assert (ROOT / "w3/pu_episode_example.png").exists()
s0 = rep["streams"]["0"]["test"]
assert s0["ctrl_H_across_bearings"] == 1.0 and s0["ctrl_F_across_bearings"] == 1.0
s2 = rep["streams"]["2"]["test"]
assert s2["ctrl_F_across_bearings"] == 0.5         # fold 2 has a single outer-race test bearing
# a second run skips every prepared bearing (no download)
shutil.rmtree(SERVER_A)
shutil.rmtree(SERVER_B)
run(next(src for _, src, _ in bn.cells() if src.startswith("# 4.")))
print("W3 NOTEBOOK GLUE TEST: PASS")
