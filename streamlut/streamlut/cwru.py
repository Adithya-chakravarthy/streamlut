"""CWRU bearing data for the StreamLUT pilot (Week 1).

Every class comes from the 48 kHz drive-end recordings. The normal-baseline files
(97-100) are 48 kHz, while the usual fault files are 12 kHz; mixing them would give
the classes different resampling filters, which a model could learn instead of the
fault. So all files go through the same anti-aliased decimation to 12 kHz.

Split: leave one fault size out (after Hendriks et al., MSSP 169, 2022). In CWRU each
fault type and size is a different physical bearing, so the fault classes are split
bearing-wise. The healthy class is not: CWRU has a single healthy bearing, so its test
data comes from a held-out load of the same bearing. This is a known limitation of
CWRU and the reason the paper's main vibration benchmark is Paderborn.
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import numpy as np
import scipy.io
import scipy.signal

URL = "https://engineering.case.edu/sites/default/files/{fid}.mat"
FS_RAW = 48_000
FS = 12_000
DECIM = FS_RAW // FS
LOAD_RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}
CLASSES = ("N", "IR", "B", "OR")     # OR = outer race at 6:00 (centred)
FAULTS = ("IR", "B", "OR")
SIZES = (7, 14, 21)                  # fault diameter in mils (0.001 in)

# 48 kHz drive-end files (engineering.case.edu/bearingdatacenter), motor loads 0..3 HP.
FILES = {
    ("N", 0): (97, 98, 99, 100),
    ("IR", 7): (109, 110, 111, 112),
    ("B", 7): (122, 123, 124, 125),
    ("OR", 7): (135, 136, 137, 138),
    ("IR", 14): (174, 175, 176, 177),
    ("B", 14): (189, 190, 191, 192),
    ("OR", 14): (201, 202, 203, 204),
    ("IR", 21): (213, 214, 215, 217),   # there is no file 216
    ("B", 21): (226, 227, 228, 229),
    ("OR", 21): (238, 239, 240, 241),
}


# Files left out after the Week 1 checks (data version cwru-v1.1).
EXCLUDE = {
    174: ("holds X173_DE_time instead of X174, has no RPM, and has 63,788 samples: "
          "1.33 s at 48 kHz, while the other load-0 files last about 5 s. At 12 kHz it "
          "would last 5.3 s, so it is most likely a 12 kHz recording; decimating it as "
          "48 kHz would shift its fault frequencies 4x."),
}
DATA_VERSION = "cwru-v1.1 (file 174 excluded)"


def records(include_excluded=False):
    """One dict per file: fid, cls, size (mils, 0 for normal), load (HP), rpm_nominal."""
    out = []
    for (cls, size), fids in FILES.items():
        for load, fid in enumerate(fids):
            if fid in EXCLUDE and not include_excluded:
                continue
            out.append(dict(fid=fid, cls=cls, size=size, load=load,
                            rpm_nominal=LOAD_RPM[load]))
    return out


def _is_mat(path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(6) == b"MATLAB"
    except OSError:
        return False


def download(raw_dir, fids=None, retries=3, verbose=True):
    """Download the .mat files into raw_dir (files already present are skipped)."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    fids = list(fids) if fids is not None else [r["fid"] for r in records()]
    for fid in fids:
        path = raw_dir / f"{fid}.mat"
        if _is_mat(path):
            continue
        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(URL.format(fid=fid),
                                             headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                path.write_bytes(data)
                if not _is_mat(path):
                    raise IOError("downloaded file is not a MATLAB file")
                if verbose:
                    print(f"  {fid}.mat  {len(data) / 1e6:.1f} MB")
                break
            except Exception as e:  # network hiccup: retry, then fail loudly
                if attempt == retries:
                    raise RuntimeError(f"download of {fid}.mat failed: {e}") from e
                time.sleep(3 * attempt)
    return raw_dir


def load_de(path, fid):
    """Drive-end signal, RPM (or None) and a note about unusual file contents."""
    m = scipy.io.loadmat(str(path))
    key = f"X{fid:03d}_DE_time"
    de_keys = sorted(k for k in m if k.endswith("_DE_time"))
    note = ""
    if key not in m:
        if len(de_keys) != 1:
            raise KeyError(f"{fid}.mat: expected {key}, found {de_keys}")
        key = de_keys[0]
        note = f"used {key}"
    elif len(de_keys) > 1:
        others = [k for k in de_keys if k != key]
        note = f"also contains {others}; used {key}"
    x = np.asarray(m[key], dtype=np.float64).ravel()
    rpm_key = f"X{fid:03d}RPM"
    rpm = float(np.asarray(m[rpm_key]).ravel()[0]) if rpm_key in m else None
    return x, rpm, note


def load_all(raw_dir, rpm_tol=40.0, min_s=3.0, max_s=30.0):
    """Load every file. Returns (table, signals at 48 kHz); each table row has an 'ok' flag
    (plausible duration, RPM close to the nominal speed for its load, finite non-constant data)."""
    table, signals = [], {}
    for r in records():
        x, rpm, note = load_de(Path(raw_dir) / f"{r['fid']}.mat", r["fid"])
        dur = len(x) / FS_RAW
        ok_dur = min_s <= dur <= max_s
        ok_rpm = rpm is None or abs(rpm - r["rpm_nominal"]) <= rpm_tol
        ok_val = bool(np.isfinite(x).all() and x.std() > 0)
        table.append({**r, "n_raw": int(len(x)), "dur_s": round(float(dur), 2),
                      "rpm": rpm, "ok": bool(ok_dur and ok_rpm and ok_val),
                      "note": note})
        signals[r["fid"]] = x
    return table, signals


def decimate(x):
    """48 kHz -> 12 kHz with an anti-alias FIR, applied identically to every class.
    Zero-phase filtering is offline dataset preparation that stands in for the analog
    anti-alias filter of a 12 kHz sensor; it is not part of any model."""
    return scipy.signal.decimate(np.asarray(x, np.float64), DECIM,
                                 ftype="fir", zero_phase=True).astype(np.float32)


def fold_split(fold):
    """Leave one fault size out; fold in {0, 1, 2} holds out SIZES[fold].
    test : faults of the held-out size (all loads) + normal at load `fold`
    val  : faults of the other two sizes at load 3 + normal at load 3
    train: faults of the other two sizes at loads 0-2 + the remaining normal loads"""
    if fold not in (0, 1, 2):
        raise ValueError("fold must be 0, 1 or 2")
    test_size = SIZES[fold]
    part = {"train": [], "val": [], "test": []}
    for r in records():
        if r["cls"] == "N":
            p = "test" if r["load"] == fold else ("val" if r["load"] == 3 else "train")
        elif r["size"] == test_size:
            p = "test"
        else:
            p = "val" if r["load"] == 3 else "train"
        part[p].append(r["fid"])
    check_split(part, test_size)
    return part


def check_split(part, test_size):
    """Leakage checks; raises AssertionError on failure."""
    meta = {r["fid"]: r for r in records()}
    sets = {k: set(v) for k, v in part.items()}
    assert not (sets["train"] & sets["val"]), "train/val overlap"
    assert not (sets["train"] & sets["test"]), "train/test overlap"
    assert not (sets["val"] & sets["test"]), "val/test overlap"
    assert set().union(*sets.values()) == set(meta), "a file is missing from the split"
    for p in ("train", "val"):
        assert all(meta[f]["size"] != test_size for f in sets[p]), \
            f"{p} contains the held-out fault size"
    for p in ("train", "val", "test"):
        present = {meta[f]["cls"] for f in sets[p]}
        assert present == set(CLASSES), f"{p} misses classes {set(CLASSES) - present}"
    return True


def fit_full_scale(arrays, q=99.99, margin=1.5):
    """ADC full scale from training data only: a high percentile of |x| plus a margin."""
    a = np.concatenate([np.abs(np.asarray(x, np.float64)).ravel() for x in arrays])
    return float(np.percentile(a, q) * margin)


def quantize12(x, full_scale):
    """Signed 12-bit codes in [-2048, 2047], as an ADC with this full scale would deliver."""
    c = np.round(np.asarray(x, np.float64) / full_scale * 2047.0)
    return np.clip(c, -2048, 2047).astype(np.int16)
