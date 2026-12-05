"""Paderborn (PU) bearing data for StreamLUT (Week 3).

Data: KAt-DataCenter, Chair of Design and Drive Technology, Paderborn University
(Lessmeier et al., PHM Society European Conference 2016), licence CC BY-NC 4.0.
32 ball bearings of type 6203; 4 operating conditions x 20 measurements x 4 s;
the housing vibration (vibration_1) is sampled at 64 kHz.

How the paper uses it (plan v3.2, section 6):
- Classes: healthy (H), inner race (IR), outer race (OR). The test data are the 6 healthy
  bearings and the 11 bearings with real damage from accelerated lifetime tests. The 3
  bearings with combined inner + outer damage (KB23, KB24, KB27) are excluded.
- Three bearing-wise folds: every bearing, healthy ones included, is in exactly one test
  set. Validation uses one other bearing per class. The two outer-race damage types
  (pitting: KA04, KA16, KA22; indentations: KA15, KA30) are spread over the folds, so
  training always contains both.
- The 12 artificially damaged bearings are downloaded and prepared for optional extra
  training data only; they are never in validation or test.
- Every class is decimated from 64 kHz to 16 kHz with the same anti-alias filter, which
  emulates a 16 kHz sensor.
- An episode keeps one operating condition, so a splice changes the bearing but never the
  speed, torque or radial force.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
import scipy.io
import scipy.signal

from . import cwru, protocol, streams

# Official server first; Zenodo mirror (record 15845309, uploaded by J. van den Hoogen) as a
# fallback, checked against its published MD5 (the mirror has no KA08).
URLS = ("https://groups.uni-paderborn.de/kat/BearingDataCenter/{code}.rar",
        "https://zenodo.org/records/15845309/files/{code}.rar?download=1")
ZENODO_MD5 = {
    "K001": "af6dc58283d356cd438e7738a2d525b8", "K002": "88631bc0081a6470846d18189d46381d",
    "K003": "08b61792e1058dc47dd21071666bca2c", "K004": "5b9fde1c6d754806539f9a890ee6bbdd",
    "K005": "28d91412ad14583fbdfda958b64a8267", "K006": "b36389294fc5a21539d9fcfacfa3604a",
    "KA01": "5627ec9320199078205db5325c1c2f84", "KA03": "0bba6927ac1732d23934a909af4c1fc6",
    "KA04": "f87503ed69a624ba6e1d9e573e6c09fb", "KA05": "22b6ffd9ff083f084918c34f6ddcc538",
    "KA06": "be58a820fee4851b2c16a97a88c282cb", "KA07": "185e3de688149ebabf20c51d80fd7dd8",
    "KA09": "de9392fdbf878171a429c2451d2696fd", "KA15": "db518f97ba5bcaedb09c648a317431e0",
    "KA16": "ef848f5621f9c10523c313131d1a4c21", "KA22": "7a16a5bc88d5fe1d83d169f88f0709e8",
    "KA30": "715c0cf7862a7ba83e7c6a6fb5c91a61", "KB23": "bb87c72669baa9dbbefd10b5294ffcc8",
    "KB24": "c60ce8867c824583540794ae00cce333", "KB27": "965dd4af26391d7def4638c8b31a87e7",
    "KI01": "03429a4ab5e3768b7395d1654e55bead", "KI03": "26f0452f00ab698a4e657e27b7a249b3",
    "KI04": "a5a634fcdcb33a8501e7411d30441c6d", "KI05": "c777459ddc7a1d38df7155f09e0ce782",
    "KI07": "c26144f53ebcc34562bdc2e3a0ef1087", "KI08": "f546b3481ffdcd80f0d14a797db48deb",
    "KI14": "13603834975435ca10eb08de6d1840dc", "KI16": "db14eae04a213afd0d1ca99d3d850342",
    "KI17": "d1055fe5cc44948e5d3a39f2e0db9dbe", "KI18": "db5da511e9240dbc56ec1e850fd91699",
    "KI21": "911ce3e37a86d258818e3e93274752a2",
}

FS_RAW = 64_000
FS = 16_000
DECIM = FS_RAW // FS
CONDITIONS = ("N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04")
COND_DESC = {"N15_M07_F10": "1500 rpm, 0.7 Nm, 1000 N", "N09_M07_F10": "900 rpm, 0.7 Nm, 1000 N",
             "N15_M01_F10": "1500 rpm, 0.1 Nm, 1000 N", "N15_M07_F04": "1500 rpm, 0.7 Nm, 400 N"}
N_MEAS = 20
CLASSES = ("H", "IR", "OR")
FAULTS = ("IR", "OR")
CLS_IDX = {c: i for i, c in enumerate(CLASSES)}

HEALTHY = ("K001", "K002", "K003", "K004", "K005", "K006")
REAL = {"IR": ("KI04", "KI14", "KI16", "KI17", "KI18", "KI21"),
        "OR": ("KA04", "KA15", "KA16", "KA22", "KA30")}
COMBINED = ("KB23", "KB24", "KB27")
ARTIFICIAL = {"IR": ("KI01", "KI03", "KI05", "KI07", "KI08"),
              "OR": ("KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09")}
ALL_CODES = (HEALTHY + REAL["IR"] + REAL["OR"] + COMBINED + ARTIFICIAL["IR"]
             + ARTIFICIAL["OR"])
BEARING_INDEX = {c: i for i, c in enumerate(ALL_CODES)}

# Test bearings per fold. Validation of fold f = the first bearing of each class in the
# test group of fold (f + 1) % 3; training = the rest of the healthy and real bearings.
FOLD_TEST = {
    0: {"H": ("K001", "K004"), "IR": ("KI04", "KI16"), "OR": ("KA04", "KA15")},
    1: {"H": ("K002", "K005"), "IR": ("KI14", "KI18"), "OR": ("KA16", "KA30")},
    2: {"H": ("K003", "K006"), "IR": ("KI17", "KI21"), "OR": ("KA22",)},
}

EXCLUDE_FILES = {
    "N15_M01_F10_KA08_2": "reported unreadable by scipy.io.loadmat (dpmhm project); "
                          "KA08 is an artificial-damage bearing, used for training only",
}
DATA_VERSION = "pu-v1.0 (16 kHz; healthy + real damage, combined excluded; 3 bearing-wise folds)"
PROTOCOL = dict(protocol.PROTOCOL, fs=FS,
                version=protocol.PROTOCOL["version"] + " | PU: fs 16 kHz, 3 bearing-wise folds, "
                        "one operating condition per episode, control splices across bearings")


def class_of(code):
    if code in HEALTHY:
        return "H"
    for cls in FAULTS:
        if code in REAL[cls] or code in ARTIFICIAL[cls]:
            return cls
    raise KeyError(f"{code} has no single class (combined damage or unknown)")


def bearing_table(use_artificial=True):
    rows = [dict(code=c, cls="H", origin="healthy") for c in HEALTHY]
    rows += [dict(code=c, cls=k, origin="real") for k in FAULTS for c in REAL[k]]
    if use_artificial:
        rows += [dict(code=c, cls=k, origin="artificial") for k in FAULTS for c in ARTIFICIAL[k]]
    return rows


def stems(code):
    return [f"{cond}_{code}_{i}" for cond in CONDITIONS for i in range(1, N_MEAS + 1)]


def parse_stem(stem):
    p = stem.split("_")
    return "_".join(p[:3]), p[3], int(p[4])


def rec_id(stem):
    """Integer id of a measurement: bearing * 1000 + condition * 100 + measurement number."""
    cond, code, meas = parse_stem(stem)
    return BEARING_INDEX[code] * 1000 + CONDITIONS.index(cond) * 100 + meas


def parse_rid(rid):
    rid = int(rid)
    return ALL_CODES[rid // 1000], CONDITIONS[(rid % 1000) // 100], rid % 100


# ----------------------------------------------------------------------------- download
def _is_rar(path):
    try:
        with open(path, "rb") as f:
            return f.read(6) == b"Rar!\x1a\x07"
    except OSError:
        return False


def _source_label(url):
    """Host of a download URL (for a file:// URL: the folder that holds the archive)."""
    from urllib.parse import urlparse
    u = urlparse(url)
    return u.netloc or u.path.rsplit("/", 2)[-2]


def _md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


MIN_RAR_BYTES = 10_000_000        # every real archive is 150-190 MB


def download(rar_dir, codes, urls=None, retries=3, min_bytes=None, verbose=True):
    """Download <code>.rar for every bearing (valid files already present are kept).
    Tries the official server, then the Zenodo mirror (MD5-checked). Returns {code: source}."""
    urls = URLS if urls is None else urls
    min_bytes = MIN_RAR_BYTES if min_bytes is None else min_bytes
    rar_dir = Path(rar_dir)
    rar_dir.mkdir(parents=True, exist_ok=True)
    source = {}
    for code in codes:
        path = rar_dir / f"{code}.rar"
        if _is_rar(path) and path.stat().st_size >= min_bytes:
            source[code] = "present"
            continue
        errors = []
        for url in urls:
            for attempt in range(1, retries + 1):
                tmp = rar_dir / f"{code}.part"
                try:
                    t0 = time.time()
                    req = urllib.request.Request(url.format(code=code),
                                                 headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                        shutil.copyfileobj(r, f, length=1 << 22)
                    size = tmp.stat().st_size
                    if not _is_rar(tmp) or size < min_bytes:
                        raise IOError(f"not a RAR archive or too small ({size} bytes)")
                    if "zenodo" in url and code in ZENODO_MD5 and _md5(tmp) != ZENODO_MD5[code]:
                        raise IOError("MD5 differs from the Zenodo record")
                    tmp.replace(path)
                    source[code] = _source_label(url)
                    if verbose:
                        dt = max(time.time() - t0, 1e-3)
                        print(f"  {code}.rar  {size / 1e6:6.1f} MB  {size / 1e6 / dt:5.1f} MB/s  "
                              f"({source[code]})", flush=True)
                    break
                except Exception as e:  # retry, then try the next source
                    errors.append(f"{_source_label(url)} attempt {attempt}: {e}")
                    tmp.unlink(missing_ok=True)
                    time.sleep(2 * attempt)
            if code in source:
                break
        if code not in source:
            raise RuntimeError(f"download of {code}.rar failed:\n  " + "\n  ".join(errors))
    return source


def rar_tool():
    """The first available RAR extractor: (name, path) or (None, None)."""
    for name in ("unrar", "7z", "unar", "bsdtar"):
        exe = shutil.which(name)
        if exe:
            return name, exe
    return None, None


def extract(rar_path, out_dir):
    """Extract one archive; returns the .mat files found (searched recursively)."""
    name, exe = rar_tool()
    if exe is None:
        raise RuntimeError("no RAR extractor found: run  apt-get install -y unrar  (or unar)")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = {"unrar": [exe, "x", "-o+", "-inul", str(rar_path), str(out_dir) + "/"],
           "7z": [exe, "x", "-y", f"-o{out_dir}", str(rar_path)],
           "unar": [exe, "-f", "-q", "-o", str(out_dir), str(rar_path)],
           "bsdtar": [exe, "-xf", str(rar_path), "-C", str(out_dir)]}[name]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"{name} failed on {Path(rar_path).name}: "
                           f"{r.stderr.decode(errors='replace')[-300:]}")
    return sorted(out_dir.rglob("*.mat"))


# ----------------------------------------------------------------------------- loading
def load_vibration(path):
    """vibration_1 of one measurement (64 kHz, float64) and a note about unusual contents."""
    stem = Path(path).stem
    m = scipy.io.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    keys = [k for k in m if not k.startswith("__")]
    note = ""
    if stem in m:
        key = stem
    elif len(keys) == 1:
        key, note = keys[0], f"variable is {keys[0]}"
    else:
        raise KeyError(f"expected variable {stem}, found {keys}")
    channels = np.atleast_1d(getattr(m[key], "Y"))
    names = [str(getattr(ch, "Name")) for ch in channels]
    if "vibration_1" not in names:
        raise KeyError(f"no vibration_1 channel (found {names})")
    x = np.asarray(getattr(channels[names.index("vibration_1")], "Data"), np.float64).ravel()
    return x, note


def decimate(x):
    """64 kHz -> 16 kHz with an anti-alias FIR, applied identically to every class
    (offline stand-in for the analog anti-alias filter of a 16 kHz sensor)."""
    return scipy.signal.decimate(np.asarray(x, np.float64), DECIM,
                                 ftype="fir", zero_phase=True).astype(np.float32)


def process_bearing(rar_path, work_dir, code, min_s=3.5, max_s=4.5, keep_mat=False):
    """Extract one bearing, load and check every measurement, decimate to 16 kHz.
    Returns (rows, {stem: float32 signal}, unexpected file stems)."""
    d = Path(work_dir) / code
    shutil.rmtree(d, ignore_errors=True)
    files = extract(rar_path, d)
    by_stem = {f.stem: f for f in files}
    rows, sig = [], {}
    for stem in stems(code):
        cond, _, meas = parse_stem(stem)
        row = dict(stem=stem, code=code, cond=cond, meas=meas, ok=False, n_raw=0, dur_s=0.0,
                   rms=float("nan"), note="")
        if stem in EXCLUDE_FILES:
            row["note"] = "excluded: " + EXCLUDE_FILES[stem]
        elif stem not in by_stem:
            row["note"] = "missing from the archive"
        else:
            try:
                x, note = load_vibration(by_stem[stem])
                dur = len(x) / FS_RAW
                finite = bool(np.isfinite(x).all())
                ok = bool(min_s <= dur <= max_s and finite and x.std() > 0)
                row.update(n_raw=int(len(x)), dur_s=round(dur, 3),
                           rms=float(x.std()) if finite else float("nan"), ok=ok, note=note)
                if not ok and not note:
                    row["note"] = "implausible length or values"
                if ok:
                    sig[stem] = decimate(x)
            except Exception as e:
                row["note"] = f"unreadable: {type(e).__name__}: {e}"[:200]
        rows.append(row)
    unexpected = sorted(set(by_stem) - set(stems(code)))
    if not keep_mat:
        shutil.rmtree(d, ignore_errors=True)
    return rows, sig, unexpected


# ----------------------------------------------------------------------------- folds
def fold_split(fold, use_artificial=False):
    """Bearing-wise split: {'train', 'val', 'test'} -> bearing codes."""
    if fold not in FOLD_TEST:
        raise ValueError("fold must be 0, 1 or 2")
    test, val_src = FOLD_TEST[fold], FOLD_TEST[(fold + 1) % 3]
    part = {"train": [], "val": [], "test": []}
    for cls in CLASSES:
        group = HEALTHY if cls == "H" else REAL[cls]
        t, v = list(test[cls]), [val_src[cls][0]]
        part["test"] += t
        part["val"] += v
        part["train"] += [b for b in group if b not in t and b not in v]
    if use_artificial:
        part["train"] += [b for cls in FAULTS for b in ARTIFICIAL[cls]]
    check_split(part)
    return part


def check_split(part):
    """Leakage checks for one fold; raises AssertionError on failure."""
    sets = {k: set(v) for k, v in part.items()}
    assert not (sets["train"] & sets["val"]), "train/val share a bearing"
    assert not (sets["train"] & sets["test"]), "train/test share a bearing"
    assert not (sets["val"] & sets["test"]), "val/test share a bearing"
    for p in ("val", "test"):
        assert all(b in HEALTHY or b in REAL["IR"] or b in REAL["OR"] for b in sets[p]), \
            f"{p} holds an artificial or combined-damage bearing"
    for p in ("train", "val", "test"):
        present = {class_of(b) for b in sets[p]}
        assert present == set(CLASSES), f"{p} misses classes {set(CLASSES) - present}"
    assert all(sum(class_of(b) == c for b in sets["val"]) == 1 for c in CLASSES), \
        "validation needs exactly one bearing per class"
    assert not any(b in COMBINED for b in set().union(*sets.values())), "combined damage used"
    return True


def check_folds():
    """Across folds: every healthy and real bearing is tested exactly once."""
    tested = [b for f in FOLD_TEST for b in fold_split(f)["test"]]
    expected = list(HEALTHY) + list(REAL["IR"]) + list(REAL["OR"])
    assert sorted(tested) == sorted(expected), "a bearing is tested twice or never"
    return True


# ----------------------------------------------------------------------------- streams
def make_pool(codes, bearings):
    """{class: {bearing: {condition: [(rec_id, int16 codes), ...]}}} from {stem: codes}."""
    pool = {c: {} for c in CLASSES}
    for b in bearings:
        per_cond = {cond: [] for cond in CONDITIONS}
        for stem in stems(b):
            if stem in codes:
                per_cond[parse_stem(stem)[0]].append((rec_id(stem), codes[stem]))
        pool[class_of(b)][b] = per_cond
    return pool


def make_episode(rng, pool, fault, fs=FS, seg_s=(2.0, 4.0), xfade_ms=10.0, min_s=0.5):
    """H_a | H_b | F_c | F_d in one operating condition. A control splice (H|H, F|F) joins
    two different bearings when the part has more than one bearing of that class,
    otherwise two different measurements of the same bearing."""
    xfade = max(2, int(round(xfade_ms * 1e-3 * fs)))

    def enough(c, cond):        # material for a piece and its control piece in this condition
        with_data = [b for b in pool[c] if pool[c][b].get(cond)]
        return len(with_data) >= 2 or (len(with_data) == 1 and len(pool[c][with_data[0]][cond]) >= 2)

    usable = [cond for cond in CONDITIONS if enough("H", cond) and enough(fault, cond)]
    if not usable:
        raise ValueError("no operating condition has enough data for both classes")
    cond = usable[int(rng.integers(len(usable)))]
    order = ("H", "H", fault, fault)
    wants = [int(rng.uniform(*seg_s) * fs) for _ in order]
    pieces, sources, used = [], [], []
    for j, cls in enumerate(order):
        cands = sorted(b for b in pool[cls] if pool[cls][b].get(cond))
        if j in (1, 3):
            others = [b for b in cands if b != used[j - 1]]
            b = others[int(rng.integers(len(others)))] if others else used[j - 1]
            recs = [r for r in pool[cls][b][cond] if r[0] != sources[j - 1][0]]
            if not recs:
                raise ValueError(f"{b} has a single measurement in {cond}")
        else:
            b = cands[int(rng.integers(len(cands)))]
            recs = pool[cls][b][cond]
        rid, sig = recs[int(rng.integers(len(recs)))]
        n = min(wants[j], len(sig))
        if n < int(min_s * fs):
            raise ValueError(f"measurement {rid} is too short")
        s = int(rng.integers(0, len(sig) - n + 1))
        pieces.append(sig[s:s + n])
        sources.append((int(rid), s, n))
        used.append(b)
    x, joints = streams.splice(pieces, xfade)
    y = np.empty(len(x), np.int8)
    bounds = [0] + joints + [len(x)]
    for j, cls in enumerate(order):
        y[bounds[j]:bounds[j + 1]] = CLS_IDX[cls]
    h, f = CLS_IDX["H"], CLS_IDX[fault]
    events = [(joints[0], "control", h, h), (joints[1], "onset", h, f),
              (joints[2], "control", f, f)]
    x = np.clip(np.round(x), -2048, 2047).astype(np.int16)
    return dict(x=x, y=y, events=events, fault=fault, sources=sources,
                cluster=BEARING_INDEX[used[2]], cond=CONDITIONS.index(cond), bearings=used)


def build_streams(pool, n_episodes, seed, fs=FS, faults=FAULTS, **kw):
    rng = np.random.default_rng(seed)
    return [make_episode(rng, pool, faults[i % len(faults)], fs, **kw) for i in range(n_episodes)]


def save_streams(path, episodes):
    streams.save_streams(path, episodes, classes=CLASSES)


def load_streams(path):
    return streams.load_streams(path, classes=CLASSES)


def stream_summary(episodes, fs=FS):
    """Duration, clusters, conditions and how many control splices join two bearings."""
    ctrl_pairs = [(e["sources"][0][0] // 1000 != e["sources"][1][0] // 1000,
                   e["sources"][2][0] // 1000 != e["sources"][3][0] // 1000) for e in episodes]
    return dict(n=len(episodes), minutes=round(sum(len(e["x"]) for e in episodes) / fs / 60, 2),
                clusters=len({e["cluster"] for e in episodes}),
                conditions=[int(sum(e.get("cond", -1) == i for e in episodes))
                            for i in range(len(CONDITIONS))],
                ctrl_H_across_bearings=round(float(np.mean([a for a, _ in ctrl_pairs])), 3),
                ctrl_F_across_bearings=round(float(np.mean([b for _, b in ctrl_pairs])), 3),
                clipped=float(np.mean(np.concatenate([np.abs(e["x"]) >= 2047 for e in episodes]))))


# ----------------------------------------------------------------------------- self-test
def write_synthetic_mat(path, stem, x, var=None):
    """A .mat file laid out like the PU files: struct `stem` with a struct array Y whose
    element Name == 'vibration_1' holds the 64 kHz vibration (used by the tests)."""
    names = ["force", "phase_current_1", "phase_current_2", "speed", "torque",
             "temp_2_bearing_module", "vibration_1"]
    dt = [("Name", "O"), ("Type", "O"), ("Unit", "O"), ("Data", "O"), ("Raster", "O")]
    Y = np.zeros((1, len(names)), dtype=dt)
    for i, nm in enumerate(names):
        data = np.asarray(x, np.float64)[None, :] if nm == "vibration_1" else np.zeros((1, 16))
        Y[0, i] = (nm, "raw", "-", data, "HostService")
    top = {"Info": "synthetic", "Description": "synthetic", "X": np.zeros((1, 3)), "Y": Y}
    scipy.io.savemat(str(path), {var or stem: top})


def self_test(verbose=True):
    from . import pilot_np
    assert pilot_np.PU_CONDITIONS == CONDITIONS and pilot_np.speed_bit(CONDITIONS.index("N09_M07_F10")) == 1
    import tempfile
    rng = np.random.default_rng(0)
    # 1. folds: every healthy and real bearing tested once; no leakage; one val bearing/class
    check_folds()
    for f in FOLD_TEST:
        p = fold_split(f, use_artificial=True)
        assert set(ARTIFICIAL["IR"] + ARTIFICIAL["OR"]) <= set(p["train"])
        ors = [b for b in p["train"] if b in REAL["OR"]]
        assert {"KA15", "KA30"} & set(ors) and {"KA04", "KA16", "KA22"} & set(ors), \
            "training must contain both outer-race damage types"
    # 2. ids round-trip
    for stem in ("N15_M07_F10_K001_1", "N09_M07_F10_KA30_20", "N15_M07_F04_KI21_7"):
        cond, code, meas = parse_stem(stem)
        assert parse_rid(rec_id(stem)) == (code, cond, meas)
    # 3. loader on a file laid out like the PU files, and under another variable name
    with tempfile.TemporaryDirectory() as d:
        x = rng.normal(size=4000)
        write_synthetic_mat(Path(d) / "N15_M07_F10_K001_1.mat", "N15_M07_F10_K001_1", x)
        got, note = load_vibration(Path(d) / "N15_M07_F10_K001_1.mat")
        assert np.allclose(got, x) and note == ""
        write_synthetic_mat(Path(d) / "N15_M07_F10_K001_2.mat", "N15_M07_F10_K001_2", x,
                            var="N15_M07_F10_K001_9")
        got, note = load_vibration(Path(d) / "N15_M07_F10_K001_2.mat")
        assert np.allclose(got, x) and note == "variable is N15_M07_F10_K001_9"
    # 4. episodes: one condition, labels, events, control splices across bearings
    codes = {s: rng.integers(-300, 300, 64_000).astype(np.int16)
             for b in ("K001", "K004", "KI04", "KI16", "KA22") for s in stems(b)}
    pool = make_pool(codes, ["K001", "K004", "KI04", "KI16", "KA22"])
    eps = build_streams(pool, 40, seed=1)
    for e in eps:
        conds = {parse_rid(r)[1] for r, _, _ in e["sources"]}
        assert len(conds) == 1 and CONDITIONS.index(conds.pop()) == e["cond"]
        b = [parse_rid(r)[0] for r, _, _ in e["sources"]]
        assert b[0] != b[1], "H|H control splice must join two healthy bearings here"
        if e["fault"] == "IR":
            assert b[2] != b[3]
        else:                                    # one OR bearing: two different measurements
            assert b[2] == b[3] and e["sources"][2][0] != e["sources"][3][0]
        t_ctrl, t_on, t_ctrl2 = (ev[0] for ev in e["events"])
        assert e["y"][t_on - 1] == 0 and e["y"][t_on] == CLS_IDX[e["fault"]]
        assert 2 * FS <= t_ctrl <= 4 * FS + 1
    s = stream_summary(eps)
    assert s["ctrl_H_across_bearings"] == 1.0 and s["ctrl_F_across_bearings"] == 0.5
    with tempfile.TemporaryDirectory() as d:
        save_streams(Path(d) / "s.npz", eps[:5])
        back = load_streams(Path(d) / "s.npz")
        assert all(np.array_equal(a["x"], b["x"]) and a["events"] == b["events"]
                   and a["fault"] == b["fault"] and a["cond"] == b["cond"]
                   for a, b in zip(eps[:5], back))
    if verbose:
        print(f"PU self-test: PASS (folds, ids, .mat loader, episodes; protocol "
              f"{protocol.protocol_hash(PROTOCOL)})")
    return True
