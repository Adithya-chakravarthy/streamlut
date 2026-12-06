"""MIT-BIH Atrial Fibrillation Database (AFDB) for Week 6.

Download from PhysioNet; minimal WFDB readers (header, format-212 signals, MIT annotations)
with matching writers for the tests; per-sample rhythm labels; flat-line (unreadable block or
lead-off) masks; record-wise folds; a class-balanced crop sampler; and the AF evaluation:
per-sample AF vs non-AF with guard bands, EC57-style episode and duration sensitivity / +P,
AF onset delay, false alarms per hour, and Einhaus-style 42-s windows, with a cluster
bootstrap over records.

The AFDB samples are the original 12-bit ADC codes (format 212, +-10 mV), so they are used
as they are: no resampling, no requantization. Lead 1 (the first signal) only.
"""
import time
import urllib.request
from pathlib import Path

import numpy as np

from . import pilot_np

DATA_VERSION = "afdb-v1.0"
BASE_URL = "https://physionet.org/files/afdb/1.0.0/"
RECORDS = ("04015", "04043", "04048", "04126", "04746", "04908", "04936", "05091", "05121",
           "05261", "06426", "06453", "06995", "07162", "07859", "07879", "07910", "08215",
           "08219", "08378", "08405", "08434", "08455")
NO_SIGNALS = ("00735", "03665")               # rhythm annotations only: not usable
SUSPECT = ("04936", "05091")                  # annotations questioned in the literature: secondary analysis without them
FS = 250
CLASSES = ("non-AF", "AF")
RHYTHM_CODES = {"(N": 0, "(AFIB": 1, "(AFL": 2, "(J": 3}   # AF = AFIB only; AFL and J count as non-AF
EXTS = ("hea", "dat", "atr")

# Fixed before any W6 run. The decision stage is v1.4's, unchanged in integer terms (b = 12,
# theta = 0, k = 1): at 250 Hz its time constant is 4,096 samples = 16.4 s.
PROTOCOL_AF = dict(version="af-v1.0", fs=FS, lead=0, warmup_s=60.0, guard_s=5.0, hold_s=5.0,
                   window_s=42.0, ema_bits=12, flat_run_s=1.0, n_folds=5, thr_stride=10,
                   n_boot=1999, boot_seed=2026)


# ----------------------------------------------------------------------------- download
def download(dest, records=RECORDS, base=None, log=print, retries=3):
    """Every record's .hea, .dat and .atr into dest; files already there are kept."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    base = base or BASE_URL
    got = 0
    for rec in records:
        for ext in EXTS:
            path = dest / f"{rec}.{ext}"
            if path.exists() and path.stat().st_size > 0:
                continue
            for attempt in range(1, retries + 1):
                try:
                    tmp = path.with_suffix(path.suffix + ".part")
                    urllib.request.urlretrieve(base + f"{rec}.{ext}", tmp)
                    tmp.replace(path)
                    got += 1
                    break
                except Exception as e:                      # noqa: BLE001 - network errors vary
                    if attempt == retries:
                        raise RuntimeError(f"could not download {rec}.{ext}: {e}") from e
                    time.sleep(2 * attempt)
        log(f"  {rec}: ok")
    return got


# ----------------------------------------------------------------------------- WFDB readers
def read_header(path):
    lines = [ln.strip() for ln in Path(path).read_text(encoding="latin-1").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    f0 = lines[0].split()
    n_sig = int(f0[1])
    fs = float(f0[2].split("/")[0].split("(")[0]) if len(f0) > 2 else float(FS)
    n = int(f0[3]) if len(f0) > 3 else None
    sigs = []
    for ln in lines[1:1 + n_sig]:
        p = ln.split()
        fmt = p[1]
        offset = 0
        if "+" in fmt:
            fmt, off = fmt.split("+", 1)
            offset = int(off)
        fmt = fmt.split("x")[0].split(":")[0]
        sigs.append(dict(file=p[0], fmt=fmt, offset=offset, desc=" ".join(p[8:]) if len(p) > 8 else ""))
    return dict(name=f0[0].split("/")[0], n_sig=n_sig, fs=fs, n=n, sigs=sigs)


def read_212(path, n_sig, n=None, offset=0):
    """Format 212: two 12-bit two's-complement samples in every 3 bytes, signals interleaved.
    Returns (n, n_sig) int16."""
    raw = np.fromfile(path, np.uint8, offset=offset)
    total = (len(raw) // 3) * 2
    total -= total % n_sig
    if n is not None:
        total = min(total, int(n) * n_sig)
    t = raw[:((total + 1) // 2) * 3].reshape(-1, 3).astype(np.int16)
    s = np.empty(2 * len(t), np.int16)
    s[0::2] = t[:, 0] | ((t[:, 1] & 0x0F) << 8)
    s[1::2] = t[:, 2] | ((t[:, 1] & 0xF0) << 4)
    s[s >= 2048] -= 4096
    return s[:total].reshape(-1, n_sig)


def read_ann(path):
    """MIT annotation format -> [(sample, type code, aux text)]. SKIP moves the time; AUX
    text belongs to the annotation before it; NUM/SUB/CHN are ignored."""
    b = np.fromfile(path, np.uint8)
    out, i, t = [], 0, 0
    while i + 1 < len(b):
        w = int(b[i]) | (int(b[i + 1]) << 8)
        i += 2
        code, val = w >> 10, w & 0x3FF
        if code == 0 and val == 0:
            break
        if code == 59:                                   # SKIP: 32-bit interval, high word first
            hi = int(b[i]) | (int(b[i + 1]) << 8)
            lo = int(b[i + 2]) | (int(b[i + 3]) << 8)
            skip = (hi << 16) | lo
            t += skip - (1 << 32) if skip >= (1 << 31) else skip
            i += 4
            continue
        if code == 63:                                   # AUX: val bytes (+1 pad byte if odd)
            txt = bytes(b[i:i + val]).split(b"\x00")[0].decode("latin-1")
            i += val + (val & 1)
            if out:
                out[-1] = (out[-1][0], out[-1][1], txt)
            continue
        if code in (60, 61, 62):                         # NUM, SUB, CHN
            continue
        t += val
        out.append((t, code, ""))
    return out


def write_212(path, sig):
    """sig (n, n_sig) of 12-bit values -> a format-212 file (for the tests)."""
    s = np.asarray(sig, np.int64).reshape(-1) & 0xFFF
    if len(s) % 2:
        s = np.r_[s, 0]
    a, c = s[0::2], s[1::2]
    out = np.empty((len(a), 3), np.uint8)
    out[:, 0] = a & 0xFF
    out[:, 1] = ((a >> 8) & 0x0F) | (((c >> 8) & 0x0F) << 4)
    out[:, 2] = c & 0xFF
    out.tofile(path)


def write_ann(path, anns):
    """[(sample, code, aux)] -> an MIT annotation file (for the tests)."""
    out, t = bytearray(), 0
    for s, code, aux in anns:
        d = int(s) - t
        if d > 1023 or d < 0:
            out += (59 << 10).to_bytes(2, "little")
            out += ((d >> 16) & 0xFFFF).to_bytes(2, "little") + (d & 0xFFFF).to_bytes(2, "little")
            d = 0
        out += ((int(code) << 10) | d).to_bytes(2, "little")
        t = int(s)
        if aux:
            raw = aux.encode("latin-1") + b"\x00"
            out += ((63 << 10) | len(raw)).to_bytes(2, "little") + raw + (b"\x00" if len(raw) % 2 else b"")
    out += b"\x00\x00"
    Path(path).write_bytes(bytes(out))


def write_record(folder, name, sig, anns, fs=FS):
    """A WFDB record (.hea, .dat in format 212, .atr) for the tests."""
    folder = Path(folder)
    sig = np.asarray(sig)
    n, n_sig = sig.shape
    write_212(folder / f"{name}.dat", sig)
    lines = [f"{name} {n_sig} {fs:g} {n}"]
    lines += [f"{name}.dat 212 200 12 0 0 0 0 ECG{j + 1}" for j in range(n_sig)]
    (folder / f"{name}.hea").write_text("\n".join(lines) + "\n")
    write_ann(folder / f"{name}.atr", anns)


# ----------------------------------------------------------------------------- labels and masks
def rhythm_array(anns, n):
    """Per-sample rhythm code (RHYTHM_CODES; -1 before the first rhythm annotation or for an
    unknown rhythm), from the rhythm-change annotations (aux text starting with '(')."""
    r = np.full(int(n), -1, np.int8)
    pts = sorted((int(s), RHYTHM_CODES.get(aux.strip(), -1)) for s, _, aux in anns if aux.startswith("("))
    for k, (s, c) in enumerate(pts):
        e = pts[k + 1][0] if k + 1 < len(pts) else int(n)
        r[max(0, s):max(0, min(int(n), e))] = c
    return r


def af_label(rhythm):
    """1 = AF (AFIB), 0 = non-AF (N, AFL, J), -1 = unlabeled."""
    rhythm = np.asarray(rhythm)
    return np.where(rhythm < 0, -1, rhythm == 1).astype(np.int8)


def runs(mask):
    """Maximal runs of True -> (starts, ends)."""
    m = np.asarray(mask, bool).astype(np.int8)
    d = np.diff(np.r_[0, m, 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def flat_mask(x, min_run):
    """True inside runs of >= min_run identical consecutive values (flat lines)."""
    x = np.asarray(x)
    if len(x) == 0:
        return np.zeros(0, bool)
    change = np.flatnonzero(np.diff(x) != 0) + 1
    st, en = np.r_[0, change], np.r_[change, len(x)]
    bad = np.zeros(len(x), bool)
    for s, e in zip(st[(en - st) >= min_run], en[(en - st) >= min_run]):
        bad[s:e] = True
    return bad


def load_record(folder, rec, P=PROTOCOL_AF):
    """One record from its WFDB files: x (int16 codes of the lead), rhythm (int8), valid (bool)."""
    folder = Path(folder)
    h = read_header(folder / f"{rec}.hea")
    s = h["sigs"][P["lead"]]
    if s["fmt"] != "212":
        raise ValueError(f"{rec}: format {s['fmt']}, expected 212")
    sig = read_212(folder / s["file"], h["n_sig"], h["n"], s["offset"])
    x = np.ascontiguousarray(sig[:, P["lead"]])
    rhythm = rhythm_array(read_ann(folder / f"{rec}.atr"), len(x))
    valid = ~flat_mask(x, int(P["flat_run_s"] * P["fs"]))
    return dict(x=x, rhythm=rhythm, valid=valid, n_header=h["n"], fs=h["fs"])


def record_summary(r, fs=FS):
    lab = af_label(r["rhythm"])
    ok = r["valid"] & (lab >= 0)
    return dict(hours=len(r["x"]) / fs / 3600, af_frac=float((lab[ok] == 1).mean()) if ok.any() else 0.0,
                flat_frac=float((~r["valid"]).mean()), unlabeled_frac=float((lab < 0).mean()),
                af_episodes=int(len(runs(lab == 1)[0])),
                rhythms={k: float((r["rhythm"] == v).mean()) for k, v in RHYTHM_CODES.items()})


def make_folds(af_frac, n_folds=5):
    """Record-wise folds: records sorted by AF share (then name), dealt in a snake order, so
    every fold mixes high- and low-AF records."""
    order = sorted(af_frac, key=lambda r: (-af_frac[r], r))
    folds = [[] for _ in range(n_folds)]
    for i, r in enumerate(order):
        k = i % (2 * n_folds)
        folds[k if k < n_folds else 2 * n_folds - 1 - k].append(r)
    return [sorted(f) for f in folds]


# ----------------------------------------------------------------------------- training crops
class AFSampler:
    """Class-balanced crops for AF vs non-AF: each crop lies inside one run of a single class
    with valid, labeled samples. Per class: a record uniformly among those with such runs,
    then a start uniformly over that record's usable positions."""

    def __init__(self, recs, crop_len, per_class, seed=0):
        self.recs, self.L, self.per_class = recs, int(crop_len), int(per_class)
        self.runs = {0: [], 1: []}
        for i, r in enumerate(recs):
            lab = af_label(r["rhythm"])
            for c in (0, 1):
                st, en = runs((lab == c) & r["valid"])
                use = en - st - self.L + 1
                keep = use > 0
                if keep.any():
                    self.runs[c].append((i, st[keep], np.cumsum(use[keep])))
        missing = [CLASSES[c] for c in (0, 1) if not self.runs[c]]
        if missing:
            raise ValueError(f"no training run long enough for {missing}")
        self.rng = np.random.default_rng(seed)
        self.last = []

    def batch(self):
        X, Y = [], []
        self.last = []
        for c in (0, 1):
            R = self.runs[c]
            for _ in range(self.per_class):
                i, st, cs = R[int(self.rng.integers(len(R)))]
                u = int(self.rng.integers(cs[-1]))
                k = int(np.searchsorted(cs, u, side="right"))
                s = int(st[k] + (u - (cs[k - 1] if k else 0)))
                X.append(self.recs[i]["x"][s:s + self.L])
                Y.append(c)
                self.last.append((i, s, c))
        return np.stack(X).astype(np.int16), np.asarray(Y, np.int64)


# ----------------------------------------------------------------------------- evaluation
def decisions(scores, ema_bits=PROTOCOL_AF["ema_bits"]):
    """v1.4 decision stage: argmax of the running average (ties -> non-AF)."""
    return np.argmax(pilot_np.ema(scores, ema_bits), axis=1).astype(np.int8)


def record_stats(dec, rhythm, valid, P=PROTOCOL_AF):
    """Everything the AF metrics need from one record (counts only, so records can be pooled
    and resampled):
      per-sample confusion over scored samples: after the warm-up, valid, labeled, and outside
        +-guard_s of every change of (label, validity);
      EC57-style episodes: reference AF runs vs detected AF runs after the warm-up (a run is
        found if it overlaps any run of the other kind); durations over valid labeled samples;
      AF onset delay: from each non-AF -> AF change after the warm-up to the first sample of a
        detected run that stays AF for hold_s (or to the end of the episode); else a miss;
      false alarms: detected runs that start in scored non-AF time;
      windows: non-overlapping window_s windows after the warm-up that are all valid and all AF
        or all sinus rhythm (N); the decision is the majority of the window's samples."""
    fs = P["fs"]
    dec = np.asarray(dec, np.int8)
    n = len(dec)
    rhythm = np.asarray(rhythm)[:n]
    valid = np.asarray(valid, bool)[:n]
    lab = af_label(rhythm)
    w0 = min(n, int(P["warmup_s"] * fs))
    state = np.where(valid, lab, -2)
    change = np.flatnonzero(np.diff(state) != 0) + 1
    near = np.zeros(n + 1, np.int64)
    g = int(P["guard_s"] * fs)
    np.add.at(near, np.clip(change - g, 0, n), 1)
    np.add.at(near, np.clip(change + g, 0, n), -1)
    guard = np.cumsum(near)[:n] > 0
    scored = (state >= 0) & ~guard
    scored[:w0] = False
    conf = np.zeros((2, 2), np.int64)
    np.add.at(conf, (lab[scored].astype(np.int64), dec[scored].astype(np.int64)), 1)
    after = np.zeros(n, bool)
    after[w0:] = True
    ref = (lab == 1) & after
    det = (dec == 1) & after
    rs, re_ = runs(ref)
    ds, de = runs(det)
    cdet, cref = np.r_[0, np.cumsum(det)], np.r_[0, np.cumsum(ref)]
    ok = valid & (lab >= 0)
    stats = dict(conf=conf.tolist(), ep_ref=int(len(rs)), ep_ref_hit=int(np.sum(cdet[re_] - cdet[rs] > 0)),
                 ep_det=int(len(ds)), ep_det_hit=int(np.sum(cref[de] - cref[ds] > 0)),
                 dur_ref=int(np.sum(ref & ok)), dur_det=int(np.sum(det & ok)), dur_both=int(np.sum(ref & det & ok)))
    hold = int(P["hold_s"] * fs)
    delays, misses, onsets = [], 0, 0
    for s, e in zip(rs, re_):
        if s <= w0 or s == 0 or lab[s - 1] != 0 or not valid[s - 1]:
            continue                                     # not a real non-AF -> AF change
        onsets += 1
        hit = None
        for a, b in zip(ds[(de > s) & (ds < e)], de[(de > s) & (ds < e)]):
            t = max(a, s)
            if b - t >= min(hold, e - t):
                hit = t
                break
        if hit is None:
            misses += 1
        else:
            delays.append((hit - s) / fs)
    fa = int(np.sum(scored[ds] & (lab[ds] == 0))) if len(ds) else 0
    W = int(P["window_s"] * fs)
    nw = n // W
    wconf = np.zeros((2, 2), np.int64)
    if nw:
        rr = rhythm[:nw * W].reshape(nw, W)
        vv = valid[:nw * W].reshape(nw, W)
        dd = dec[:nw * W].reshape(nw, W)
        pure_af, pure_n = (rr == 1).all(1), (rr == 0).all(1)
        keep = vv.all(1) & (pure_af | pure_n) & (np.arange(nw) * W >= w0)
        wt = pure_af[keep].astype(np.int64)
        wd = (dd[keep].mean(1) > 0.5).astype(np.int64)
        np.add.at(wconf, (wt, wd), 1)
    stats.update(onsets=onsets, delays=delays, misses=misses, fa=fa,
                 nonaf_s=float(np.sum(scored & (lab == 0)) / fs), af_s=float(np.sum(scored & (lab == 1)) / fs),
                 win_conf=wconf.tolist(), hours=n / fs / 3600)
    return stats


def _f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")


def aggregate(stats):
    """Pooled AF metrics over records (sums of counts, then ratios)."""
    conf = np.sum([np.asarray(s["conf"]) for s in stats], axis=0) if stats else np.zeros((2, 2))
    tn, fp, fn, tp = conf[0, 0], conf[0, 1], conf[1, 0], conf[1, 1]
    sumk = lambda k: float(sum(s[k] for s in stats))
    div = lambda a, b: a / b if b else float("nan")
    delays = [d for s in stats for d in s["delays"]]
    wc = np.sum([np.asarray(s["win_conf"]) for s in stats], axis=0) if stats else np.zeros((2, 2))
    wtn, wfp, wfn, wtp = wc[0, 0], wc[0, 1], wc[1, 0], wc[1, 1]
    f1_af, f1_n = _f1(tp, fp, fn), _f1(tn, fn, fp)
    wf1_af, wf1_n = _f1(wtp, wfp, wfn), _f1(wtn, wfn, wfp)
    return dict(macro_f1=float(np.nanmean([f1_af, f1_n])) if conf.sum() else float("nan"), f1_af=float(f1_af),
                se=div(tp, tp + fn), sp=div(tn, tn + fp), ppv=div(tp, tp + fp), acc=div(tp + tn, conf.sum()),
                ep_se=div(sumk("ep_ref_hit"), sumk("ep_ref")), ep_ppv=div(sumk("ep_det_hit"), sumk("ep_det")),
                dur_se=div(sumk("dur_both"), sumk("dur_ref")), dur_ppv=div(sumk("dur_both"), sumk("dur_det")),
                delay_med_s=float(np.median(delays)) if delays else float("nan"),
                delay_p90_s=float(np.percentile(delays, 90)) if delays else float("nan"),
                miss_rate=div(sumk("misses"), sumk("onsets")), onsets=int(sumk("onsets")),
                fa_per_h=div(sumk("fa"), sumk("nonaf_s") / 3600), win_acc=div(wtp + wtn, wc.sum()),
                win_f1_af=float(wf1_af), win_macro_f1=float(np.nanmean([wf1_af, wf1_n])) if wc.sum() else float("nan"),
                n_windows=int(wc.sum()), n_records=len(stats), hours=sumk("hours"))


CI_KEYS = ("macro_f1", "se", "sp", "ppv", "ep_se", "ep_ppv", "dur_se", "dur_ppv", "delay_med_s",
           "miss_rate", "fa_per_h", "win_acc", "win_f1_af")


def bootstrap_ci(stats, keys=CI_KEYS, n_boot=PROTOCOL_AF["n_boot"], seed=PROTOCOL_AF["boot_seed"]):
    """Cluster bootstrap over records (each record = one cluster): 95 % percentile CIs."""
    rng = np.random.default_rng(seed)
    n = len(stats)
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        m = aggregate([stats[i] for i in rng.integers(0, n, n)])
        for k in keys:
            draws[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in draws.items()}


def paired_ci(stats_a, stats_b, keys=CI_KEYS, n_boot=PROTOCOL_AF["n_boot"], seed=PROTOCOL_AF["boot_seed"]):
    """a minus b on the same records (same order), with paired record resamples."""
    assert len(stats_a) == len(stats_b)
    rng = np.random.default_rng(seed)
    n = len(stats_a)
    pa, pb = aggregate(stats_a), aggregate(stats_b)
    point = {k: pa[k] - pb[k] for k in keys}
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ma, mb = aggregate([stats_a[i] for i in idx]), aggregate([stats_b[i] for i in idx])
        for k in keys:
            draws[k].append(ma[k] - mb[k])
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in draws.items()}
    return dict(point=point, ci=ci, excludes_0={k: bool(ci[k][0] > 0 or ci[k][1] < 0) for k in keys})


# ----------------------------------------------------------------------------- self-test
def _synthetic(n_min=6, seed=0, flat=False, pattern=None):
    """A synthetic ECG-like record: QRS-like spikes, regular RR in non-AF, irregular in AF.
    pattern: [(seconds, rhythm)] segments; by default random 60-150 s segments, alternating."""
    rng = np.random.default_rng(seed)
    n = int(n_min * 60 * FS)
    x = rng.normal(0, 20, n)
    segs, t, af = [], 0, bool(seed % 2)
    if pattern:
        for sec, rh in pattern:
            if t < n:
                segs.append((t, min(n, t + int(sec * FS)), rh))
                t += int(sec * FS)
        if t < n:
            segs.append((t, n, "(N"))
    while t < n:
        L = int(rng.integers(60, 150) * FS)
        segs.append((t, min(n, t + L), "(AFIB" if af else "(N"))
        t += L
        af = not af
    for a, b, rh in segs:
        p = a + int(rng.integers(0, 100))
        while p < b - 10:
            x[p:p + 5] += np.array([200, 600, 900, 500, 150])
            rr = rng.normal(0.6, 0.15) if rh == "(AFIB" else rng.normal(0.85, 0.02)
            p += int(max(0.3, rr) * FS)
    sig = np.clip(np.round(np.c_[x, 0.5 * x]), -2048, 2047).astype(np.int16)
    if flat:
        sig[int(2.0 * 60 * FS):int(2.0 * 60 * FS) + 3 * FS] = 0
    anns = [(a, 28, rh) for a, b, rh in segs]
    anns += [(int(p), 1, "") for p in range(100, n, 5000)]          # beat-like annotations without aux
    return sig, anns, segs


def self_test(verbose=True):
    import tempfile
    # format 212: every 12-bit value, odd and even lengths, two signals
    vals = np.arange(-2048, 2048, dtype=np.int16)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        sig = np.c_[vals, vals[::-1]]
        write_212(td / "a.dat", sig)
        assert np.array_equal(read_212(td / "a.dat", 2, len(sig)), sig)
        write_212(td / "b.dat", sig[:7])
        assert np.array_equal(read_212(td / "b.dat", 2, 7), sig[:7])
        # annotations: long gaps (SKIP), aux text of odd and even length, end marker
        anns = [(0, 28, "(N"), (900, 1, ""), (5000, 28, "(AFIB"), (70000, 28, "(AFL"), (70001, 5, ""),
                (2 ** 20, 28, "(J")]
        write_ann(td / "a.atr", anns)
        assert read_ann(td / "a.atr") == anns
        # a whole record
        sig, anns, segs = _synthetic(5, seed=3, flat=True)
        write_record(td, "r1", sig, anns)
        h = read_header(td / "r1.hea")
        assert h["n_sig"] == 2 and h["fs"] == FS and h["n"] == len(sig) and h["sigs"][0]["fmt"] == "212"
        r = load_record(td, "r1")
        assert np.array_equal(r["x"], sig[:, 0]) and r["n_header"] == len(sig)
        for a, b, rh in segs:
            assert (r["rhythm"][a:b] == RHYTHM_CODES[rh]).all()
        fl = int(2.0 * 60 * FS)
        assert (~r["valid"][fl:fl + 3 * FS]).all() and r["valid"][:fl].all() and r["valid"][fl + 3 * FS:].all()
    # labels, runs, flat mask
    assert af_label(np.array([-1, 0, 1, 2, 3])).tolist() == [-1, 0, 1, 0, 0]
    st, en = runs(np.array([0, 1, 1, 0, 1]))
    assert st.tolist() == [1, 4] and en.tolist() == [3, 5]
    assert flat_mask(np.array([1, 2, 2, 2, 3]), 3).tolist() == [False, True, True, True, False]
    # folds: snake order, sizes 5,5,5,4,4, every record once
    frac = {r: (i * 37 % 23) / 23 for i, r in enumerate(RECORDS)}
    folds = make_folds(frac)
    assert sorted(sum(folds, [])) == sorted(RECORDS) and [len(f) for f in folds] == [5, 5, 5, 4, 4]
    # sampler: crops inside single-class valid runs
    pattern = [(90, "(N"), (80, "(AFIB"), (100, "(N"), (60, "(AFL"), (90, "(AFIB"), (40, "(J")]
    sig, anns, segs = _synthetic(8, seed=1, flat=True, pattern=pattern)
    rec = dict(x=sig[:, 0], rhythm=rhythm_array(anns, len(sig)), valid=~flat_mask(sig[:, 0], FS))
    smp = AFSampler([rec], 938, 5, seed=0)
    lab = af_label(rec["rhythm"])
    seen = set()
    for _ in range(40):
        X, Y = smp.batch()
        assert X.shape == (10, 938) and Y.tolist() == [0] * 5 + [1] * 5
        for (i, st, c), xx in zip(smp.last, X):
            assert ((lab[st:st + 938] == c) & rec["valid"][st:st + 938]).all() and np.array_equal(xx, rec["x"][st:st + 938])
            seen.add(int(rec["rhythm"][st]))
    assert seen == {0, 1, 2, 3}                          # N, AFL and J are all drawn as non-AF
    # evaluation: perfect decisions give perfect metrics; all-non-AF gives Se 0 and misses
    n = len(rec["x"])
    P = PROTOCOL_AF
    perfect = np.where(lab == 1, 1, 0).astype(np.int8)
    s = record_stats(perfect, rec["rhythm"], rec["valid"], P)
    m = aggregate([s])
    assert m["se"] == 1.0 and m["sp"] == 1.0 and m["macro_f1"] == 1.0 and m["fa_per_h"] == 0.0
    assert m["ep_se"] == 1.0 and m["ep_ppv"] == 1.0 and m["dur_se"] == 1.0 and m["dur_ppv"] == 1.0
    assert s["onsets"] >= 1 and m["miss_rate"] == 0.0 and m["delay_med_s"] == 0.0
    none = np.zeros(n, np.int8)
    m0 = aggregate([record_stats(none, rec["rhythm"], rec["valid"], P)])
    assert m0["se"] == 0.0 and m0["sp"] == 1.0 and m0["miss_rate"] == 1.0 and m0["fa_per_h"] == 0.0
    # a decision lagging by 10 s: delay 10 s, hold met
    lag = np.r_[np.zeros(10 * FS, np.int8), perfect[:-10 * FS]]
    sl = record_stats(lag, rec["rhythm"], rec["valid"], P)
    assert all(abs(d - 10.0) < 1e-9 for d in sl["delays"]) and sl["misses"] == 0
    # one false alarm: an AF blip in the middle of a long non-AF stretch
    fa = perfect.copy()
    a, b, rh = segs[2]                                   # the 100-s N segment at 170-270 s
    assert rh == "(N"
    mid = (a + b) // 2
    fa[mid:mid + 3 * FS] = 1
    sf = record_stats(fa, rec["rhythm"], rec["valid"], P)
    assert sf["fa"] == 1 and sf["ep_det"] == s["ep_det"] + 1 and sf["ep_det_hit"] == s["ep_det_hit"]
    # windows: perfect decisions classify every kept window correctly
    wc = np.asarray(s["win_conf"])
    assert wc[0, 1] == 0 and wc[1, 0] == 0 and wc.sum() > 0
    # bootstrap: shapes and a zero paired difference for identical inputs
    stats = [record_stats(perfect, rec["rhythm"], rec["valid"], P), sl, sf]
    ci = bootstrap_ci(stats, n_boot=50)
    assert set(ci) == set(CI_KEYS) and all(len(v) == 2 for v in ci.values())
    pc = paired_ci(stats, stats, n_boot=50)
    assert all(abs(v) < 1e-12 for v in pc["point"].values() if v == v)
    if verbose:
        print(f"AFDB self-test: PASS (format 212, annotations, labels, folds, sampler, AF metrics; protocol {PROTOCOL_AF['version']})")
