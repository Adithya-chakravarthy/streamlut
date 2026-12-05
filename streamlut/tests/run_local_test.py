"""End-to-end test of the Week 1 pipeline on synthetic CWRU-shaped .mat files.

It mimics the real files' layout (X###_DE_time, X###RPM, 48 kHz, ~10 s), including
two quirks: a file holding a second DE variable (99.mat) and a file without RPM.
"""
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from streamlut import cwru, streams, protocol, sanity  # noqa: E402

RAW = HERE.parent / "synth_raw"
RAW.mkdir(exist_ok=True)
rng = np.random.default_rng(42)
MULT = {"IR": 5.4152, "B": 4.7135, "OR": 3.5848}
AMP = {7: 0.3, 14: 0.5, 21: 0.8}


def synth(cls, size, rpm, n):
    t = np.arange(n) / cwru.FS_RAW
    x = 0.05 * rng.standard_normal(n) + 0.02 * np.sin(2 * np.pi * rpm / 60 * t)
    if cls != "N":
        f = MULT[cls] * rpm / 60
        k = np.arange(int(1.5e-3 * cwru.FS_RAW))
        ring = np.exp(-k / (0.3e-3 * cwru.FS_RAW)) * np.sin(2 * np.pi * 3500 * k / cwru.FS_RAW)
        imp = np.zeros(n)
        imp[(np.arange(0, n / cwru.FS_RAW, 1 / f) * cwru.FS_RAW).astype(int)] = AMP[size]
        x += np.convolve(imp, ring)[:n]
    return x


t0 = time.time()
for r in cwru.records(include_excluded=True):
    # load-0 files last ~5 s and the others ~10 s, as in the real 48 kHz data
    n = 243_938 + int(rng.integers(0, 6000)) if r["load"] == 0 else 480_000 + int(rng.integers(0, 8000))
    if r["fid"] == 175:
        n = 381_890
    rpm = r["rpm_nominal"] + float(rng.integers(-5, 6))
    d = {f"X{r['fid']:03d}_DE_time": synth(r["cls"], r["size"], rpm, n)[:, None]}
    if r["fid"] != 217:
        d[f"X{r['fid']:03d}RPM"] = np.array([[rpm]])
    if r["fid"] == 99:
        d["X098_DE_time"] = synth("N", 0, rpm, 1000)[:, None]
    if r["fid"] == 175:
        d["X217_DE_time"] = synth("IR", 21, rpm, 1000)[:, None]
    if r["fid"] == 174:   # the real file: X173 variable, no RPM, 63,788 samples
        d = {"X173_DE_time": synth("IR", 14, 1797, 63_788)[:, None]}
    scipy.io.savemat(RAW / f"{r['fid']}.mat", d)
print(f"wrote {len(cwru.records(include_excluded=True))} synthetic .mat files in {time.time() - t0:.1f} s")

# the excluded file really looks like the one found on 4 Dec
x174, rpm174, note174 = cwru.load_de(RAW / "174.mat", 174)
assert len(x174) == 63_788 and rpm174 is None and "X173_DE_time" in note174
assert 174 not in [r["fid"] for r in cwru.records()] and len(cwru.records()) == 39

# protocol self-test
protocol.self_test()

# load and check
table, sig48 = cwru.load_all(RAW)
assert len(table) == 39 and all(row["ok"] for row in table), [row for row in table if not row["ok"]]
notes = {row["fid"]: row["note"] for row in table if row["note"]}
assert 99 in notes and "X098_DE_time" in notes[99], notes
assert 175 in notes and "X217_DE_time" in notes[175], notes
assert [row["rpm"] for row in table if row["fid"] == 217] == [None]
print("load_all: 39/39 ok (174 excluded); notes:", notes)

# decimation
t0 = time.time()
sig12 = {fid: cwru.decimate(x) for fid, x in sig48.items()}
assert all(abs(len(sig12[f]) - len(sig48[f]) / 4) <= 1 for f in sig12)
print(f"decimate: {time.time() - t0:.1f} s; fid 97 at 12 kHz = {len(sig12[97])} samples")

# folds, quantization, streams, sanity
meta = {r["fid"]: r for r in cwru.records()}
cls_idx = {c: i for i, c in enumerate(cwru.CLASSES)}
P = protocol.PROTOCOL
for f in range(3):
    part = cwru.fold_split(f)
    fs_ = cwru.fit_full_scale([sig12[i] for i in part["train"]], P["adc_quantile"], P["adc_margin"])
    codes = {i: cwru.quantize12(sig12[i], fs_) for i in sum(part.values(), [])}
    assert all(c.dtype == np.int16 and c.min() >= -2048 and c.max() <= 2047 for c in codes.values())

    def pool(fids):
        d = {}
        for i in fids:
            d.setdefault(meta[i]["cls"], []).append((i, codes[i]))
        return d

    test_eps = streams.build_streams(pool(part["test"]), P["episodes_test"],
                                     P["stream_seed_test"] + f, P["fs"],
                                     seg_s=tuple(P["seg_s"]), xfade_ms=P["xfade_ms"])
    val_eps = streams.build_streams(pool(part["val"]), P["episodes_val"],
                                    P["stream_seed_val"] + f, P["fs"],
                                    seg_s=tuple(P["seg_s"]), xfade_ms=P["xfade_ms"])
    # every joint is a real discontinuity and test pieces come from test files only
    for e in test_eps + val_eps:
        (r0, s0, n0), (r1, s1, n1), (r2, s2, n2), (r3, s3, n3) = e["sources"]
        for (ra, sa, na), (rb, sb, nb) in (((r0, s0, n0), (r1, s1, n1)), ((r2, s2, n2), (r3, s3, n3))):
            assert ra != rb or sb >= sa + na + 1 or sb + nb + 1 <= sa
    assert {s[0] for e in test_eps for s in e["sources"]} <= set(part["test"])
    assert {s[0] for e in val_eps for s in e["sources"]} <= set(part["val"])
    # piece lengths: at least 0.5 s, at most 4 s, and long pieces do occur in test streams
    plens = [n for e in test_eps + val_eps for (_, _, n) in e["sources"]]
    assert min(plens) >= P["fs"] // 2 and max(plens) <= 4 * P["fs"], (min(plens), max(plens))
    assert max(n for e in test_eps for (_, _, n) in e["sources"]) > 3 * P["fs"]
    # a piece never runs past the end of its recording
    for e in test_eps + val_eps:
        for (rid, s, n) in e["sources"]:
            assert 0 <= s and s + n <= len(codes[rid])
    path = RAW.parent / f"tmp_streams_{f}.npz"
    streams.save_streams(path, test_eps)
    back = streams.load_streams(path)
    assert all((a["x"] == b["x"]).all() and a["events"] == b["events"] and
               a["sources"] == b["sources"] and a["cluster"] == b["cluster"]
               for a, b in zip(test_eps, back))
    # labels switch exactly at the joints
    for e in back:
        for (t, kind, a, b) in e["events"]:
            assert e["y"][t - 1] == a and e["y"][t] == b
    mins = sum(len(e["x"]) for e in test_eps) / P["fs"] / 60

    # a perfect-but-slightly-late scorer: one-hot of the label delayed by 30 ms
    lag = int(0.03 * P["fs"])
    def scores_of(e, lag=lag):
        yl = np.concatenate([np.full(lag, e["y"][0]), e["y"][:-lag]])
        s = np.zeros((len(yl), 4))
        s[np.arange(len(yl)), yl] = 10
        return s + rng.normal(0, 1, s.shape)
    sc = [scores_of(e) for e in back]
    st = protocol.evaluate(sc, back, theta=3.0, k=32, n_classes=4)
    agg = protocol.aggregate(st)
    assert agg["miss_rate"] == 0 and agg["false_alarms"] == 0
    assert 0.03 <= agg["median_delay_s"] <= 0.03 + 40 / P["fs"], agg
    # a scorer that alarms at every joint: the control splices must catch it
    def splice_detector(e):
        s = np.zeros((len(e["y"]), 4))
        s[:, 0] = 10
        for (t, kind, a, b) in e["events"]:
            s[t:t + 600] = 0
            s[t:t + 600, 3] = 10
            if kind == "onset":
                s[t + 600:, :] = 0
                s[t + 600:, b] = 10
            else:
                s[t + 600:, :] = 0
                s[t + 600:, a] = 10
        return s
    agg2 = protocol.aggregate(protocol.evaluate([splice_detector(e) for e in back], back, 3.0, 32, 4))
    assert agg2["ctrl_false_alarms"] == 2 * len(back) - sum(e["fault"] == "OR" for e in back), agg2
    cb = protocol.cluster_bootstrap(st, [e["cluster"] for e in back], n_boot=300)
    rows = protocol.sweep(sc, back, protocol.theta_grid(np.concatenate(
        [protocol.margins(s) for s in sc[:5]])), 32, 4)
    op = protocol.select_operating_point(rows)
    res = sanity.run_fold(codes, part, {i: cls_idx[meta[i]["cls"]] for i in codes})
    print(f"fold {f}: full scale {fs_:.3f} | test streams {mins:.1f} min | oracle-lag F1 "
          f"{agg['macro_f1']:.3f}, delay {agg['median_delay_s']*1e3:.1f} ms | "
          f"splice-detector ctrl FA {agg2['ctrl_false_alarms']} | clusters {cb['n_clusters']} | "
          f"op theta {op['theta']:.2f} | sanity RF F1 {res['macro_f1']}")
print("LOCAL TEST: ALL CHECKS PASS")
