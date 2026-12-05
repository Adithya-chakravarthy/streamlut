"""Decision protocol for every model, frozen in Week 1 before any model is trained.

commit()           A class is committed once it leads the runner-up by >= theta for
                   k consecutive samples; it stays committed until another class does
                   the same. Applied identically to popcounts (StreamLUT, DWN) and to
                   integer logits (CNN).
episode_metrics()  Detection delay after the fault onset; false alarms = entries into a
                   wrong class where the right answer does not change (this includes
                   both control splices); per-sample confusion outside guard bands.
aggregate()        Pooled macro-F1 (from the summed confusion), delays, false alarms/h.
cluster_bootstrap  95 % CIs by resampling whole clusters (recordings/bearings/records),
                   recomputing macro-F1 from the pooled confusion in every resample.
sweep(), select_operating_point()
                   The delay / false-alarm / F1 curve over theta, and the frozen rule
                   that picks one operating point on validation streams.

v1.2 (before any model was scored): adds the secondary fault-vs-normal delay, and changes
the fallback of select_operating_point(). v1.1 took the fewest false alarms first, which
can pick a setting that never commits (no alarm, every onset missed).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

PROTOCOL = {
    "version": "pilot-v1.2, frozen 2026-12-04 (v1.1 + fault-vs-normal detection delay; operating-point fallback = best validation macro-F1)",
    "fs": 12000,
    "adc_quantile": 99.99,
    "adc_margin": 1.5,
    "xfade_ms": 10.0,
    "seg_s": [2.0, 4.0],
    "episodes_test": 60,
    "episodes_val": 30,
    "stream_seed_test": 1001,
    "stream_seed_val": 2002,
    "warmup_s": 1.0,
    "guard_before_s": 0.05,
    "guard_after_s": 0.5,
    "hold_s": 0.5,
    "ctrl_window_s": 2.0,
    "k_grid": [1, 8, 32, 128],
    "theta_quantiles": [0, 50, 75, 90, 95, 98, 99, 99.5, 99.9],
    "n_boot": 1999,
}


def protocol_hash(P=PROTOCOL):
    return hashlib.sha256(json.dumps(P, sort_keys=True).encode()).hexdigest()[:12]


def margins(scores):
    """Lead of the top class over the runner-up, per sample."""
    s = np.asarray(scores, np.float64)
    part = np.partition(s, -2, axis=1)
    return part[:, -1] - part[:, -2]


def commit(scores, theta, k):
    """Committed class per sample (-1 before the first commitment)."""
    s = np.asarray(scores, np.float64)
    T = s.shape[0]
    lead = np.argmax(s, axis=1)
    q = margins(s) >= theta
    same = np.zeros(T, bool)
    same[1:] = q[1:] & q[:-1] & (lead[1:] == lead[:-1])
    start = q & ~same
    idx = np.arange(T)
    last_start = np.maximum.accumulate(np.where(start, idx, -1))
    streak = np.where(q, idx - last_start + 1, 0)
    last_hit = np.maximum.accumulate(np.where(streak >= k, idx, -1))
    return np.where(last_hit >= 0, lead[np.maximum(last_hit, 0)], -1)


def confusion(y, p, n_classes):
    """Rows = true class, columns = predicted class plus a last column for 'no decision'."""
    C = n_classes
    p2 = np.where(np.asarray(p) < 0, C, p).astype(np.int64)
    flat = np.asarray(y).astype(np.int64) * (C + 1) + p2
    return np.bincount(flat, minlength=C * (C + 1)).reshape(C, C + 1)


def macro_f1(cm):
    """Macro-F1 over the true classes present; 'no decision' counts as an error."""
    C = cm.shape[0]
    tp = np.diag(cm[:, :C]).astype(np.float64)
    fp = cm[:, :C].sum(0) - tp
    fn = cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    present = cm.sum(1) > 0
    return float(f1[present].mean()) if present.any() else float("nan")


def episode_metrics(c, y, events, n_classes, P=PROTOCOL, normal=0):
    """Metrics of one episode. c: committed decisions, y: labels, events: (t, kind, a, b)."""
    fs = P["fs"]
    c, y = np.asarray(c), np.asarray(y)
    T = len(c)
    idx = np.arange(T)
    w = int(P["warmup_s"] * fs)
    gb, ga = int(P["guard_before_s"] * fs), int(P["guard_after_s"] * fs)
    hold = int(P["hold_s"] * fs)
    cw = int(P["ctrl_window_s"] * fs)
    onsets = [e for e in events if e[1] == "onset"]
    if len(onsets) != 1:
        raise ValueError("an episode needs exactly one onset event")
    t_on, F = onsets[0][0], onsets[0][3]
    if not w < t_on < T:
        raise ValueError("warm-up must end before the onset")

    # detection delay: first time after the onset that F is committed and stays committed
    # for hold_s (or until the episode ends)
    correct = c == F
    next_bad = np.minimum.accumulate(np.where(~correct, idx, T)[::-1])[::-1]
    ok = correct & (next_bad - idx >= np.minimum(hold, T - idx))
    hits = np.flatnonzero(ok[t_on:])
    delay = hits[0] / fs if len(hits) else float("nan")

    # false alarms: entries into a wrong class where the answer does not change
    entered = np.zeros(T, bool)
    entered[1:] = (c[1:] != c[:-1]) & (c[1:] >= 0)
    pre = (idx > w) & (idx < t_on)               # normal part, incl. the N->N control splice
    post = idx >= t_on + ga                      # fault part, incl. the F->F control splice
    wrong_pre = entered & pre & (c != normal)
    wrong_post = entered & post & (c != F)
    start_wrong = int(c[w] >= 0 and c[w] != normal)   # already wrong when scoring starts
    fa = int(wrong_pre.sum() + wrong_post.sum() + start_wrong)
    stable = (t_on - w) + max(0, T - (t_on + ga))
    ctrl_fa = 0
    for (t, kind, a, b) in events:
        if kind == "control":
            win = (idx >= t) & (idx < t + cw)
            ctrl_fa += int((win & (wrong_pre | wrong_post)).sum())

    # per-sample confusion outside the warm-up and the guard bands around every joint
    mask = idx >= w
    for (t, kind, a, b) in events:
        mask &= ~((idx >= t - gb) & (idx < t + ga))
    cm = confusion(y[mask], c[mask], n_classes)

    # secondary (v1.2): fault-vs-normal detection = any fault class committed after the
    # onset and kept (the fault class may change) for hold_s; false alarms before the
    # onset are the same entries into a fault class as wrong_pre above
    fault_on = (c >= 0) & (c != normal)
    next_off = np.minimum.accumulate(np.where(~fault_on, idx, T)[::-1])[::-1]
    ok_any = fault_on & (next_off - idx >= np.minimum(hold, T - idx))
    hits_any = np.flatnonzero(ok_any[t_on:])
    any_delay = hits_any[0] / fs if len(hits_any) else float("nan")
    return dict(delay_s=delay, detected=bool(len(hits)), fa=fa, ctrl_fa=ctrl_fa,
                stable_s=stable / fs, cm=cm,
                any_delay_s=any_delay, any_detected=bool(len(hits_any)),
                fa_pre=int(wrong_pre.sum() + start_wrong), pre_s=(t_on - w) / fs)


def _nan_to_inf(v):
    return float("inf") if v != v else v


def _nan_to_minus_inf(v):
    return float("-inf") if v != v else v


def aggregate(stats):
    cm = sum(s["cm"] for s in stats)
    d = np.array([s["delay_s"] for s in stats], np.float64)
    det = ~np.isnan(d)
    hours = sum(s["stable_s"] for s in stats) / 3600.0
    fa = sum(s["fa"] for s in stats)
    da = np.array([s["any_delay_s"] for s in stats], np.float64)
    deta = ~np.isnan(da)
    pre_h = sum(s["pre_s"] for s in stats) / 3600.0
    fa_pre = sum(s["fa_pre"] for s in stats)
    return dict(
        macro_f1=macro_f1(cm),
        median_delay_s=float(np.median(d[det])) if det.any() else float("nan"),
        p90_delay_s=float(np.percentile(d[det], 90)) if det.any() else float("nan"),
        miss_rate=float(1.0 - det.mean()),
        fa_per_h=float(fa / hours) if hours > 0 else float("nan"),
        false_alarms=int(fa),
        ctrl_false_alarms=int(sum(s["ctrl_fa"] for s in stats)),
        any_median_delay_s=float(np.median(da[deta])) if deta.any() else float("nan"),
        any_p90_delay_s=float(np.percentile(da[deta], 90)) if deta.any() else float("nan"),
        any_miss_rate=float(1.0 - deta.mean()),
        fa_pre_per_h=float(fa_pre / pre_h) if pre_h > 0 else float("nan"),
        n_episodes=len(stats))


def cluster_bootstrap(stats, clusters, stats_b=None, n_boot=None, seed=0, P=PROTOCOL):
    """95 % CIs from resampling clusters with replacement. With stats_b (another model on
    the same episodes, same order) the CIs are for the paired difference a - b."""
    n_boot = n_boot or P["n_boot"]
    rng = np.random.default_rng(seed)
    clusters = np.asarray(clusters)
    ids = np.unique(clusters)
    groups = [np.flatnonzero(clusters == g) for g in ids]
    keys = ("macro_f1", "median_delay_s", "fa_per_h", "miss_rate",
            "any_median_delay_s", "any_miss_rate")
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        sel = np.concatenate([groups[i] for i in rng.integers(len(ids), size=len(ids))])
        a = aggregate([stats[i] for i in sel])
        b = aggregate([stats_b[i] for i in sel]) if stats_b is not None else None
        for k in keys:
            draws[k].append(a[k] - b[k] if b is not None else a[k])
    out = {"n_clusters": int(len(ids)), "n_boot": int(n_boot)}
    for k in keys:
        v = np.array(draws[k], np.float64)
        v = v[~np.isnan(v)]
        out[k] = ((float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
                  if len(v) else (float("nan"), float("nan")))
    return out


def theta_grid(margin_values, P=PROTOCOL):
    """Thresholds at fixed quantiles of a model's own margins on validation streams,
    so every model is swept over a comparable range."""
    mv = np.asarray(margin_values, np.float64)
    return sorted({float(np.percentile(mv, q)) for q in P["theta_quantiles"]})


def evaluate(scores_list, episodes, theta, k, n_classes, P=PROTOCOL):
    return [episode_metrics(commit(s, theta, k), e["y"], e["events"], n_classes, P)
            for s, e in zip(scores_list, episodes)]


def sweep(scores_list, episodes, thetas, k, n_classes, P=PROTOCOL):
    return [{"theta": float(th), "k": int(k),
             **aggregate(evaluate(scores_list, episodes, th, k, n_classes, P))}
            for th in thetas]


def select_operating_point(rows):
    """Frozen rule, applied on validation streams only: among settings with no missed
    onset and no false alarm, take the lowest median delay; if there is none, take the
    highest macro-F1, then the fewest false alarms per hour, then the lowest miss rate,
    then the lowest delay."""
    clean = [r for r in rows if r["miss_rate"] == 0 and r["false_alarms"] == 0]
    if clean:
        return min(clean, key=lambda r: _nan_to_inf(r["median_delay_s"]))
    return min(rows, key=lambda r: (-_nan_to_minus_inf(r["macro_f1"]), _nan_to_inf(r["fa_per_h"]),
                                    r["miss_rate"], _nan_to_inf(r["median_delay_s"])))


def self_test(verbose=True):
    """Checks the protocol on hand-made cases with known answers."""
    P = PROTOCOL
    fs = P["fs"]
    # 1. commit timing: class 0 leads from 0, class 2 from 150; theta 3, k 10
    s = np.zeros((300, 3))
    s[:150, 0] = 5
    s[150:, 2] = 5
    c = commit(s, 3, 10)
    assert (c[:9] == -1).all() and (c[9:159] == 0).all() and (c[159:] == 2).all()
    # 2. a margin below theta never commits
    assert (commit(s, 6, 1) == -1).all()
    # 3. theta 0 and k 1 is plain argmax
    rng = np.random.default_rng(0)
    r = rng.normal(size=(500, 4))
    assert (commit(r, 0, 1) == r.argmax(1)).all()
    # 4. episode: N->N control at 1.5 s, onset (N->2) at 2.5 s, 2->2 control at 3.75 s
    T, t1, t_on, t3 = 60000, 18000, 30000, 45000
    y = np.zeros(T, np.int8)
    y[t_on:] = 2
    ev = [(t1, "control", 0, 0), (t_on, "onset", 0, 2), (t3, "control", 2, 2)]
    c = np.zeros(T, np.int64)
    c[t_on + 59:] = 2
    m = episode_metrics(c, y, ev, 4, P)
    assert abs(m["delay_s"] - 59 / fs) < 1e-12 and m["fa"] == 0 and m["ctrl_fa"] == 0
    # 5. a blip to class 1 after the N->N splice and a blip to class 3 after the 2->2 splice
    c2 = c.copy()
    c2[20000:20100] = 1
    c2[50000:50010] = 3
    m2 = episode_metrics(c2, y, ev, 4, P)
    assert m2["fa"] == 2 and m2["ctrl_fa"] == 2 and abs(m2["delay_s"] - 59 / fs) < 1e-12
    # 6. a model that never detects: missed, no false alarm
    m3 = episode_metrics(np.zeros(T, np.int64), y, ev, 4, P)
    assert not m3["detected"] and m3["fa"] == 0
    # 7. a wrong class committed during warm-up counts once
    c4 = c.copy()
    c4[:t1] = 3
    m4 = episode_metrics(c4, y, ev, 4, P)
    assert m4["fa"] == 1
    # 8. macro-F1 matches the textbook definition on random labels
    yt = rng.integers(0, 4, 5000)
    yp = np.where(rng.random(5000) < 0.7, yt, rng.integers(0, 4, 5000))
    cm = confusion(yt, yp, 4)
    ref = np.mean([2 * np.sum((yt == j) & (yp == j)) /
                   (np.sum(yt == j) + np.sum(yp == j)) for j in range(4)])
    assert abs(macro_f1(cm) - ref) < 1e-12
    # 9. 'no decision' is an error for recall but adds no false positive
    cm2 = confusion(np.array([0, 0, 1, 1]), np.array([0, -1, 1, 1]), 2)
    assert cm2.tolist() == [[1, 0, 1], [0, 2, 0]]
    # 10. paired bootstrap of a model against itself gives a zero-width CI at 0
    st = [m, m2, m3, m4] * 3
    cb = cluster_bootstrap(st, [0, 1, 2, 3] * 3, stats_b=st, n_boot=200)
    assert cb["macro_f1"] == (0.0, 0.0)
    # 11. the operating-point rule prefers a clean setting over a faster noisy one
    rows = [dict(miss_rate=0.0, false_alarms=0, fa_per_h=0.0, median_delay_s=0.30),
            dict(miss_rate=0.0, false_alarms=3, fa_per_h=9.0, median_delay_s=0.05),
            dict(miss_rate=0.0, false_alarms=0, fa_per_h=0.0, median_delay_s=0.20)]
    assert select_operating_point(rows)["median_delay_s"] == 0.20
    # 12. fault-vs-normal: the right fault class gives the same delay; no detection stays missed
    assert abs(m["any_delay_s"] - 59 / fs) < 1e-12 and m["any_detected"]
    assert not m3["any_detected"] and m2["fa_pre"] == 1 and m4["fa_pre"] == 1
    # 13. the wrong fault class: missed for the primary metric, detected as "a fault"
    c5 = np.zeros(T, np.int64)
    c5[t_on + 100:] = 3
    m5 = episode_metrics(c5, y, ev, 4, P)
    assert not m5["detected"] and m5["any_detected"] and abs(m5["any_delay_s"] - 100 / fs) < 1e-12
    agg = aggregate([m, m5])
    assert agg["miss_rate"] == 0.5 and agg["any_miss_rate"] == 0.0
    # 14. no clean setting: a setting that never commits (no alarm, all missed) loses to an
    #     active one with a higher macro-F1
    rows = [dict(miss_rate=1.0, false_alarms=0, fa_per_h=0.0, median_delay_s=float("nan"),
                 macro_f1=0.0),
            dict(miss_rate=0.1, false_alarms=4, fa_per_h=12.0, median_delay_s=0.20, macro_f1=0.71),
            dict(miss_rate=0.0, false_alarms=9, fa_per_h=30.0, median_delay_s=0.05, macro_f1=0.64)]
    assert select_operating_point(rows)["macro_f1"] == 0.71
    if verbose:
        print(f"protocol self-test: 14/14 checks PASS (protocol {protocol_hash()})")
    return True
