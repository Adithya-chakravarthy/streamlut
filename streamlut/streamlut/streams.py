"""Evaluation streams with real and control splices (frozen in Week 1).

Each episode is four pieces joined by a short raised-cosine crossfade:

    N_a | N_b             | F_c           | F_d
        ^ control splice  ^ fault onset   ^ control splice (same fault class)

A control splice joins two pieces of the same class taken from different recordings
or, when the class has only one recording, from non-adjacent parts of it. A model
that reacts to the splice itself instead of to the fault raises false alarms there.

Events are tuples (t, kind, from_class, to_class) with t = sample index of the
joint's midpoint, kind in {"control", "onset"} and classes as integer indices.
"""
from __future__ import annotations

import numpy as np

from .cwru import CLASSES

CLS_IDX = {c: i for i, c in enumerate(CLASSES)}
KIND = {"control": 0, "onset": 1}


def raised_cosine(n):
    t = (np.arange(n) + 0.5) / n
    return 0.5 - 0.5 * np.cos(np.pi * t)      # rises from ~0 to ~1


def splice(pieces, xfade):
    """Join pieces with an overlap of `xfade` samples. Returns (x, midpoints of the joints)."""
    w = raised_cosine(xfade)
    out = np.asarray(pieces[0], np.float64)
    joints = []
    for p in pieces[1:]:
        p = np.asarray(p, np.float64)
        start = len(out) - xfade
        mixed = out[start:] * (1.0 - w) + p[:xfade] * w
        joints.append(start + xfade // 2)
        out = np.concatenate([out[:start], mixed, p[xfade:]])
    return out, joints


def _uniform_from(rng, intervals):
    """Uniform integer from a union of closed intervals [a, b]; None if all are empty."""
    merged = []
    for a, b in sorted((a, b) for a, b in intervals if b >= a):
        if merged and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    sizes = [b - a + 1 for a, b in merged]
    if not sizes:
        return None
    u = int(rng.integers(sum(sizes)))
    for (a, b), size in zip(merged, sizes):
        if u < size:
            return a + u
        u -= size
    return None


def _pick(rng, recs, want, prev=None, want_next=0, fs=12_000):
    """Choose (rec_id, start, length) for one piece from recs = [(rec_id, signal), ...].
    want      = requested length in samples, capped by the recording that is chosen.
    prev      = (rec_id, start, n) of the previous piece of the same class (control splice).
    want_next = requested length of the following control piece: a class with a single
                recording must keep room for it next to this piece.
    With a single recording both pieces of a pair come from it, so each is capped at
    half of it, minus a quarter-second gap."""
    min_n, gap_min = fs // 2, fs // 4
    if prev is not None and len(recs) > 1:
        others = [r for r in recs if r[0] != prev[0]]
        rid, sig = others[int(rng.integers(len(others)))]
        n = min(want, len(sig))
        if n < min_n:
            raise ValueError(f"recording {rid} is too short")
        return rid, int(rng.integers(0, len(sig) - n + 1)), n
    rid, sig = recs[int(rng.integers(len(recs)))]
    L = len(sig)
    single = len(recs) == 1
    half = (L - gap_min - 1) // 2
    if single and half < min_n:
        raise ValueError(f"recording {rid} is too short for two non-adjacent pieces")
    if prev is None:
        if single and want_next > 0:
            n = min(want, half)
            reserve = min(want_next, half) + gap_min
            return rid, _uniform_from(rng, [(0, L - n - reserve), (reserve, L - n)]), n
        n = min(want, L)
        if n < min_n:
            raise ValueError(f"recording {rid} is too short")
        return rid, int(rng.integers(0, L - n + 1)), n
    # second piece of a pair from the same (only) recording: keep it non-adjacent
    n = min(want, half)
    _, ps, pn = prev
    for gap in (fs, gap_min, 1):           # gap >= 1 keeps the joint a real discontinuity
        s = _uniform_from(rng, [(0, ps - gap - n), (ps + pn + gap, L - n)])
        if s is not None:
            return rid, s, n
    raise ValueError(f"recording {rid} is too short for two non-adjacent pieces")


def make_episode(rng, pool, fault, fs, seg_s=(2.0, 4.0), xfade_ms=10.0):
    """pool: {class name: [(rec_id, int16 codes), ...]}; fault: 'IR', 'B' or 'OR'.
    Piece lengths are drawn from seg_s and capped by the recording each piece comes from."""
    xfade = max(2, int(round(xfade_ms * 1e-3 * fs)))
    order = ("N", "N", fault, fault)
    wants = [int(rng.uniform(*seg_s) * fs) for _ in order]
    pieces, sources = [], []
    for j, cls in enumerate(order):
        prev = sources[j - 1] if j in (1, 3) else None
        want_next = wants[j + 1] if j in (0, 2) else 0
        rid, s, n = _pick(rng, pool[cls], wants[j], prev=prev, want_next=want_next, fs=fs)
        sig = dict(pool[cls])[rid]
        pieces.append(sig[s:s + n])
        sources.append((rid, s, n))
    x, joints = splice(pieces, xfade)
    y = np.empty(len(x), np.int8)
    bounds = [0] + joints + [len(x)]
    for j, cls in enumerate(order):
        y[bounds[j]:bounds[j + 1]] = CLS_IDX[cls]
    n_, f_ = CLS_IDX["N"], CLS_IDX[fault]
    events = [(joints[0], "control", n_, n_),
              (joints[1], "onset", n_, f_),
              (joints[2], "control", f_, f_)]
    x = np.clip(np.round(x), -2048, 2047).astype(np.int16)
    return dict(x=x, y=y, events=events, fault=fault, sources=sources,
                cluster=sources[2][0])


def build_streams(pool, n_episodes, seed, fs, faults=("IR", "B", "OR"), **kw):
    """n_episodes episodes, cycling through the fault classes; fixed seed."""
    rng = np.random.default_rng(seed)
    return [make_episode(rng, pool, faults[i % len(faults)], fs, **kw)
            for i in range(n_episodes)]


def save_streams(path, episodes, classes=None):
    """classes: class names in index order (default: CWRU's)."""
    cls_idx = CLS_IDX if classes is None else {c: i for i, c in enumerate(classes)}
    lens = np.array([len(e["x"]) for e in episodes], np.int64)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    ev = np.array([(i, t, KIND[k], a, b) for i, e in enumerate(episodes)
                   for (t, k, a, b) in e["events"]], np.int64)
    src = np.array([(i, j, rid, s, n) for i, e in enumerate(episodes)
                    for j, (rid, s, n) in enumerate(e["sources"])], np.int64)
    extra = {}
    if all("cond" in e for e in episodes):
        extra["cond"] = np.array([e["cond"] for e in episodes], np.int64)
    np.savez_compressed(path,
                        x=np.concatenate([e["x"] for e in episodes]),
                        y=np.concatenate([e["y"] for e in episodes]),
                        starts=starts, lens=lens, events=ev, sources=src,
                        fault=np.array([cls_idx[e["fault"]] for e in episodes]),
                        cluster=np.array([e["cluster"] for e in episodes], np.int64), **extra)


def load_streams(path, classes=None):
    names = ({v: k for k, v in CLS_IDX.items()} if classes is None
             else {i: c for i, c in enumerate(classes)})
    kinds = {v: k for k, v in KIND.items()}
    with np.load(path) as d:        # read every array once: d[key] decompresses it again
        arr = {k: d[k] for k in d.files}
    x, y, ev, src = arr["x"], arr["y"], arr["events"], arr["sources"]
    eps = []
    for i, (s, n) in enumerate(zip(arr["starts"], arr["lens"])):
        events = [(int(t), kinds[int(k)], int(a), int(b)) for (j, t, k, a, b) in ev if j == i]
        sources = [(int(r), int(st), int(nn)) for (j, _, r, st, nn) in src if j == i]
        eps.append(dict(x=x[s:s + n], y=y[s:s + n], events=events,
                        fault=names[int(arr["fault"][i])], sources=sources,
                        cluster=int(arr["cluster"][i])))
        if "cond" in arr:
            eps[-1]["cond"] = int(arr["cond"][i])
    return eps
