"""Week 2 pilot (G0): everything that needs no GPU, tested on a CPU.

Receptive field and tap sets, thermometer thresholds on integer ADC codes, fixed LUT
wiring, the class-balanced crop sampler, the chunk plan for streaming inference, a NumPy
reference of the temporal pool, the pilot cost model, and the evaluation of one run
(validation sweep -> operating point -> test metrics, CIs and curve).

Cost model (pilot estimate; the Verilog generator in a later week makes it exact):
  - one LUT6 per DWN node, plus about one LUT per bit of the final layer for the popcount head;
  - delays of 1-2 samples come from flip-flops; longer delays from one SRLC32E cascade per
    source bit that covers its longest tap (32 steps per SRL, one addressable tap per SRL,
    so a second tap inside an already-tapped 32-step segment costs one more SRL);
  - lut_eq = LUT nodes + head + SRL LUTs. BRAM is not used in this estimate; designs over the
    6,400-SRL limit of the XC7A35T are flagged.
"""
from __future__ import annotations

import json
import math

import numpy as np

DILATIONS = (1, 4, 16, 64, 256)    # kernel 3 per layer -> taps {0, d, 2d}
N_CLASSES = 4
LUT_INPUTS = 6
SRL_CAP = 6400                     # 1,600 SLICEMs x 4 LUTs on the XC7A35T

SIZES = {
    "A'": {"S": dict(w1=800, w2=400), "M": dict(w1=1600, w2=800)},
    "C": {"S": dict(widths=(128, 128, 64, 32, 32), head=400),
          "M": dict(widths=(256, 256, 128, 64, 64), head=800)},
    "E": {"S": dict(channels=16), "M": dict(channels=32)},
}
TRAIN = dict(steps=2000, per_class=16, out_len=256, lr_dwn=1e-2, lr_cnn=3e-3,
             milestones=(0.6, 0.85), n_bits=32, seed=0)

# Paderborn (3 classes): the same networks; GroupSum widths are multiples of 3. A (windowed
# DWN) has A''s LUT widths. W4 trains every model for 4,000 steps (A' underfit at 2,000).
SIZES_PU = {
    "A'": {"S": dict(w1=800, w2=402), "M": dict(w1=1600, w2=804)},
    "A": {"S": dict(w1=800, w2=402), "M": dict(w1=1600, w2=804)},
    "C": {"S": dict(widths=(128, 128, 64, 32, 32), head=402),
          "M": dict(widths=(256, 256, 128, 64, 64), head=804)},
    "E": {"S": dict(channels=16), "M": dict(channels=32)},
}
TRAIN_PU = dict(TRAIN, steps=4000, n_classes=3, hop=341)
# W5b (5 Dec): flat models trained like A (windows at the hop) but streamed per sample (F), and the
# deeper-tap ablation: learned candidates at every layer (D) and fixed random taps (Cr = C').
SIZES_PU.update({"F": dict(SIZES_PU["A"]), "D": dict(SIZES_PU["C"]), "Cr": dict(SIZES_PU["C"])})
W5B_K = (36, 96, 192)                    # fixed candidate-delay sets (36 = the W4 A' set)
W5B_LAMBDA = (0.01, 0.04, 0.16, 0.64)    # marginal SRL-cost decay of the mapping scores   # hop = 683 // 2 (21 ms at 16 kHz)


def receptive_field(dilations=DILATIONS):
    return 1 + 2 * sum(dilations)


def delays_a(R):
    """Candidate input delays for A': dense at short lags, sparser further back; always 0 and R-1."""
    base = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96,
            112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640)
    return tuple(sorted({d for d in base if d < R - 1} | {R - 1}))


def log_delays(K, R):
    """K candidate delays from 0 to R-1, log-spaced (dense at short lags), all distinct."""
    if K >= R:
        return tuple(range(R))
    num = K
    while True:
        d = sorted({int(round(v)) - 1 for v in np.geomspace(1, R, num)})
        if len(d) >= K:
            break
        num += 1
    if len(d) > K:                                  # keep 0 and R-1, thin the inside evenly
        inner = d[1:-1]
        keep = np.round(np.linspace(0, len(inner) - 1, K - 2)).astype(int)
        d = [d[0]] + [inner[i] for i in keep] + [d[-1]]
    return tuple(d)


def d_candidates(d):
    """D (learned taps at every layer): 9 candidate delays 0, d/4, ..., 2d at a layer of
    dilation d (C uses 0, d, 2d)."""
    return tuple(sorted({int(round(j * d / 4)) for j in range(9)}))


def random_taps(d, rng):
    """C' (fixed random taps): 0 and two distinct random delays in 1..2d (C: 0, d, 2d)."""
    r = sorted(rng.choice(np.arange(1, 2 * d + 1), size=2, replace=False).tolist())
    return (0, int(r[0]), int(r[1]))


def marginal_tap_costs(used, delays):
    """SRL LUTs added by each unused tap and saved by dropping each used tap, per (delay, source
    bit), with the corrected chain_cost. used: bool (len(delays), n_src). Returns (add, saving),
    both (len(delays), n_src); add is 0 for used taps and saving is 0 for unused ones."""
    used = np.asarray(used, bool)
    ds = [int(d) for d in delays]
    add = np.zeros(used.shape, np.float32)
    save = np.zeros(used.shape, np.float32)
    for c in range(used.shape[1]):
        taps = {ds[k] for k in np.flatnonzero(used[:, c])}
        base = chain_cost(taps)[1]
        for k, d in enumerate(ds):
            if d <= 2:                              # flip-flops, no SRL
                continue
            if used[k, c]:
                if sum(1 for k2 in np.flatnonzero(used[:, c]) if ds[k2] == d) == 1:
                    save[k, c] = base - chain_cost(taps - {d})[1]
            elif d not in taps:
                add[k, c] = chain_cost(taps | {d})[1] - base
    return add, save


def marginal_tap_costs_fast(used, delays):
    """marginal_tap_costs, vectorised per source bit (the same numbers; checked in the self-test)."""
    used = np.asarray(used, bool)
    d = np.asarray([int(x) for x in delays], np.int64)
    add = np.zeros(used.shape, np.float32)
    save = np.zeros(used.shape, np.float32)
    long_ = d > 2
    mid = long_ & (d % 32 != 0)
    seg = np.where(mid, (d - 1) // 32, -1)
    nseg_of = -(-d // 32)                                     # ceil(d / 32)
    for c in range(used.shape[1]):
        u = used[:, c]
        tl = np.unique(d[u & long_])                          # distinct long taps
        mx = int(tl.max()) if len(tl) else 0
        nseg = -(-mx // 32)
        mids = np.unique(d[u & mid])
        n_s = np.bincount((mids - 1) // 32, minlength=max(nseg, 1) + 32)
        # adding an unused long tap d
        cand = (~u) & long_ & ~np.isin(d, tl)
        seg_add = np.maximum(nseg_of - nseg, 0)
        extra = np.where(mid, (n_s[np.clip(seg, 0, None)] >= 1) & (seg < nseg), False)
        add[:, c] = np.where(cand, seg_add + extra, 0)
        # dropping a used long tap d (only if no other candidate maps to the same delay)
        cnt = np.array([np.count_nonzero(u & (d == x)) for x in d]) if len(tl) else np.zeros(len(d), int)
        rest_max = np.array([int(tl[tl != x].max()) if np.any(tl != x) else 0 for x in d]) if len(tl) else np.zeros(len(d), int)
        seg_save = np.where(d == mx, nseg - (-(-rest_max // 32)), 0)
        extra_s = np.where(mid, n_s[np.clip(seg, 0, None)] >= 2, False)
        save[:, c] = np.where(u & long_ & (cnt == 1), seg_save + extra_s, 0)
    return add, save


# Paderborn's 6203 bearing: 8 balls, ball 6.75 mm, pitch circle about 28.5 mm, contact angle 0.
# Characteristic periods in samples at 16 kHz (BPFO = 4 (1 - d/D) f_r, BPFI = 4 (1 + d/D) f_r).
def fault_periods(fs=16000, n_balls=8, ball=6.75, pitch=28.5, rpms=(1500, 900)):
    r = ball / pitch
    out = {}
    for rpm in rpms:
        fr = rpm / 60.0
        out[f"BPFO@{rpm}"] = fs / (n_balls / 2 * (1 - r) * fr)
        out[f"BPFI@{rpm}"] = fs / (n_balls / 2 * (1 + r) * fr)
    return out


def _period_centers(R, fs=16000, scale=1.0, k_max=7):
    return sorted({k * p * scale for p in fault_periods(fs).values() for k in range(1, k_max + 1)
                   if k * p * scale <= R - 1})


def _in_windows(d, centers, tol):
    d = np.asarray(d, np.float64)
    c = np.asarray(centers, np.float64)
    return (np.abs(d[:, None] - c[None, :]) <= tol * c[None, :]).any(1) if len(c) else np.zeros(len(d), bool)


def _poisson_binomial_sf(k, probs):
    """P(X >= k) for X a sum of independent Bernoulli(probs) (exact, by dynamic programming)."""
    dist = np.zeros(len(probs) + 1)
    dist[0] = 1.0
    for q in probs:
        dist[1:] = dist[1:] * (1 - q) + dist[:-1] * q
        dist[0] *= (1 - q)
    return float(dist[int(k):].sum())


def period_alignment(delays, R, tol=0.03, fs=16000, local=0.2):
    """Pre-registered W5d test (Q3): are learned delays closer to the bearing's fault periods
    than chance? hits = distinct delays (> 0) within +-tol of a multiple of a fault period
    (BPFO/BPFI at 1,500 and 900 rpm, up to R-1). Two nulls:
      uniform - each delay is uniform on 1..R-1 (binomial);
      local   - each delay d is uniform on its own neighbourhood d(1 +- local) (Poisson-binomial).
    The local null keeps the scale of the learned delays (models and TapDecay prefer some
    ranges; long delays fall in a window more often), so only the fine alignment is tested.
    The pre-registered p-value is p_local."""
    from scipy.stats import binom
    centers = _period_centers(R, fs)
    ds = sorted({int(d) for d in delays if int(d) > 0})
    allv = np.arange(1, R)
    inside_all = _in_windows(allv, centers, tol)
    hits = int(_in_windows(ds, centers, tol).sum()) if ds else 0
    p0 = float(inside_all.mean())
    q = []
    for d in ds:
        lo, hi = max(1, int(np.floor(d * (1 - local)))), min(R - 1, int(np.ceil(d * (1 + local))))
        q.append(float(inside_all[lo - 1:hi].mean()))
    return dict(n=len(ds), hits=hits, share=hits / max(len(ds), 1), expected=p0,
                p=float(binom.sf(hits - 1, len(ds), p0)) if ds else float("nan"),
                expected_local=float(np.mean(q)) if q else float("nan"),
                p_local=_poisson_binomial_sf(hits, q) if ds else float("nan"),
                probs_local=q, delays=ds, centers=[round(c, 1) for c in centers])


def period_alignment_pooled(delay_sets, R, tol=0.03, fs=16000, local=0.2):
    """period_alignment over several models (one delay set per fold), pooled: hits and n are
    summed and the nulls combine every delay's probability."""
    from scipy.stats import binom
    parts = [period_alignment(ds, R, tol, fs, local) for ds in delay_sets]
    n, hits = sum(x["n"] for x in parts), sum(x["hits"] for x in parts)
    q = [v for x in parts for v in x["probs_local"]]
    p0 = parts[0]["expected"] if parts else float("nan")
    return dict(n=n, hits=hits, share=hits / max(n, 1), expected=p0,
                p=float(binom.sf(hits - 1, n, p0)) if n else float("nan"),
                expected_local=float(np.mean(q)) if q else float("nan"),
                p_local=_poisson_binomial_sf(hits, q) if n else float("nan"),
                per_set=[{k: v for k, v in x.items() if k not in ("probs_local", "centers")} for x in parts])


def period_profile(delays, R, scales, tol=0.03, fs=16000):
    """Share of distinct delays (> 0) within +-tol of the fault-period multiples scaled by s,
    for every s in scales (a peak at s = 1 means the delays track the true periods)."""
    ds = sorted({int(d) for d in delays if int(d) > 0})
    return [float(_in_windows(ds, _period_centers(R, fs, s), tol).mean()) if ds else float("nan")
            for s in scales]


def group_tau(group_size):
    """GroupSum temperature: sqrt(group)/3, which is 1/0.3 for 100 LUTs per class (torch-dwn README)."""
    return math.sqrt(group_size) / 3.0


def thermometer_thresholds(train_codes, n_bits=32):
    """Distributive thresholds on integer ADC codes: equal-count bins of the training data,
    at half-integers so that (code > t) is exact in hardware; strictly increasing."""
    x = np.concatenate([np.asarray(c).ravel() for c in train_codes]).astype(np.float64)
    q = np.quantile(x, np.arange(1, n_bits + 1) / (n_bits + 1))
    thr = np.floor(q) + 0.5
    for i in range(1, n_bits):
        if thr[i] <= thr[i - 1]:
            thr[i] = thr[i - 1] + 1.0
    return thr.astype(np.float32)


def balanced_mapping(in_size, out_size, n=LUT_INPUTS, rng=None):
    """Fixed LUT wiring like torch-dwn's 'random' mapping: concatenated random permutations of
    the inputs, so every input is used about equally. int32 array (out_size, n)."""
    rng = np.random.default_rng(rng)
    need = out_size * n
    reps = -(-need // in_size)
    flat = np.concatenate([rng.permutation(in_size) for _ in range(reps)])[:need]
    return flat.reshape(out_size, n).astype(np.int32)


class CropSampler:
    """Class-balanced random crops (int16 codes) from training recordings; label = class."""

    def __init__(self, recs_by_class, crop_len, per_class, seed=0, side_by_class=None):
        """side_by_class: optional per-recording bit (the speed), in the same order as the
        recordings; then batch() also returns it, one value per crop."""
        side = side_by_class or {c: [0] * len(rs) for c, rs in recs_by_class.items()}
        self.recs, self.side = {}, {}
        for c, rs in recs_by_class.items():
            keep = [i for i, r in enumerate(rs) if len(r) >= crop_len]
            self.recs[c] = [rs[i] for i in keep]
            self.side[c] = [int(side[c][i]) for i in keep]
        missing = [c for c, rs in self.recs.items() if not rs]
        if missing:
            raise ValueError(f"no recording long enough for classes {missing}")
        self.classes = sorted(self.recs)
        self.crop_len, self.per_class = crop_len, per_class
        self.with_side = side_by_class is not None
        self.rng = np.random.default_rng(seed)

    def batch(self):
        X, Y, S = [], [], []
        for c in self.classes:
            rs = self.recs[c]
            for _ in range(self.per_class):
                i = int(self.rng.integers(len(rs)))
                r = rs[i]
                s = int(self.rng.integers(0, len(r) - self.crop_len + 1))
                X.append(r[s:s + self.crop_len])
                Y.append(c)
                S.append(self.side[c][i])
        out = (np.stack(X).astype(np.int16), np.asarray(Y, np.int64))
        return out + (np.asarray(S, np.int64),) if self.with_side else out


def chunk_plan(T, chunk, R):
    """Streaming inference on a sequence left-padded with R-1 samples: output positions
    [s, e) need padded input [s, e + R - 1). Returns (s, e, lo, hi) tuples."""
    return [(s, min(T, s + chunk), s, min(T, s + chunk) + R - 1) for s in range(0, T, chunk)]


def pool_np(h, delays):
    """Temporal pool (causal, valid): h (B, T, C) -> (B, T - max d, C * len(delays));
    slot k*C + c of output t holds h[:, t + max d - delays[k], c]."""
    m = max(delays)
    T = h.shape[1]
    return np.concatenate([h[:, m - d:T - d, :] for d in delays], axis=-1)


def _pool_loop(h, delays):
    """Loop version of pool_np, used only by the self-test."""
    m = max(delays)
    B, T, C = h.shape
    out = np.empty((B, T - m, C * len(delays)), h.dtype)
    for k, d in enumerate(delays):
        for t in range(T - m):
            out[:, t, k * C:(k + 1) * C] = h[:, t + m - d, :]
    return out


# ----------------------------------------------------------------------------- integer reference
def lut_eval_np(bits, mapping, table, msb_first=False):
    """One LUT layer on 0/1 inputs: bits (N, C), mapping (out, n), table (out, 2^n) of 0/1.
    Address bit l comes from input mapping[:, l]; with msb_first, input 0 is the top bit."""
    mapping = np.asarray(mapping)
    n = mapping.shape[1]
    addr = np.zeros((bits.shape[0], mapping.shape[0]), np.int64)
    for l in range(n):
        weight = 1 << (n - 1 - l) if msb_first else 1 << l
        addr += bits[:, mapping[:, l]].astype(np.int64) * weight
    return np.asarray(table)[np.arange(mapping.shape[0])[None, :], addr].astype(np.uint8)


# ---- Front end (W5d, 5 Dec): which bits the first layer may read ----
# raw: thermometer bits of the 12-bit code (as before). env: thermometer bits of a multiplier-
# free envelope, e[t] = sum_{j<16} |x[t-j] - x[t-j-1]| (1 ms at 16 kHz; impacts stand out).
# speed: one bit, 1 at 900 rpm (Paderborn's N09 condition), 0 at 1,500 rpm. The history before
# a stream (or crop) is zeros everywhere; models drop the first env_len samples, so every bit
# they read has a full envelope history and chunked streaming stays exact.
ENV_LEN = 16
FE_RAW = dict(raw=True, env=False, speed=False, env_len=ENV_LEN)
FE_PHYS = dict(raw=True, env=True, speed=True, env_len=ENV_LEN)
FE_ENV = dict(raw=True, env=True, speed=False)    # W6 (ECG): the envelope without a speed bit


def fe_norm(fe=None):
    out = dict(FE_RAW)
    out.update(fe or {})
    return {k: (int(v) if k == "env_len" else bool(v)) for k, v in out.items()}


def fe_skip(fe=None):
    fe = fe_norm(fe)
    return fe["env_len"] if fe["env"] else 0


def fe_n_src(fe, n_bits):
    fe = fe_norm(fe)
    return n_bits * (int(fe["raw"]) + int(fe["env"])) + int(fe["speed"])


def envelope_np(codes, env_len=ENV_LEN):
    """e[t] = sum_{j=0}^{env_len-1} |x[t-j] - x[t-j-1]| with zeros before the first sample."""
    a = np.abs(np.diff(np.asarray(codes, np.int64), prepend=0))
    c = np.cumsum(a)
    e = c.copy()
    e[env_len:] -= c[:-env_len]
    return e


def source_bits_np(codes, fe, thr, thr_env=None, speed=0):
    """(L, n_src) of 0/1: raw thermometer bits, envelope thermometer bits, speed bit."""
    fe = fe_norm(fe)
    x = np.asarray(codes)
    parts = []
    if fe["raw"]:
        parts.append(x[:, None] > np.asarray(thr)[None, :])
    if fe["env"]:
        e = envelope_np(x, fe["env_len"]).astype(np.float32)
        parts.append(e[:, None] > np.asarray(thr_env, np.float32)[None, :])
    if fe["speed"]:
        parts.append(np.full((len(x), 1), bool(speed)))
    return np.concatenate(parts, axis=1).astype(np.uint8)


PU_CONDITIONS = ("N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04")   # = pu.CONDITIONS


def speed_bit(cond):
    """1 at 900 rpm (condition N09_...), else 0; cond is the condition name or its index in
    pu.CONDITIONS (copied here so that the CWRU notebooks need no pu.py; pu's self-test checks it)."""
    name = PU_CONDITIONS[int(cond)] if not isinstance(cond, str) else cond
    return int(name.startswith("N09"))


def static_sources(fe, n_src):
    """Source bits of the first layer that are constant over a stream (the speed bit): every
    delay of them is the same register, so their taps need no delay line."""
    return (int(n_src) - 1,) if fe_norm(fe)["speed"] else ()


def source_group(fe, n_bits):
    """First-layer source indices per group: raw, env, speed."""
    fe = fe_norm(fe)
    out, i = {}, 0
    for g in ("raw", "env"):
        if fe[g]:
            out[g] = list(range(i, i + n_bits))
            i += n_bits
    if fe["speed"]:
        out["speed"] = [i]
    return out


def tap_delays(export, group="raw"):
    """Distinct delays (> 0) at which the first layer reads the bits of one source group."""
    L = export["layers"][0]
    fe = fe_norm(export.get("fe"))
    nb = len(np.asarray(export["thr"]))
    idx = set(source_group(fe, nb).get(group, []))
    taps = taps_from_pool(L["mapping"], L["delays"], L["n_src"])
    return sorted({d for c, ds in taps.items() if c in idx for d in ds if d > 0})


# The envelope's own hardware (pilot estimate): first difference (13 LUT), |.| (14), running sum
# over 16 samples (add the new term, subtract the oldest: 18), its 16-deep delay line (13 SRL),
# and one comparator per envelope threshold that the network reads (16-bit value vs a constant:
# about 6 LUTs on the carry chain). The raw thermometer comparators are common to every DWN
# and, as before, not counted.
FE_COST = dict(env=dict(lut=45, srl=13, cmp_lut=6))


def dwn_forward_np(export, codes, speed=0):
    """Integer reference of a streamed DWN (A' or C): codes (L,) -> popcounts per class,
    shape (L - R + 1, n_classes). The torch model's scores are these popcounts / tau."""
    fe = export.get("fe")
    h = source_bits_np(codes, fe, export["thr"], export.get("thr_env"), speed)[fe_skip(fe):]
    for L in export["layers"]:
        delays = tuple(int(d) for d in L["delays"])
        if delays != (0,):
            h = pool_np(h[None], delays)[0]
        h = lut_eval_np(h, L["mapping"], L["table"], export["msb_first"])
    k = int(export["n_classes"])
    return h.reshape(h.shape[0], k, -1).sum(-1).astype(np.int32)


def save_export(path, export):
    flat = {"thr": np.asarray(export["thr"], np.float32), "n_layers": len(export["layers"]),
            "n_classes": int(export["n_classes"]), "tau": float(export["tau"]),
            "msb_first": bool(export["msb_first"]), "R": int(export["R"]),
            "fe": json.dumps(fe_norm(export.get("fe")))}
    if export.get("thr_env") is not None:
        flat["thr_env"] = np.asarray(export["thr_env"], np.float32)
    for i, L in enumerate(export["layers"]):
        flat[f"L{i}_delays"] = np.asarray(L["delays"], np.int32)
        flat[f"L{i}_n_src"] = int(L["n_src"])
        flat[f"L{i}_mapping"] = np.asarray(L["mapping"], np.int32)
        flat[f"L{i}_table"] = np.packbits(np.asarray(L["table"], np.uint8), axis=1)
        flat[f"L{i}_table_bits"] = int(np.asarray(L["table"]).shape[1])
    np.savez_compressed(path, **flat)


def load_export(path):
    z = np.load(path)
    layers = []
    for i in range(int(z["n_layers"])):
        nb = int(z[f"L{i}_table_bits"])
        layers.append(dict(delays=z[f"L{i}_delays"], n_src=int(z[f"L{i}_n_src"]),
                           mapping=z[f"L{i}_mapping"],
                           table=np.unpackbits(z[f"L{i}_table"], axis=1)[:, :nb],
                           width=int(z[f"L{i}_mapping"].shape[0])))
    return dict(thr=z["thr"], layers=layers, n_classes=int(z["n_classes"]), tau=float(z["tau"]),
                msb_first=bool(z["msb_first"]), R=int(z["R"]),
                fe=fe_norm(json.loads(str(z["fe"]))) if "fe" in z.files else fe_norm(),
                thr_env=z["thr_env"] if "thr_env" in z.files else None)


# ----------------------------------------------------------------------------- cost model
def chain_cost(delays):
    """(flip-flops, SRL LUTs, bit-steps) for one source bit tapped at `delays` (see module doc).

    Distinct delays only: every LUT input that reads the same (bit, delay) shares one tap.
    One SRLC32E cascade of ceil(max/32) segments per bit. Segment s (delays 32s-31 .. 32s)
    gives one addressable tap (Q) plus its cascade output Q31 (delay 32s) for free, so only a
    second, third, ... tap inside a segment that is not at its end costs a duplicate SRL.
    (Until 5 Dec the end taps were charged too: about +10 % SRLs for A', +5 % for C.)"""
    ds = sorted({int(d) for d in delays if int(d) > 0})
    if not ds:
        return 0, 0, 0
    short = [d for d in ds if d <= 2]
    long_ = [d for d in ds if d > 2]
    ffs = max(short) if short else 0
    srls = 0
    if long_:
        nseg = -(-max(long_) // 32)
        mid = [d for d in long_ if d % 32]          # taps that need an addressable output Q
        per_seg = np.bincount([(d - 1) // 32 for d in mid], minlength=nseg)
        srls = nseg + int(np.maximum(per_seg - 1, 0).sum())
    return ffs, srls, max(ds)


def taps_from_pool(mapping, delays, n_src, static=()):
    """Pool slot k*n_src + c = (source c, delay delays[k]) -> {source: set(delays)}. Static
    sources (static_sources) are read at delay 0 whatever the slot."""
    taps = {}
    for p in np.unique(np.asarray(mapping).ravel()):
        k, c = divmod(int(p), n_src)
        taps.setdefault(c, set()).add(0 if c in static else int(delays[k]))
    return taps


def taps_cost(taps):
    ff = srl = bit_steps = n_taps = 0
    for ds in taps.values():
        f, s, b = chain_cost(ds)
        ff, srl, bit_steps = ff + f, srl + s, bit_steps + b
        n_taps += sum(1 for d in ds if d > 0)
    return dict(ff=ff, srl=srl, bit_steps=bit_steps, n_taps=n_taps)


def dwn_cost(layers, fe=None):
    """layers: dicts with 'mapping' (out, n) pool indices, 'delays', 'n_src' and 'width'."""
    fe = fe_norm(fe)
    lut_nodes = int(sum(L["width"] for L in layers))
    head = int(layers[-1]["width"])
    st = dict(ff=0, srl=0, bit_steps=0, n_taps=0)
    env_used = 0
    for i, L in enumerate(layers):
        taps = taps_from_pool(L["mapping"], L["delays"], L["n_src"],
                              static_sources(fe, L["n_src"]) if i == 0 else ())
        c = taps_cost(taps)
        for k in st:
            st[k] += c[k]
        if i == 0 and fe["env"]:
            nb = (int(L["n_src"]) - int(fe["speed"])) // (int(fe["raw"]) + 1)
            env_used = len(set(taps) & set(source_group(fe, nb)["env"]))
    fe_luts = fe_srl = 0
    if env_used:
        fe_luts = FE_COST["env"]["lut"] + FE_COST["env"]["cmp_lut"] * env_used
        fe_srl = FE_COST["env"]["srl"]
    st["srl"] += fe_srl
    return dict(kind="dwn", lut_nodes=lut_nodes, head_luts=head, **st, fe_luts=fe_luts,
                env_bits_used=env_used, over_srl_cap=bool(st["srl"] > SRL_CAP),
                lut_eq=lut_nodes + head + fe_luts + st["srl"])


def cnn_cost(channels, dilations=DILATIONS, n_classes=N_CLASSES, in_bits=12, act_bits=8, in_ch=1):
    """Parameters, multiply-accumulates per sample and history bits of the causal CNN. in_ch:
    input channels (1 raw; W5d's front end adds the envelope (16-bit) and the speed bit)."""
    params = macs = hist = 0
    c_in = int(in_ch)
    for i, d in enumerate(dilations):
        params += c_in * channels * 3 + channels
        macs += c_in * channels * 3
        hist += (in_bits + (16 if c_in > 1 else 0) if i == 0 else c_in * act_bits) * 2 * d
        c_in = channels
    params += channels * n_classes + n_classes
    macs += channels * n_classes
    return dict(kind="cnn", params=params, macs_per_sample=macs, history_bits=hist)


# ----------------------------------------------------------------------------- evaluation
def _source_group(rid):
    return int(rid) // 1000          # bearing index of a PU measurement id (pu.rec_id)


def episode_diagnostics(c, ep, P, group_of=None, n_classes=N_CLASSES, normal=0):
    """Diagnostics of one episode's committed decisions c (no protocol metric changes).

    Every entry into a wrong class (the protocol's false-alarm events) is called transient if
    the model leaves that class within hold_s (or before its piece ends), else persistent.
    Per control splice: the entries in the ctrl_window_s after it, and whether the splice
    joins two different groups (bearings). Plus transient/persistent entries and scored hours
    inside and outside the control windows, and per group the committed classes of its
    scored samples (the confusion-matrix mask: outside the warm-up and the guard bands)."""
    group_of = group_of or _source_group
    fs = P["fs"]
    c, y = np.asarray(c), np.asarray(ep["y"])
    T = len(c)
    idx = np.arange(T)
    w = int(P["warmup_s"] * fs)
    gb, ga = int(P["guard_before_s"] * fs), int(P["guard_after_s"] * fs)
    hold, cw = int(P["hold_s"] * fs), int(P["ctrl_window_s"] * fs)
    events = sorted(ep["events"])
    t_on, F = next((e[0], e[3]) for e in events if e[1] == "onset")
    bounds = [0] + [e[0] for e in events] + [T]
    groups = [group_of(src[0]) for src in ep["sources"]]
    entered = np.zeros(T, bool)
    entered[1:] = (c[1:] != c[:-1]) & (c[1:] >= 0)
    pre = (idx > w) & (idx < t_on)
    post = idx >= t_on + ga
    wrong = entered & ((pre & (c != normal)) | (post & (c != F)))
    change = np.append(np.flatnonzero(c[1:] != c[:-1]) + 1, T)    # samples where c changes
    ends = np.asarray(bounds[1:])
    E = np.flatnonzero(wrong)
    end_c = change[np.searchsorted(change, E, side="right")]      # the wrong class is left here
    end_piece = ends[np.searchsorted(ends, E, side="right")]
    persistent = np.zeros(T, bool)
    persistent[E] = (np.minimum(end_c, end_piece) - E) >= np.minimum(hold, end_piece - E)
    transient = wrong & ~persistent
    inside = np.zeros(T, bool)
    ctrl = []
    for i, (t, kind, a, b) in enumerate(events):
        if kind != "control":
            continue
        win = (idx >= t) & (idx < t + cw)
        inside |= win
        ctrl.append(dict(cls=int(a), across=bool(groups[i] != groups[i + 1]),
                         transient=int((transient & win).sum()), persistent=int((persistent & win).sum())))
    scored = pre | post
    mask = idx >= w
    for (t, kind, a, b) in events:
        mask &= ~((idx >= t - gb) & (idx < t + ga))
    per_group = {}
    for j in range(len(bounds) - 1):
        m = mask[bounds[j]:bounds[j + 1]]
        cj = c[bounds[j]:bounds[j + 1]][m]
        counts = np.bincount(np.where(cj < 0, n_classes, cj), minlength=n_classes + 1)
        g = per_group.setdefault(str(groups[j]), dict(true=int(y[bounds[j]]), counts=np.zeros(n_classes + 1, np.int64)))
        g["counts"] += counts
    return dict(ctrl=ctrl,
                transient_inside=int((transient & inside).sum()), transient_elsewhere=int((transient & ~inside).sum()),
                persistent_inside=int((persistent & inside).sum()), persistent_elsewhere=int((persistent & ~inside).sum()),
                hours_inside=float((scored & inside).sum() / fs / 3600),
                hours_elsewhere=float((scored & ~inside).sum() / fs / 3600), groups=per_group)


def run_diagnostics(committed, episodes, P, group_of=None, n_classes=N_CLASSES):
    """episode_diagnostics summed over the episodes of one run (JSON-ready)."""
    out = dict(ctrl=[], transient_inside=0, transient_elsewhere=0, persistent_inside=0,
               persistent_elsewhere=0, hours_inside=0.0, hours_elsewhere=0.0, groups={})
    for i, (c, ep) in enumerate(zip(committed, episodes)):
        d = episode_diagnostics(c, ep, P, group_of, n_classes)
        out["ctrl"] += [dict(ep=i, **sp) for sp in d["ctrl"]]
        for k in ("transient_inside", "transient_elsewhere", "persistent_inside",
                  "persistent_elsewhere", "hours_inside", "hours_elsewhere"):
            out[k] += d[k]
        for g, v in d["groups"].items():
            acc = out["groups"].setdefault(g, dict(true=v["true"], counts=np.zeros(n_classes + 1, np.int64)))
            acc["counts"] = acc["counts"] + v["counts"]
    for v in out["groups"].values():
        v["counts"] = [int(x) for x in v["counts"]]
        v["recall"] = v["counts"][v["true"]] / max(sum(v["counts"]), 1)
    return out


def evaluate_run(val_scores, val_eps, test_scores, test_eps, P=None, n_classes=N_CLASSES,
                 group_of=None):
    """Validation sweep over (theta, k) -> frozen operating-point rule -> one test scoring,
    cluster-bootstrap CIs, the test curve at the chosen k, and plain argmax (no commit rule).
    The per-episode test statistics are kept for paired comparisons between models, and
    diagnostics (control splices, per-bearing decisions) are added at the operating point."""
    from . import protocol
    P = P or protocol.PROTOCOL
    margins = np.concatenate([protocol.margins(s) for s in val_scores])
    thetas = protocol.theta_grid(margins, P)
    rows = []
    for k in P["k_grid"]:
        rows += protocol.sweep(val_scores, val_eps, thetas, k, n_classes, P)
    op = protocol.select_operating_point(rows)
    stats = protocol.evaluate(test_scores, test_eps, op["theta"], op["k"], n_classes, P)
    test = protocol.aggregate(stats)
    clusters = [int(e["cluster"]) for e in test_eps]
    ci = protocol.cluster_bootstrap(stats, clusters, n_boot=P["n_boot"])
    curve = protocol.sweep(test_scores, test_eps, thetas, op["k"], n_classes, P)
    raw = protocol.aggregate(protocol.evaluate(test_scores, test_eps, 0.0, 1, n_classes, P))
    cm = sum(st["cm"] for st in stats)
    recall = (np.diag(cm[:, :n_classes]) / np.maximum(cm.sum(1), 1)).tolist()
    commit = lambda scores: [protocol.commit(sc, op["theta"], op["k"]) for sc in scores]
    test_diag = run_diagnostics(commit(test_scores), test_eps, P, group_of, n_classes)
    val_diag = run_diagnostics(commit(val_scores), val_eps, P, group_of, n_classes)
    return dict(val_op=op, val_sweep=rows, test=test, test_ci=ci, test_curve=curve,
                test_argmax=raw, thetas=[float(t) for t in thetas], test_confusion=cm.tolist(),
                test_recall_per_class=recall, episode_stats=stats_to_json(stats),
                clusters=clusters, test_diag=test_diag, val_diag=val_diag)


def stats_to_json(stats):
    return [{k: (np.asarray(v).tolist() if k == "cm" else
                 (bool(v) if isinstance(v, (bool, np.bool_)) else
                  (int(v) if isinstance(v, (int, np.integer)) else float(v))))
             for k, v in st.items()} for st in stats]


def stats_from_json(js):
    return [{k: (np.asarray(v, np.int64) if k == "cm" else v) for k, v in st.items()} for st in js]


def jsonable(obj):
    """numpy -> plain Python, recursively (NaN stays NaN; Python's json reads it back)."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def interp_at(points, cost):
    """F1 of one model family at `cost`, by linear interpolation in log(cost) between its sizes.
    Outside their range the nearest size is used and the result is flagged."""
    pts = sorted((float(c), float(f)) for c, f in points if c and c == c and f == f)
    if not pts:
        return float("nan"), "none"
    if cost <= pts[0][0]:
        return pts[0][1], ("exact" if cost == pts[0][0] else "below range")
    if cost >= pts[-1][0]:
        return pts[-1][1], ("exact" if cost == pts[-1][0] else "above range")
    for (c0, f0), (c1, f1) in zip(pts, pts[1:]):
        if c0 <= cost <= c1:
            w = (np.log(cost) - np.log(c0)) / (np.log(c1) - np.log(c0))
            return float(f0 + w * (f1 - f0)), "interpolated"
    return float("nan"), "none"


def _mean(v):
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else float("nan")


def g0_evidence(runs, n_boot=1999, f1_tol=0.01):
    """Evidence for gate G0 from the pilot runs (dicts as saved by the W2 notebook).

    Criterion 1: C >= A' in macro-F1 at equal LUT+SRL. Per fold, A''s F1 is interpolated at
                 C's LUT+SRL estimate (log scale between A'-S and A'-M); paired cluster-
                 bootstrap CIs compare C and A' of the same size on the same test episodes.
    Criterion 2: C reaches E's macro-F1 (within f1_tol) at an equal or shorter delay, or with
                 clearly less hardware (E's hardware is measured later; MAC/sample is given).
    The 'auto' flags are a summary only; the G0 decision is taken by reading the numbers."""
    from . import protocol
    by = {(r["fold"], r["model"], r["size"]): r for r in runs}
    folds = sorted({r["fold"] for r in runs})
    out = {"criterion_1": {}, "criterion_2": {}, "paired": []}

    def paired(f, a, b):
        ra, rb = by.get((f,) + a), by.get((f,) + b)
        if not (ra and rb):
            return None
        sa, sb = stats_from_json(ra["episode_stats"]), stats_from_json(rb["episode_stats"])
        ci = protocol.cluster_bootstrap(sa, ra["clusters"], stats_b=sb, n_boot=n_boot)
        d = {k: ra["test"][k] - rb["test"][k] for k in ("macro_f1", "any_median_delay_s",
                                                          "median_delay_s")}
        row = dict(fold=f, a="-".join(a), b="-".join(b), diff=d,
                   ci_macro_f1=ci["macro_f1"], ci_any_median_delay_s=ci["any_median_delay_s"])
        out["paired"].append(row)
        return row

    for size in ("S", "M"):
        rows = []
        for f in folds:
            c = by.get((f, "C", size))
            pts = [(by[(f, "A'", s)]["cost"]["lut_eq"], by[(f, "A'", s)]["test"]["macro_f1"])
                   for s in ("S", "M") if (f, "A'", s) in by]
            if not c or not pts:
                continue
            f1_a, how = interp_at(pts, c["cost"]["lut_eq"])
            p = paired(f, ("C", size), ("A'", size))
            rows.append(dict(fold=f, f1_C=c["test"]["macro_f1"], cost_C=c["cost"]["lut_eq"],
                             f1_A_at_cost_C=f1_a, how=how, diff=c["test"]["macro_f1"] - f1_a,
                             ci_C_minus_A_same_size=p["ci_macro_f1"] if p else None))
        if rows:
            out["criterion_1"][size] = dict(per_fold=rows, mean_diff=_mean([r["diff"] for r in rows]),
                                            auto_pass=bool(_mean([r["diff"] for r in rows]) >= 0))

    def fam_mean(model, size, key, sub="test"):
        return _mean([by[(f, model, size)][sub][key] for f in folds if (f, model, size) in by])

    sizes_c = [s for s in ("S", "M") if any((f, "C", s) in by for f in folds)]
    sizes_e = [s for s in ("S", "M") if any((f, "E", s) in by for f in folds)]
    if sizes_c and sizes_e:
        bc = max(sizes_c, key=lambda s: fam_mean("C", s, "macro_f1"))
        be = max(sizes_e, key=lambda s: fam_mean("E", s, "macro_f1"))
        for f in folds:
            paired(f, ("C", bc), ("E", be))
        f1c, f1e = fam_mean("C", bc, "macro_f1"), fam_mean("E", be, "macro_f1")
        dac, dae = fam_mean("C", bc, "any_median_delay_s"), fam_mean("E", be, "any_median_delay_s")
        dpc, dpe = fam_mean("C", bc, "median_delay_s"), fam_mean("E", be, "median_delay_s")
        f1_ok = bool(f1c >= f1e - f1_tol)
        delay_ok = bool(_le(dac, dae))
        out["criterion_2"] = dict(
            best_C=bc, best_E=be, f1_C=f1c, f1_E=f1e, any_delay_C=dac, any_delay_E=dae,
            delay_C=dpc, delay_E=dpe, lut_eq_C=fam_mean("C", bc, "lut_eq", "cost"),
            macs_per_sample_E=fam_mean("E", be, "macs_per_sample", "cost"),
            f1_reached=f1_ok, delay_not_longer=delay_ok, auto_pass=bool(f1_ok and delay_ok),
            note="if F1 is reached at a longer delay, criterion 2 can still pass on hardware "
                 "(E on the same chip is built later); decide by reading the numbers")
    c1 = [v["auto_pass"] for v in out["criterion_1"].values()]
    out["auto_pass"] = bool(c1 and all(c1) and out["criterion_2"].get("auto_pass", False))
    return out


def _le(a, b):
    a = float("inf") if a != a else a
    b = float("inf") if b != b else b
    return a <= b


# ---- Evaluation v1.3 (5 Dec 2026, after the W4 results; applied to every model alike) ----
# 1. Evidence integration before the commit rule: a per-class running average of the scores,
#    z_t = z_{t-1} + 2**-b (s_t - z_{t-1}) (b = 0: none). b is a register, like theta and k.
# 2. Paderborn's main task: healthy vs damaged (fault score = max of the fault classes); the
#    3-class task stays as the secondary result.
# 3. Operating point: a clean setting (no miss, no false alarm) with the lowest delay, else the
#    settings within V13_TOL of the best validation macro-F1, then the fewest FA/h, fewest
#    misses and lowest delay (v1.2 broke only exact ties, which picked flickering settings).
V13_EMA_BITS = (0, 8, 10, 12)          # none, 16 ms, 64 ms, 256 ms at 16 kHz
V13_TOL = 0.01


def ema(scores, b):
    """Per-class running average with weight 2**-b on the newest score, started at 0."""
    s = np.asarray(scores, np.float32)
    if not b:
        return s
    from scipy.signal import lfilter
    a = 2.0 ** -int(b)
    return lfilter([a], [1.0, a - 1.0], s.astype(np.float64), axis=0).astype(np.float32)


def binary_scores(scores):
    """(T, C) class scores -> (T, 2): [normal, max over the fault classes]."""
    s = np.asarray(scores, np.float32)
    return np.stack([s[:, 0], s[:, 1:].max(axis=1)], axis=1)


def binary_episode(ep):
    """The same episode with labels normal (0) vs fault (1)."""
    f = lambda c: int(int(c) > 0)
    out = dict(ep)
    out["y"] = (np.asarray(ep["y"]) > 0).astype(np.int8)
    out["events"] = [(t, kind, f(a), f(b)) for (t, kind, a, b) in ep["events"]]
    out["fault"] = "F"
    return out


def _inf(v):
    return float("inf") if v != v else v


def select_operating_point_v13(rows, tol=V13_TOL):
    clean = [r for r in rows if r["miss_rate"] == 0 and r["false_alarms"] == 0]
    if clean:
        return min(clean, key=lambda r: (_inf(r["median_delay_s"]), -r["macro_f1"]))
    best = max(r["macro_f1"] for r in rows if r["macro_f1"] == r["macro_f1"])
    near = [r for r in rows if r["macro_f1"] == r["macro_f1"] and r["macro_f1"] >= best - tol]
    return min(near, key=lambda r: (_inf(r["fa_per_h"]), r["miss_rate"], _inf(r["median_delay_s"]),
                                    -r["macro_f1"]))


def evaluate_run_v13(val_scores, val_eps, test_scores, test_eps, P=None, n_classes=N_CLASSES,
                     group_of=None, ema_bits=V13_EMA_BITS, tol=V13_TOL):
    """Like evaluate_run, with the running-average length b as a third setting (chosen on
    validation together with theta and k) and the v1.3 operating-point rule."""
    from . import protocol
    P = P or protocol.PROTOCOL
    rows, grids = [], {}
    for b in ema_bits:
        vs = [ema(s, b) for s in val_scores]
        thetas = protocol.theta_grid(np.concatenate([protocol.margins(s) for s in vs]), P)
        grids[b] = thetas
        for k in P["k_grid"]:
            rows += [dict(r, ema_bits=int(b)) for r in protocol.sweep(vs, val_eps, thetas, k, n_classes, P)]
    op = select_operating_point_v13(rows, tol)
    b = op["ema_bits"]
    ts = [ema(s, b) for s in test_scores]
    stats = protocol.evaluate(ts, test_eps, op["theta"], op["k"], n_classes, P)
    test = protocol.aggregate(stats)
    clusters = [int(e["cluster"]) for e in test_eps]
    ci = protocol.cluster_bootstrap(stats, clusters, n_boot=P["n_boot"])
    curve = protocol.sweep(ts, test_eps, grids[b], op["k"], n_classes, P)
    raw = protocol.aggregate(protocol.evaluate(test_scores, test_eps, 0.0, 1, n_classes, P))
    raw_ema = protocol.aggregate(protocol.evaluate(ts, test_eps, 0.0, 1, n_classes, P))
    cm = sum(st["cm"] for st in stats)
    recall = (np.diag(cm[:, :n_classes]) / np.maximum(cm.sum(1), 1)).tolist()
    present = cm.sum(1) > 0
    commit = lambda scores: [protocol.commit(sc, op["theta"], op["k"]) for sc in scores]
    keep = ("ema_bits", "theta", "k", "macro_f1", "fa_per_h", "miss_rate", "median_delay_s",
            "any_median_delay_s", "false_alarms")
    return dict(val_op=op, val_sweep=[{k_: r[k_] for k_ in keep} for r in rows], test=test,
                test_ci=ci, test_curve=curve, test_argmax=raw, test_argmax_ema=raw_ema,
                thetas={str(k_): [float(t) for t in v] for k_, v in grids.items()},
                test_confusion=cm.tolist(), test_recall_per_class=recall,
                balanced_acc=float(np.mean(np.asarray(recall)[present])),
                episode_stats=stats_to_json(stats), clusters=clusters,
                test_diag=run_diagnostics(commit(ts), test_eps, P, group_of, n_classes),
                val_diag=run_diagnostics(commit([ema(s, b) for s in val_scores]), val_eps, P,
                                         group_of, n_classes))


# ---- Evaluation v1.4 (5 Dec 2026, after the W5a results; decided on validation data only) ----
# One fixed decision stage for every model and fold, with no per-run tuning: the class is the
# argmax of the 256-ms running average of the class scores (b = 12 at 16 kHz), at every sample
# (theta = 0, k = 1). Chosen once from the pooled W4 validation sweeps (24 models x 3 folds):
# the setting with the highest median validation F1 (1.000), then the fewest false alarms
# (median 0 per hour), then the shortest delay. Per-run selection (v1.2, v1.3) picked settings
# that were clean on the single validation bearing per class and flickered on the test bearings.
V14 = dict(ema_bits=12, theta=0.0, k=1)


def evaluate_run_v14(val_scores, val_eps, test_scores, test_eps, P=None, n_classes=N_CLASSES,
                     group_of=None, b=V14["ema_bits"], curve_bits=(0, 8, 10, 12), stage="float",
                     light=False):
    """Test (and validation) metrics at the fixed v1.4 decision stage, the same metrics with no
    decision stage (plain argmax of the raw scores), per-episode statistics of both for paired
    comparisons, and two test curves for the figures (theta at b, and b at theta = 0).

    stage="int" (W6b): the scores are integer popcounts and the running average is the FPGA's
    integer one (ema_int); the argmax of its accumulators, ties to the lower class index, is the
    hardware decision. light=True leaves out the per-run CIs and the curves (W6b computes pooled
    bearing-and-seed CIs instead)."""
    from . import protocol
    P = P or protocol.PROTOCOL
    if stage == "int":
        vs, ts = ema_int(val_scores, b), ema_int(test_scores, b)
    else:
        vs, ts = [ema(sc, b) for sc in val_scores], [ema(sc, b) for sc in test_scores]
    st = protocol.evaluate(ts, test_eps, 0.0, 1, n_classes, P)
    st_raw = protocol.evaluate(test_scores, test_eps, 0.0, 1, n_classes, P)
    clusters = [int(e["cluster"]) for e in test_eps]
    cm = sum(x["cm"] for x in st)
    recall = (np.diag(cm[:, :n_classes]) / np.maximum(cm.sum(1), 1)).tolist()
    present = cm.sum(1) > 0
    out = dict(
        stage=dict(ema_bits=int(b), theta=0.0, k=1) if stage == "float" else dict(ema_bits=int(b), theta=0.0, k=1,
                                                                                    arithmetic="int"),
        val=protocol.aggregate(protocol.evaluate(vs, val_eps, 0.0, 1, n_classes, P)),
        test=protocol.aggregate(st), test_raw=protocol.aggregate(st_raw),
        test_confusion=cm.tolist(), test_recall_per_class=recall,
        balanced_acc=float(np.mean(np.asarray(recall)[present])),
        episode_stats=stats_to_json(st), episode_stats_raw=stats_to_json(st_raw), clusters=clusters,
        test_diag=run_diagnostics([protocol.commit(sc, 0.0, 1) for sc in ts], test_eps, P, group_of, n_classes))
    if not light:
        thetas = protocol.theta_grid(np.concatenate([protocol.margins(sc) for sc in vs]), P)
        out.update(test_ci=protocol.cluster_bootstrap(st, clusters, n_boot=P["n_boot"]),
                   curve_theta=protocol.sweep(ts, test_eps, thetas, 1, n_classes, P),
                   curve_bits=[dict(protocol.aggregate(protocol.evaluate([ema(sc, bb) for sc in test_scores],
                                                                         test_eps, 0.0, 1, n_classes, P)),
                                    ema_bits=int(bb)) for bb in curve_bits])
    return out


def stratified_bootstrap(runs_a, runs_b=None, n_boot=1999, seed=0,
                         metrics=("macro_f1", "any_median_delay_s", "median_delay_s", "fa_per_h")):
    """Fold-stratified cluster bootstrap of a fold-mean metric, or of the fold-mean paired
    difference a - b. runs_a/runs_b: {fold: run}. Each draw resamples every fold's clusters
    (fault bearings) with replacement - the same draw for a and b - and averages the per-fold
    values over folds (NaN folds are skipped, as in the fold means)."""
    from . import protocol
    folds = sorted(set(runs_a) & set(runs_b)) if runs_b else sorted(runs_a)
    prep = []
    for f in folds:
        cl = np.asarray(runs_a[f]["clusters"])
        if runs_b:
            assert list(runs_b[f]["clusters"]) == list(cl), "paired runs need the same episodes"
        prep.append((stats_from_json(runs_a[f]["episode_stats"]),
                     stats_from_json(runs_b[f]["episode_stats"]) if runs_b else None,
                     [np.flatnonzero(cl == g) for g in np.unique(cl)]))

    def value(sel_per_fold):
        per = {m: [] for m in metrics}
        for (sa, sb, _), sel in zip(prep, sel_per_fold):
            A = protocol.aggregate([sa[i] for i in sel])
            B = protocol.aggregate([sb[i] for i in sel]) if sb is not None else None
            for m in metrics:
                per[m].append(A[m] - B[m] if B is not None else A[m])
        return {m: _mean(per[m]) for m in metrics}

    point = value([np.arange(len(sa)) for sa, _, _ in prep])
    rng = np.random.default_rng(seed)
    draws = {m: [] for m in metrics}
    for _ in range(n_boot):
        sel = [np.concatenate([g[i] for i in rng.integers(len(g), size=len(g))]) for _, _, g in prep]
        v = value(sel)
        for m in metrics:
            draws[m].append(v[m])
    ci = {}
    for m in metrics:
        d = np.asarray(draws[m], np.float64)
        d = d[~np.isnan(d)]
        ci[m] = (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) if len(d) else (float("nan"),) * 2
    return dict(folds=folds, n_clusters=[len(g) for _, _, g in prep], n_boot=int(n_boot),
                point=point, ci=ci)


def paired_compare(runs, a, b, n_boot=1999, metrics=("macro_f1", "any_median_delay_s")):
    """a, b = (model, size). Per fold: the difference a - b on the same test episodes and its
    paired cluster-bootstrap 95 % CI. Pooled: the fold-mean difference with a fold-stratified
    paired cluster-bootstrap CI (all folds' fault bearings; the primary CI on Paderborn, where
    a fold has only 3-4 test fault bearings)."""
    from . import protocol
    by = {(r["fold"], r["model"], r["size"]): r for r in runs}
    rows, ra_f, rb_f = [], {}, {}
    for f in sorted({r["fold"] for r in runs}):
        ra, rb = by.get((f,) + tuple(a)), by.get((f,) + tuple(b))
        if not (ra and rb):
            continue
        ra_f[f], rb_f[f] = ra, rb
        ci = protocol.cluster_bootstrap(stats_from_json(ra["episode_stats"]), ra["clusters"],
                                        stats_b=stats_from_json(rb["episode_stats"]),
                                        n_boot=n_boot)
        rows.append(dict(fold=f, diff={m: ra["test"][m] - rb["test"][m] for m in metrics},
                         ci={m: ci[m] for m in metrics}))
    excl = [r for r in rows if r["ci"]["macro_f1"][0] > 0 or r["ci"]["macro_f1"][1] < 0]
    pooled = stratified_bootstrap(ra_f, rb_f, n_boot=n_boot, metrics=metrics) if rows else None
    lo, hi = pooled["ci"]["macro_f1"] if pooled else (float("nan"),) * 2
    return dict(a="-".join(a), b="-".join(b), per_fold=rows,
                mean_diff={m: _mean([r["diff"][m] for r in rows]) for m in metrics},
                folds_a_higher=sum(r["diff"]["macro_f1"] > 0 for r in rows),
                folds_ci_excludes_0=len(excl), pooled=pooled,
                pooled_ci_excludes_0=bool(lo > 0 or hi < 0))


def model_cis(runs, n_boot=1999, metrics=("macro_f1", "any_median_delay_s", "fa_per_h")):
    """Fold-mean test metrics of every (model, size) with fold-stratified cluster-bootstrap CIs."""
    fam = {}
    for r in runs:
        fam.setdefault(f"{r['model']}-{r['size']}", {})[r["fold"]] = r
    return {lab: stratified_bootstrap(rs, n_boot=n_boot, metrics=metrics) for lab, rs in sorted(fam.items())}


def g0b_evidence(runs, sat_limit=0.99, excess_limit=0.05, P=None):
    """Gate G0b (Paderborn). (1) No saturation: the best model's fold-mean test macro-F1 is
    below sat_limit. (2) No splice artefacts (refined on 5 Dec, after the W3 data check and
    before any W4 model result): transient wrong-class entries (left within hold_s) in the
    ctrl_window_s after a control splice, in excess of the model's own transient rate elsewhere,
    are at most excess_limit per control splice - for the best model and for A'. Persistent
    wrong decisions after a splice that joins two bearings are bearing-level errors on an unseen
    bearing: they are reported (they are already in FA/h and macro-F1) but are not artefacts.
    Validation streams join measurements of the same bearing; their alarms are reported too.
    The 'auto' flags are a summary only; the decision is taken by reading the numbers."""
    from . import protocol
    P = P or protocol.PROTOCOL
    fam = {}
    for r in runs:
        fam.setdefault((r["model"], r["size"]), []).append(r)
    rows = []
    for (m, s), rs in sorted(fam.items()):
        st = [e for r in rs for e in r["episode_stats"]]
        d = [r["test_diag"] for r in rs]
        sp = [x for di in d for x in di["ctrl"]]
        n_spl, n_across = len(sp), sum(x["across"] for x in sp)
        tr_in = sum(di["transient_inside"] for di in d)
        h_in, h_else = sum(di["hours_inside"] for di in d), sum(di["hours_elsewhere"] for di in d)
        rate_else = sum(di["transient_elsewhere"] for di in d) / max(h_else, 1e-9)
        vsp = [x for r in rs for x in r["val_diag"]["ctrl"]]
        rows.append(dict(
            model=m, size=s, f1=_mean([r["test"]["macro_f1"] for r in rs]),
            n_splices=n_spl, n_across=n_across,
            ctrl_fa=sum(int(e["ctrl_fa"]) for e in st),
            ctrl_fa_per_splice=sum(int(e["ctrl_fa"]) for e in st) / max(n_spl, 1),
            transient_per_splice=tr_in / max(n_spl, 1),
            transient_expected_per_splice=rate_else * h_in / max(n_spl, 1),
            excess_transient_per_splice=(tr_in - rate_else * h_in) / max(n_spl, 1),
            transient_per_h_elsewhere=rate_else,
            persistent_per_across_splice=sum(x["persistent"] for x in sp if x["across"]) / max(n_across, 1),
            persistent_per_within_splice=(sum(x["persistent"] for x in sp if not x["across"])
                                          / max(n_spl - n_across, 1)) if n_spl > n_across else float("nan"),
            val_alarms_per_splice=sum(x["transient"] + x["persistent"] for x in vsp) / max(len(vsp), 1)))
    best = max(rows, key=lambda r: r["f1"])
    checked = [best] + [r for r in rows if r["model"] == "A'" and r is not best]
    sat_ok = bool(best["f1"] < sat_limit)
    art_ok = bool(all(r["excess_transient_per_splice"] <= excess_limit for r in checked))
    return dict(per_model=rows, best=best, checked=[f"{r['model']}-{r['size']}" for r in checked],
                sat_limit=sat_limit, excess_limit=excess_limit, not_saturated=sat_ok,
                no_splice_artefacts=art_ok, auto_pass=bool(sat_ok and art_ok))


# ---- W6b (6 Dec 2026): the FPGA's integer decision stage, the bearing-and-seed bootstrap, and a
# ---- no-learning baseline. ----
def ema_int(score_list, b=V14["ema_bits"], batch=32):
    """The FPGA's running average on integer scores (popcounts), per class and per stream:
    Z <- Z + s - (Z >> b), with Z = 0 at the start of the stream. Z / 2**b tracks the float
    running average (ema) from above by less than one score unit. Returns int64 arrays."""
    out = []
    for i in range(0, len(score_list), batch):
        part = [np.asarray(s) for s in score_list[i:i + batch]]
        for s in part:
            assert np.issubdtype(s.dtype, np.integer), "ema_int needs integer scores (popcounts)"
        L = [len(s) for s in part]
        T, C = max(L), part[0].shape[1]
        S = np.zeros((T, len(part), C), np.int32)
        for j, s in enumerate(part):
            S[:L[j], j] = s
        Z = np.zeros((len(part), C), np.int64)
        Zs = np.empty((T, len(part), C), np.int64)
        for t in range(T):
            Z += S[t] - (Z >> b)
            Zs[t] = Z
        out += [Zs[:L[j], j].copy() for j in range(len(part))]
    return out


def popcounts(scores, tau):
    """Integer popcounts per class from an integer DWN's scores (popcount / tau)."""
    s = np.asarray(scores, np.float64) * float(tau)
    c = np.rint(s)
    assert s.size == 0 or np.abs(s - c).max() < 1e-3, "these scores are not popcount / tau"
    return c.astype(np.int64)


def binary_counts(counts):
    """(T, C) integer class scores -> (T, 2): [normal, max over the fault classes], as binary_scores."""
    c = np.asarray(counts, np.int64)
    return np.stack([c[:, 0], c[:, 1:].max(axis=1)], axis=1)


def decisions_differ(float_scores, counts, b=V14["ema_bits"]):
    """Samples whose v1.4 decision differs between the float and the integer running average."""
    n = d = 0
    for sf, z in zip([ema(s, b) for s in float_scores], ema_int(counts, b)):
        d += int((np.argmax(sf, axis=1) != np.argmax(z, axis=1)).sum())
        n += len(z)
    return dict(samples=n, differ=d, share=d / max(n, 1))


def _bearing_rows(run, task):
    C = 2 if task == "binary" else 3
    return {b: (int(g["true"]), np.asarray(g["counts"][:C + 1], np.int64))
            for b, g in run[task]["test_diag"]["groups"].items()}


def bearing_bootstrap(runs_a, runs_b=None, task="binary", n_boot=1999, seed=0):
    """Fold-mean test macro-F1 of a (or a - b) with a bearing-and-seed bootstrap.

    runs_a, runs_b: lists over seeds of {fold: run}. Each draw resamples whole test bearings,
    healthy ones included, with replacement within each fold and 3-class stratum (H, IR, OR;
    the same draw for both models), and resamples each model's seeds with replacement. A
    draw's value is the mean over the drawn seeds of the fold-mean macro-F1, computed from the
    summed per-bearing confusion rows (they reproduce the run's test confusion exactly)."""
    from . import protocol
    C = 2 if task == "binary" else 3
    folds = sorted(runs_a[0])
    models = [runs_a] + ([runs_b] if runs_b else [])
    names, strata, M = [], [], []          # per fold: bearing names, strata (index lists), per model (S, nb, C, C+1)
    for f in folds:
        g3 = runs_a[0][f]["three"]["test_diag"]["groups"]
        nm = sorted(g3)
        names.append(nm)
        st = {}
        for i, bname in enumerate(nm):
            st.setdefault(int(g3[bname]["true"]), []).append(i)
        strata.append([np.asarray(st[k]) for k in sorted(st)])
        per_model = []
        for runs in models:
            arr = np.zeros((len(runs), len(nm), C, C + 1), np.int64)
            for s, rs in enumerate(runs):
                rows = _bearing_rows(rs[f], task)
                assert sorted(rows) == nm, "the runs do not share their test bearings"
                for i, bname in enumerate(nm):
                    t, c = rows[bname]
                    arr[s, i, t] = c
            per_model.append(arr)
        M.append(per_model)

    def value(sel, seeds):
        v = []
        for m, sd in enumerate(seeds):
            per_seed = [np.nanmean([protocol.macro_f1(M[fi][m][s][sel[fi]].sum(0)) for fi in range(len(folds))])
                        for s in sd]
            v.append(float(np.mean(per_seed)))
        return v[0] - v[1] if len(v) == 2 else v[0]

    every = [np.arange(len(nm)) for nm in names]
    all_seeds = [np.arange(len(r)) for r in models]
    point = value(every, all_seeds)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        sel = [np.concatenate([g[rng.integers(len(g), size=len(g))] for g in st]) for st in strata]
        sd = [rng.integers(len(r), size=len(r)) for r in models]
        draws.append(value(sel, sd))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    per_fold = []
    for fi in range(len(folds)):
        vv = [float(np.mean([protocol.macro_f1(M[fi][m][s].sum(0)) for s in range(len(models[m]))]))
              for m in range(len(models))]
        per_fold.append(vv[0] - vv[1] if len(vv) == 2 else vv[0])
    per_seed = [[float(np.nanmean([protocol.macro_f1(M[fi][m][s].sum(0)) for fi in range(len(folds))]))
                 for s in range(len(models[m]))] for m in range(len(models))]
    return dict(point=point, ci=[float(lo), float(hi)], excludes_0=bool(lo > 0 or hi < 0), per_fold=per_fold,
                per_seed=per_seed, n_seeds=[len(r) for r in models], n_boot=n_boot)


# No-learning baseline (W6b): a threshold on one trailing-window statistic of the 12-bit codes,
# set on the fold's training measurements, then the same v1.4 decision stage as every model.
BASE_W = 4096                          # 256 ms at 16 kHz, the v1.4 time constant
BASE_FEATURES = ("rms", "env", "kurt")
BASE_VARIANTS = ("one", "speed")       # one threshold, or one per speed (the speed bit Cenv reads)


def window_features(codes, W=BASE_W, env_len=ENV_LEN):
    """Per sample, over the last W samples (fewer at the start): RMS of the codes, mean of the
    16-sample |dx| envelope (the env front end's signal), and kurtosis (central 4th moment over
    the squared variance; 3 for Gaussian noise). Exact integer window sums."""
    x = np.asarray(codes, np.int64)
    T = len(x)
    idx = np.arange(1, T + 1)
    lo = np.maximum(idx - W, 0)
    n = np.minimum(idx, W).astype(np.float64)

    def wsum(v):
        c = np.concatenate([[0], np.cumsum(v)])
        return (c[idx] - c[lo]).astype(np.float64)

    s1, s2, s3, s4 = wsum(x), wsum(x * x), wsum(x ** 3), wsum(x ** 4)
    mu = s1 / n
    m2 = np.maximum(s2 / n - mu ** 2, 1e-12)
    m4 = s4 / n - 4 * mu * s3 / n + 6 * mu ** 2 * s2 / n - 3 * mu ** 4
    return dict(rms=np.sqrt(s2 / n), env=wsum(envelope_np(x, env_len)) / n, kurt=m4 / m2 ** 2)


def best_threshold(v_normal, v_fault):
    """The cut and direction (fault if v > thr, sign +1; or v < thr, sign -1) with the highest
    balanced accuracy on these samples."""
    v = np.concatenate([np.asarray(v_normal, np.float64), np.asarray(v_fault, np.float64)])
    y = np.concatenate([np.zeros(len(v_normal)), np.ones(len(v_fault))])
    o = np.argsort(v, kind="mergesort")
    v, y = v[o], y[o]
    nn, nf = len(v_normal), len(v_fault)
    cf = np.concatenate([[0.0], np.cumsum(y)])              # faults among the i smallest values
    cn = np.arange(len(v) + 1) - cf
    bal = 0.5 * ((nf - cf) / nf + cn / nn)                  # cut before value i, fault above
    ok = np.ones(len(v) + 1, bool)
    ok[1:-1] = v[1:] != v[:-1]
    score = np.where(ok, np.maximum(bal, 1 - bal), -1.0)
    i = int(np.argmax(score))
    edge = lambda j: v[0] - 1.0 if j == 0 else (v[-1] + 1.0 if j == len(v) else 0.5 * (v[j - 1] + v[j]))
    sign = 1 if bal[i] >= 1 - bal[i] else -1
    return dict(thr=float(edge(i)), sign=sign, bal_acc=float(score[i]))


def baseline_thresholds(train, side, W=BASE_W, every=16):
    """Per feature and variant: threshold(s) from the training measurements (full windows only,
    every 16th sample). train: {class: [codes]}, side: {class: [speed bit]}; class 0 = healthy."""
    vals = {k: {0: [], 1: []} for k in BASE_FEATURES}
    spd = {0: [], 1: []}
    for c in sorted(train):
        y = int(c > 0)
        for codes, sp in zip(train[c], side[c]):
            ft = window_features(codes, W)
            for k in BASE_FEATURES:
                vals[k][y].append(ft[k][W - 1::every])
            spd[y].append(np.full(len(ft["rms"][W - 1::every]), int(sp), np.int8))
    spd = {y: np.concatenate(v) for y, v in spd.items()}
    out = {}
    for k in BASE_FEATURES:
        v = {y: np.concatenate(vals[k][y]) for y in (0, 1)}
        one = best_threshold(v[0], v[1])
        per = {}
        for s in (0, 1):
            if (spd[0] == s).any() and (spd[1] == s).any():
                per[s] = best_threshold(v[0][spd[0] == s], v[1][spd[1] == s])
            else:
                per[s] = one
        out[k] = dict(one=one, speed=per)
    return out


def baseline_scores(codes, thr, feature, variant, speed, W=BASE_W, ft=None):
    """(T, 2) scores [0, sign * (feature - threshold)]: the v1.4 stage then decides 'damaged' where
    the running average of the signed distance is above 0. ft: window_features(codes), if known."""
    t = thr[feature]["one"] if variant == "one" else thr[feature]["speed"][int(speed)]
    ft = window_features(codes, W) if ft is None else ft
    g = t["sign"] * (ft[feature] - t["thr"])
    return np.stack([np.zeros(len(g)), g], axis=1).astype(np.float32)


def self_test_w6b(verbose=True):
    """The W6b additions on hand-made and random cases."""
    from . import protocol
    rng = np.random.default_rng(6)
    # integer running average: the recursion, exactly; and within one unit above the float one
    s = [rng.integers(0, 135, size=(n, 3)) for n in (5000, 3000, 1)]
    z = ema_int(s, 12, batch=2)
    for si, zi in zip(s, z):
        Z, ref = np.zeros(3, np.int64), np.empty((len(si), 3), np.int64)
        for t in range(len(si)):
            Z = Z + si[t] - (Z >> 12)
            ref[t] = Z
        assert np.array_equal(zi, ref)
        dev = zi / 4096.0 - ema(si.astype(np.float32), 12).astype(np.float64)
        assert dev.min() > -1e-3 and dev.max() < 1 + 1e-3, (dev.min(), dev.max())
    # ties go to the lower class index (the hardware's comparator), and the commit rule agrees
    tie = np.array([[7, 7, 3], [2, 9, 9], [5, 5, 5]], np.int64)
    assert protocol.commit(tie.astype(np.float64), 0.0, 1).tolist() == [0, 1, 0]
    assert binary_counts(np.array([[3, 1, 4], [5, 9, 2]])).tolist() == [[3, 4], [5, 9]]
    assert popcounts(np.array([[3, 1]]) / 3.86, 3.86).tolist() == [[3, 1]]
    dd = decisions_differ([si.astype(np.float32) for si in s], s)
    assert dd["samples"] == 8001 and 0 <= dd["differ"] < 8001 * 0.05
    # window features against direct formulas
    x = rng.integers(-300, 300, 9000)
    ft = window_features(x, W=1000)
    for t in (0, 10, 999, 1000, 4567, 8999):
        w = x[max(0, t - 999):t + 1].astype(np.float64)
        e = envelope_np(x)[max(0, t - 999):t + 1]
        mu, var = w.mean(), w.var()
        assert abs(ft["rms"][t] - np.sqrt((w ** 2).mean())) < 1e-6 * max(1.0, ft["rms"][t])
        assert abs(ft["env"][t] - e.mean()) < 1e-6 * max(1.0, ft["env"][t])
        if var > 0:
            assert abs(ft["kurt"][t] - ((w - mu) ** 4).mean() / var ** 2) < 1e-6 * max(1.0, ft["kurt"][t])
    g = window_features(rng.normal(0, 200, 200000).round().astype(np.int64))["kurt"][BASE_W:]
    assert 2.7 < np.median(g) < 3.3                       # Gaussian noise: kurtosis about 3
    # thresholds: the separating cut, both directions, and ties
    bt = best_threshold([1, 2, 3], [5, 6, 7])
    assert bt == dict(thr=4.0, sign=1, bal_acc=1.0)
    bt = best_threshold([5, 6, 7], [1, 2, 3])
    assert bt["sign"] == -1 and bt["thr"] == 4.0 and bt["bal_acc"] == 1.0
    assert best_threshold([1, 1, 1], [1, 1, 1])["bal_acc"] == 0.5
    tr = {0: [rng.normal(0, 50, 20000).round().astype(np.int64) for _ in range(2)],
          1: [rng.normal(0, 150, 20000).round().astype(np.int64) for _ in range(2)]}
    th = baseline_thresholds(tr, {0: [0, 1], 1: [0, 1]})
    assert th["rms"]["one"]["sign"] == 1 and 50 < th["rms"]["one"]["thr"] < 150 and th["rms"]["one"]["bal_acc"] > 0.99
    sc = baseline_scores(tr[1][0], th, "rms", "speed", 1)
    assert sc.shape == (20000, 2) and (sc[BASE_W:, 1] > 0).mean() > 0.99
    # bearing-and-seed bootstrap: point = fold mean of the run's own F1; one seed, a = b -> 0
    def fake(f, seed, swap=False):
        g = {}
        for bname, t3, good in (("K001", 0, 90), ("K002", 0, 60 if swap else 95), ("KI01", 1, 80), ("KA01", 2, 70)):
            t2 = int(t3 > 0)
            g[bname] = (t3, t2, good)
        r = {}
        for task, C in (("binary", 2), ("three", 3)):
            groups = {}
            cm = np.zeros((C, C + 1), np.int64)
            for bname, (t3, t2, good) in g.items():
                t = t2 if task == "binary" else t3
                c = np.zeros(C + 1, np.int64)
                c[t] = good + seed
                c[(t + 1) % C] = 100 - good
                groups[bname] = dict(true=t, counts=c.tolist())
                cm[t] += c
            r[task] = dict(test_diag=dict(groups=groups), test=dict(macro_f1=protocol.macro_f1(cm)))
        return r
    A = [{f: fake(f, s) for f in range(3)} for s in range(3)]
    B = [{f: fake(f, s, swap=True) for f in range(3)} for s in range(2)]
    one = bearing_bootstrap(A[:1], task="three", n_boot=50)
    assert abs(one["point"] - A[0][0]["three"]["test"]["macro_f1"]) < 1e-12
    same = bearing_bootstrap(A[:1], A[:1], task="binary", n_boot=50)
    assert same["point"] == 0 and same["ci"] == [0.0, 0.0]
    diff = bearing_bootstrap(A, B, task="binary", n_boot=200)
    want = np.mean([A[s][0]["binary"]["test"]["macro_f1"] for s in range(3)]) - \
        np.mean([B[s][0]["binary"]["test"]["macro_f1"] for s in range(2)])
    assert abs(diff["point"] - want) < 1e-12 and diff["point"] > 0 and diff["ci"][0] <= diff["point"] <= diff["ci"][1]
    assert diff["n_seeds"] == [3, 2] and len(diff["per_fold"]) == 3 and len(diff["per_seed"][0]) == 3
    if verbose:
        print("W6b helpers self-test: PASS (integer running average, bootstrap, no-learning baseline)")
    return True


def self_test(verbose=True):
    rng = np.random.default_rng(0)
    R = receptive_field()
    assert R == 683 and delays_a(R)[0] == 0 and delays_a(R)[-1] == R - 1 and len(delays_a(R)) == 36
    # thresholds: strictly increasing half-integers
    thr = thermometer_thresholds([rng.integers(-40, 40, 5000), np.zeros(3000)], 32)
    assert np.all(np.diff(thr) > 0) and np.all((thr - 0.5) % 1 == 0)
    # balanced mapping: shape, range, every input used
    m = balanced_mapping(96, 128, 6, 0)
    assert m.shape == (128, 6) and m.dtype == np.int32 and set(np.unique(m)) == set(range(96))
    # chunk plan + a causal NumPy model: chunked inference equals one pass
    x = rng.normal(size=1000)
    Rt = 17
    def causal_sum(seg):          # output t = sum of the last Rt inputs (valid)
        c = np.concatenate([[0.0], np.cumsum(seg)])
        return c[Rt:] - c[:-Rt]
    xpad = np.concatenate([np.zeros(Rt - 1), x])
    full = causal_sum(xpad)
    part = np.concatenate([causal_sum(xpad[lo:hi]) for (s, e, lo, hi) in chunk_plan(len(x), 97, Rt)])
    assert np.allclose(full, part) and len(full) == len(x)
    # pool reference: slot layout
    h = rng.integers(0, 2, (1, 10, 3)).astype(np.float32)
    p = pool_np(h, (0, 2))
    assert np.array_equal(p[0, 0, 3:6], h[0, 0, :]) and np.array_equal(p[0, 0, 0:3], h[0, 2, :])
    # chain cost rules
    assert chain_cost([1, 2]) == (2, 0, 2)
    assert chain_cost([4, 8]) == (0, 2, 8)              # two taps in the first segment
    assert chain_cost([64, 128]) == (0, 4, 128)         # one tap in segments 2 and 4
    assert chain_cost([256, 512]) == (0, 16, 512)
    assert chain_cost([0]) == (0, 0, 0)
    # taps_from_pool + dwn_cost on a tiny two-layer example
    m1 = np.array([[0, 5], [3, 1]], np.int32)           # n_src=3, delays (0, 40): slots 3-5 delayed
    c = dwn_cost([dict(mapping=m1, delays=(0, 40), n_src=3, width=2),
                  dict(mapping=np.array([[0, 1]], np.int32), delays=(0,), n_src=2, width=1)])
    assert c["srl"] == 2 * 2 and c["bit_steps"] == 80 and c["lut_nodes"] == 3 and c["lut_eq"] == 3 + 1 + 4
    e = cnn_cost(16)
    assert e["macs_per_sample"] == 48 + 4 * 768 + 64
    # vectorised pool == loop reference
    h = rng.integers(0, 2, (2, 60, 5)).astype(np.uint8)
    for dl in [(0, 1, 2), (0, 4, 8), (0, 3, 7, 20), delays_a(30)]:
        assert np.array_equal(pool_np(h, dl), _pool_loop(h, dl))
    # LUT addressing, both bit orders
    tab = np.zeros((1, 64), np.uint8)
    tab[0, 1] = 1
    eye = np.eye(6, dtype=np.uint8)
    mp = np.arange(6)[None, :]
    assert lut_eval_np(eye, mp, tab, False)[:, 0].tolist() == [1, 0, 0, 0, 0, 0]
    assert lut_eval_np(eye, mp, tab, True)[:, 0].tolist() == [0, 0, 0, 0, 0, 1]
    # integer reference of a two-layer streamed DWN against a brute-force loop
    for msb in (False, True):
        thr = np.array([-50.5, -0.5, 20.5, 80.5], np.float32)
        D1, w1, w2, k = (0, 1, 3), 12, 8, 4
        m1 = balanced_mapping(4 * len(D1), w1, 6, rng)
        m2 = balanced_mapping(w1, w2, 6, rng)
        t1 = rng.integers(0, 2, (w1, 64)).astype(np.uint8)
        t2 = rng.integers(0, 2, (w2, 64)).astype(np.uint8)
        ex = dict(thr=thr, n_classes=k, tau=1.0, msb_first=msb, R=4,
                  layers=[dict(delays=D1, n_src=4, mapping=m1, table=t1, width=w1),
                          dict(delays=(0,), n_src=w1, mapping=m2, table=t2, width=w2)])
        codes = rng.integers(-120, 120, 40)
        got = dwn_forward_np(ex, codes)
        h0 = (codes[:, None] > thr[None, :]).astype(int)
        def addr(bits, msb_first):
            return sum(b << (5 - l if msb_first else l) for l, b in enumerate(bits))
        for t in range(3, 40):
            h1 = [t1[j, addr([h0[t - D1[sl // 4], sl % 4] for sl in m1[j]], msb)] for j in range(w1)]
            h2 = [t2[j, addr([h1[i] for i in m2[j]], msb)] for j in range(w2)]
            assert got[t - 3].tolist() == [sum(h2[c * 2:(c + 1) * 2]) for c in range(k)]
    # export round trip
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        save_export(os.path.join(d, "x.npz"), ex)
        ex2 = load_export(os.path.join(d, "x.npz"))
    assert np.array_equal(dwn_forward_np(ex2, codes), got)
    # interpolation of A' F1 at C's cost
    assert abs(interp_at([(2000, 0.6), (4000, 0.7)], 2000 * 2 ** 0.5)[0] - 0.65) < 1e-12
    assert interp_at([(2000, 0.6), (4000, 0.7)], 1000) == (0.6, "below range")
    # G0 evidence on synthetic runs (episodes built like the protocol self-test)
    from . import protocol
    T, t1_, t_on, t3 = 60000, 18000, 30000, 45000
    y = np.zeros(T, np.int8)
    y[t_on:] = 2
    ev = [(t1_, "control", 0, 0), (t_on, "onset", 0, 2), (t3, "control", 2, 2)]
    srcs = [(1001, 0, 1), (2001, 0, 1), (3001, 0, 1), (3002, 0, 1)]   # H|H across, F|F within
    def run(f, model, size, lag, cost):
        stats, cs = [], []
        for i in range(6):
            c = np.zeros(T, np.int64)
            c[t_on + lag + 10 * i:] = 2
            if model == "E":                   # a short wrong blip right after the H|H splice
                c[t1_ + 100:t1_ + 400] = 1
            stats.append(protocol.episode_metrics(c, y, ev, 4))
            cs.append(c)
        eps = [dict(y=y, events=ev, sources=srcs)] * 6
        dg = run_diagnostics(cs, eps, protocol.PROTOCOL, n_classes=4)
        return dict(fold=f, model=model, size=size, test=protocol.aggregate(stats), cost=cost,
                    episode_stats=stats_to_json(stats), clusters=[0, 0, 1, 1, 2, 2],
                    test_diag=dg, val_diag=dg)
    runs = []
    for f in (0, 1):
        runs += [run(f, "A'", "S", 9000, dict(lut_eq=2000)), run(f, "A'", "M", 8000, dict(lut_eq=4000)),
                 run(f, "C", "S", 500, dict(lut_eq=2500)), run(f, "C", "M", 400, dict(lut_eq=5000)),
                 run(f, "E", "S", 900, dict(macs_per_sample=3184)),
                 run(f, "E", "M", 800, dict(macs_per_sample=12512))]
    assert chain_cost([32]) == (0, 1, 32) and chain_cost([10, 32]) == (0, 1, 32)       # Q + Q31
    assert chain_cost([10, 20]) == (0, 2, 20) and chain_cost([10, 20, 32]) == (0, 2, 32)
    assert chain_cost([32, 64]) == (0, 2, 64) and chain_cost([40, 64]) == (0, 2, 64)
    assert chain_cost([1, 2, 3]) == (2, 1, 3)
    shared = taps_from_pool(np.full((4, 6), 1 * 32 + 5), (0, 32), 32)    # 4 LUTs read (bit 5, 32)
    assert taps_cost(shared) == dict(ff=0, srl=1, bit_steps=32, n_taps=1)
    assert log_delays(36, 683)[0] == 0 and log_delays(36, 683)[-1] == 682 and len(log_delays(96, 683)) == 96
    assert len(set(log_delays(192, 683))) == 192 and log_delays(700, 683) == tuple(range(683))
    assert d_candidates(1) == (0, 1, 2) and d_candidates(16) == tuple(range(0, 33, 4))
    rt = random_taps(64, np.random.default_rng(0))
    assert rt[0] == 0 and 0 < rt[1] < rt[2] <= 128 and random_taps(1, np.random.default_rng(0)) == (0, 1, 2)
    u = np.zeros((4, 2), bool)
    u[1, 0] = True                                       # bit 0 tapped at 40; delays (2, 40, 50, 64)
    a_, s_ = marginal_tap_costs(u, (2, 40, 50, 64))
    assert s_[1, 0] == 2 and a_[2, 0] == 1 and a_[3, 0] == 0 and a_[0, 0] == 0   # 50: 2nd mid tap; 64: Q31
    assert a_[1, 1] == 2 and a_[3, 1] == 2 and s_[:, 1].sum() == 0
    rng_t = np.random.default_rng(5)
    for trial in range(30):                              # fast == reference on random tap sets
        dl = tuple(sorted(rng_t.choice(np.arange(0, 300), size=40, replace=False).tolist()))
        uu = rng_t.random((40, 3)) < rng_t.choice([0.05, 0.2, 0.6])
        a1, s1 = marginal_tap_costs(uu, dl)
        a2, s2 = marginal_tap_costs_fast(uu, dl)
        assert np.array_equal(a1, a2) and np.array_equal(s1, s2), trial
    e = envelope_np(np.array([0, 3, 1, 1, -2], np.int16), env_len=2)
    assert e.tolist() == [0, 3, 5, 2, 3]                       # |d| = 0,3,2,0,3; sums of 2
    sb = source_bits_np(np.array([5, -5, 9]), FE_PHYS, np.array([0.5]), np.array([2.5]), speed=1)
    assert sb.tolist() == [[1, 1, 1], [0, 1, 1], [1, 1, 1]] and fe_n_src(FE_PHYS, 32) == 65
    assert fe_skip(FE_RAW) == 0 and fe_skip(FE_PHYS) == 16 and speed_bit("N09_M07_F10") == 1 and speed_bit(0) == 0
    fp = fault_periods()
    assert 205 < fp["BPFO@1500"] < 212 and 127 < fp["BPFI@1500"] < 131 and 345 < fp["BPFO@900"] < 352
    pa = period_alignment([129, 209, 418, 300], 683)
    assert pa["n"] == 4 and pa["hits"] == 3 and 0 < pa["expected"] < 1 and 0 <= pa["p_local"] <= 1
    assert abs(_poisson_binomial_sf(2, [0.5, 0.5, 0.5]) - 0.5) < 1e-12 and _poisson_binomial_sf(0, [0.3]) == 1.0
    from scipy.stats import binom as _binom
    assert abs(_poisson_binomial_sf(3, [0.2] * 10) - _binom.sf(2, 10, 0.2)) < 1e-12
    allp = period_alignment(range(1, 683), 683)               # every delay: exactly the uniform rate
    assert allp["share"] == allp["expected"] and allp["p"] > 0.4
    cen = _period_centers(683)
    on = [int(round(c)) for c in cen]
    off = [int(round(c * 1.12)) for c in cen if c * 1.12 < 682]
    assert period_alignment(on, 683)["p_local"] < 0.01 < period_alignment(off, 683)["p_local"]
    pp = period_alignment_pooled([on, off], 683)
    po, pf = period_alignment(on, 683), period_alignment(off, 683)
    assert pp["n"] == po["n"] + pf["n"] and pp["hits"] == po["hits"] + pf["hits"] and po["hits"] == po["n"]
    prof = period_profile(on, 683, (0.9, 1.0, 1.1))
    assert prof[1] == 1.0 and prof[0] < 1 and prof[2] < 1
    # static speed bit: its taps are free; envelope comparators are charged per used bit
    m0 = np.array([[0, 64, 64 + 65, 33, 65 + 33, 2 * 65 + 64]])   # (out 1, n 6) slots of 3 delays x 65 sources
    lay = [dict(mapping=m0, delays=(0, 40, 90), n_src=65, width=3), dict(mapping=np.zeros((3, 6), int), delays=(0,), n_src=3, width=3)]
    cst = dwn_cost(lay, fe=FE_PHYS)
    assert cst["env_bits_used"] == 1 and cst["fe_luts"] == FE_COST["env"]["lut"] + FE_COST["env"]["cmp_lut"]
    assert cst["srl"] == FE_COST["env"]["srl"] + chain_cost({40})[1] and cst["n_taps"] == 1   # bit 33 @ 40; speed @ 0
    assert dwn_cost(lay[:1] * 0 + [dict(lay[0], mapping=np.array([[0, 1, 2, 3, 4, 5]]))] + lay[1:], fe=FE_PHYS)["fe_luts"] == 0
    assert source_group(FE_PHYS, 32) == dict(raw=list(range(32)), env=list(range(32, 64)), speed=[64])
    ex_t = dict(thr=np.zeros(32), fe=FE_PHYS, layers=[dict(mapping=m0, delays=np.array([0, 40, 90]), n_src=65)])
    assert tap_delays(ex_t, "env") == [40] and tap_delays(ex_t, "raw") == [] and tap_delays(ex_t, "speed") == [40, 90]
    assert cnn_cost(16, in_ch=3)["macs_per_sample"] == cnn_cost(16)["macs_per_sample"] + 2 * 16 * 3
    cs = CropSampler({0: [np.arange(50)], 1: [np.arange(60), np.arange(10)]}, 20, 2, seed=0,
                     side_by_class={0: [1], 1: [0, 1]})
    xb, yb, sb2 = cs.batch()
    assert xb.shape == (4, 20) and sb2.tolist() == [1, 1, 0, 0]
    z = ema(np.ones((50, 2), np.float32), 2)
    assert np.isclose(z[0, 0], 0.25) and np.isclose(z[1, 0], 0.4375) and ema(z, 0) is not None
    sb = binary_scores(np.array([[3, 1, 5], [4, 2, 1]], np.float32))
    assert sb.tolist() == [[3, 5], [4, 2]]
    be = binary_episode(dict(y=np.array([0, 0, 2, 3]), events=[(2, "onset", 0, 2), (3, "control", 2, 3)], cluster=1))
    assert be["y"].tolist() == [0, 0, 1, 1] and be["events"] == [(2, "onset", 0, 1), (3, "control", 1, 1)]
    assert V14 == dict(ema_bits=12, theta=0.0, k=1)
    rows13 = [dict(macro_f1=0.80, fa_per_h=900.0, miss_rate=0.0, median_delay_s=0.01, false_alarms=9),
              dict(macro_f1=0.795, fa_per_h=50.0, miss_rate=0.0, median_delay_s=0.05, false_alarms=1),
              dict(macro_f1=0.70, fa_per_h=0.0, miss_rate=0.2, median_delay_s=0.2, false_alarms=0)]
    assert select_operating_point_v13(rows13)["fa_per_h"] == 50.0           # near-tie -> stable
    assert select_operating_point_v13(rows13, tol=0.0)["fa_per_h"] == 900.0
    pc = paired_compare(runs, ("C", "S"), ("A'", "S"), n_boot=50)
    assert len(pc["per_fold"]) == 2 and pc["folds_a_higher"] == 2
    assert pc["pooled"]["n_clusters"] == [3, 3] and abs(pc["pooled"]["point"]["macro_f1"] - pc["mean_diff"]["macro_f1"]) < 1e-12
    lo, hi = pc["pooled"]["ci"]["macro_f1"]
    assert lo <= pc["pooled"]["point"]["macro_f1"] <= hi
    cis = model_cis(runs, n_boot=20)
    assert set(cis) == {"A'-S", "A'-M", "C-S", "C-M", "E-S", "E-M"}
    gb = g0b_evidence(runs)
    assert gb["best"]["model"] in ("C", "A'", "E") and isinstance(gb["auto_pass"], bool)
    assert gb["best"]["n_splices"] == 2 * 6 * 2 and gb["not_saturated"] is False   # all F1 = 1 here
    e = {(r["model"], r["size"]): r for r in gb["per_model"]}[("E", "S")]
    assert e["transient_per_splice"] == 0.5 and e["n_across"] == 12 and e["persistent_per_across_splice"] == 0
    assert e["persistent_per_within_splice"] == 0 and e["excess_transient_per_splice"] == 0.5
    d0 = runs[0]["test_diag"]
    assert d0["groups"]["3"]["true"] == 2 and d0["groups"]["1"]["recall"] == 1.0
    assert all(SIZES_PU[k][s].get("w2", SIZES_PU[k][s].get("head", 3)) % 3 == 0
               for k in ("A'", "A", "C") for s in ("S", "M"))
    g = g0_evidence(runs, n_boot=50)
    assert set(g["criterion_1"]) == {"S", "M"} and g["criterion_2"]["best_C"] in ("S", "M")
    assert len(g["paired"]) == 2 * 2 + 2
    import json
    json.loads(json.dumps(jsonable(g)))
    self_test_w6b(verbose=False)
    if verbose:
        print("pilot helpers self-test: PASS (R = %d, %d A' delays)" % (R, len(delays_a(R))))
    return True
