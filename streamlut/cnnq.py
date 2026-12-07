"""Week 9: the causal CNN baseline (models.CausalCNN, E-S and Eenv) in fixed point, for the FPGA
comparison with the LUT networks on the same chips.

Float model, per output sample of a stream padded with R-1 zero codes: inputs x / scale (raw),
e / scale_env (the 16-sample envelope) and the speed bit; five valid dilated Conv1d layers
(kernel 3, dilations 1, 4, 16, 64, 256) with ReLU; a 1x1 output layer (logits).

Fixed point (post-training, no retraining):
- weights: wbits-bit signed, a power-of-two scale per output channel; the first layer's weights
  absorb the input scales and act directly on the integer code, envelope and speed bit;
- activations: abits-bit unsigned (after ReLU), a power-of-two scale per layer, calibrated on
  training data (a high percentile of the float activations);
- biases at the accumulator's scale; 64-bit accumulators;
- requantisation: round half up, shift, clamp to [0, 2^abits - 1] (which is also the ReLU);
- the output layer keeps one scale for all classes, so the argmax is unchanged, and returns
  integer scores, which go through the same integer decision stage as the LUT networks.
Every operation is an integer one: `int_forward` (whole streams, vectorised) and `step` (one sample
at a time with delay lines, the structure of the C++ for Vitis HLS) give identical numbers, and the
generated C++ (cnn_hls.py) is checked against them.
"""
from __future__ import annotations

import numpy as np

from . import pilot_np as pn


# ----------------------------------------------------------------------------- the float model
def params_from_state(sd, fe, scale, scale_env=1.0, dilations=pn.DILATIONS):
    """Float parameters of a CausalCNN from its state_dict (torch tensors or arrays)."""
    arr = lambda v: np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v, np.float64)
    convs = []
    for i, d in enumerate(dilations):
        convs.append(dict(W=arr(sd[f"convs.{i}.weight"]), b=arr(sd[f"convs.{i}.bias"]), d=int(d)))
    W_out = arr(sd["out.weight"])
    W_out = W_out.reshape(W_out.shape[0], W_out.shape[1])
    fe = pn.fe_norm(fe)
    gains = ([1.0 / float(scale)] if fe["raw"] else []) + ([1.0 / float(scale_env)] if fe["env"] else []) \
        + ([1.0] if fe["speed"] else [])
    assert convs[0]["W"].shape[1] == len(gains), "input channels do not match the front end"
    skip = pn.fe_skip(fe)
    R = 1 + 2 * sum(int(d) for d in dilations) + skip
    return dict(convs=convs, W_out=W_out, b_out=arr(sd["out.bias"]), fe=fe, gains=np.asarray(gains),
                skip=skip, R=R, n_classes=int(W_out.shape[0]), channels=int(convs[0]["W"].shape[0]))


def features(codes, fe, R, speed=0):
    """Integer inputs of the first layer on the stream padded with R-1 zero codes, after the
    envelope warm-up is skipped: (n_in, len(codes) + R - 1 - skip), int64."""
    fe = pn.fe_norm(fe)
    x = np.concatenate([np.zeros(R - 1, np.int64), np.asarray(codes, np.int64)])
    rows = []
    if fe["raw"]:
        rows.append(x)
    if fe["env"]:
        rows.append(pn.envelope_np(x, fe["env_len"]))
    if fe["speed"]:
        rows.append(np.full(len(x), int(speed), np.int64))
    return np.stack(rows)[:, pn.fe_skip(fe):]


def _taps(h, d):
    """(C, L) -> (L - 2d, 3C): columns [h[:, t], h[:, t + d], h[:, t + 2d]] per output t, tap-major
    (k = 0, 1, 2), each block channel-major; k = 2 is the newest sample."""
    L = h.shape[1] - 2 * d
    return np.concatenate([h[:, k * d:k * d + L].T for k in range(3)], axis=1)


def _wmat(W):
    """(O, C, 3) -> (3C, O) matching _taps' column order."""
    O, C, K = W.shape
    return np.transpose(W, (2, 1, 0)).reshape(K * C, O)


def float_forward(P, codes, speed=0, keep=False):
    """Logits (T, K) of the float model, as models.stream_scores computes them; keep=True also
    returns every layer's activations (for calibration)."""
    h = features(codes, P["fe"], P["R"], speed).astype(np.float64) * P["gains"][:, None]
    acts = []
    for L in P["convs"]:
        h = np.maximum(_taps(h, L["d"]) @ _wmat(L["W"]) + L["b"][None, :], 0.0).T
        acts.append(h)
    out = (h.T @ P["W_out"].T) + P["b_out"][None, :]
    return (out, acts) if keep else out


# ----------------------------------------------------------------------------- quantisation
def calibrate(P, streams, pct=99.99):
    """Per-layer activation level (the pct-th percentile of the positive float activations) on
    training streams [(codes, speed)]."""
    vals = [[] for _ in P["convs"]]
    for codes, sp in streams:
        _, acts = float_forward(P, codes, sp, keep=True)
        for i, a in enumerate(acts):
            v = a[a > 0]
            if v.size:
                vals[i].append(np.random.default_rng(i).choice(v, min(v.size, 200_000), replace=False))
    return [float(np.percentile(np.concatenate(v), pct)) if v else 1.0 for v in vals]


def _exp_for(maxabs, qmax):
    """Largest e with maxabs * 2^e <= qmax."""
    if maxabs <= 0:
        return 0
    return int(np.floor(np.log2(qmax / maxabs)))


def quantize(P, levels, wbits=8, abits=8, per_channel=True):
    """Fixed-point CNN: integer weights, biases and shifts. levels: calibrate()'s per-layer levels.
    Weights get one exponent per output channel (per_channel=True) or per layer; each output
    channel's requantisation is then a constant right shift (>= 0: the layer's activation exponent
    is lowered if a channel would need a left shift)."""
    qmax, amax = (1 << (wbits - 1)) - 1, (1 << abits) - 1
    f = [min(_exp_for(lv, amax), 30) for lv in levels]          # activation exponents per layer
    # inputs shifted left so that each has about the same spread (std ~ 2^12): the first layer's
    # weights then keep the trained network's relative sizes
    in_shift = np.clip(np.rint(np.log2(4096.0 * P["gains"])), 0, 20).astype(np.int64)
    layers, f_in = [], None
    for i, L in enumerate(P["convs"]):
        W = L["W"] * ((P["gains"] / 2.0 ** in_shift)[None, :, None] if i == 0 else 1.0)
        if per_channel:
            e = np.array([_exp_for(np.abs(W[o]).max(), qmax) for o in range(W.shape[0])])
        else:
            e = np.full(W.shape[0], _exp_for(np.abs(W).max(), qmax))
        base = 0 if i == 0 else f_in
        f[i] = int(min(f[i], int(e.min()) + base))               # every shift e + f_in - f_out >= 0
        Q = np.rint(W * (2.0 ** e)[:, None, None]).astype(np.int64)
        acc_exp = e + base                                       # accumulator units: 2^-acc_exp
        B = np.rint(L["b"] * 2.0 ** acc_exp).astype(np.int64)
        sh = acc_exp - f[i]
        assert sh.min() >= 0
        layers.append(dict(Q=Q, B=B, sh=sh.astype(np.int64), d=L["d"], acc_exp=acc_exp))
        f_in = f[i]
    eo = _exp_for(np.abs(P["W_out"]).max(), qmax)
    Qo = np.rint(P["W_out"] * 2.0 ** eo).astype(np.int64)
    Bo = np.rint(P["b_out"] * 2.0 ** (eo + f_in)).astype(np.int64)
    osh = max(0, int(eo + f_in) - 16)                            # scores in units of 2^-16 at most: 32 bits
    for L in layers:
        assert np.abs(L["Q"]).max() <= qmax
    return dict(layers=layers, Qo=Qo, Bo=Bo, osh=osh, out_exp=int(eo + f_in) - osh, f=f, wbits=wbits, abits=abits, amax=amax,
                in_shift=in_shift,
                fe=P["fe"], R=P["R"], skip=P["skip"], n_in=int(P["convs"][0]["W"].shape[1]),
                channels=P["channels"], n_classes=P["n_classes"])


def rq(v, s):
    """Round half up and shift right by s (left by -s), per channel: v (..., O) int64, s (O,)."""
    v = np.asarray(v, np.int64)
    s = np.broadcast_to(np.asarray(s, np.int64), v.shape)
    pos = s > 0
    out = np.where(pos, (v + np.where(pos, np.left_shift(1, np.maximum(s - 1, 0)), 0)) >> np.maximum(s, 0),
                   np.left_shift(v, np.maximum(-s, 0)))
    return out


def _exact_matmul(X, W):
    """Integer matmul through float64 BLAS; exact while every partial sum stays below 2^53."""
    bound = float(np.abs(X).max(initial=0)) * float(np.abs(W).sum(axis=0).max(initial=0))
    assert bound < 2.0 ** 52, "float64 product would not be exact"
    return np.rint(X.astype(np.float64) @ W.astype(np.float64)).astype(np.int64)


def int_forward(Q, codes, speed=0, keep=False):
    """Integer scores (T, K) of the fixed-point CNN on one stream (padded with R-1 zero codes)."""
    h = features(codes, Q["fe"], Q["R"], speed) << Q["in_shift"][:, None]
    acts = []
    for L in Q["layers"]:
        acc = _exact_matmul(_taps(h, L["d"]), _wmat(L["Q"])) + L["B"][None, :]
        h = np.clip(rq(acc, L["sh"][None, :]), 0, Q["amax"]).T
        acts.append(h)
    out = rq(_exact_matmul(h.T, Q["Qo"].T) + Q["Bo"][None, :], Q["osh"])
    assert np.abs(out).max(initial=0) < 2 ** 31, "scores must fit 32 bits"
    return (out, acts) if keep else out


def reference(Q, codes, speed=0):
    """What the hardware outputs for one stream: integer scores, running averages, decisions."""
    s = int_forward(Q, codes, speed)
    z = pn.ema_int([s], 12)[0]
    dec = np.argmax(z, axis=1)
    if s.shape[1] == 3:
        zb = pn.ema_int([pn.binary_counts(s)], 12)[0]
        dec2 = (zb[:, 1] > zb[:, 0]).astype(np.int64)
    else:
        dec2 = dec.copy()
    return dict(s=s, z=z, dec=dec, dec2=dec2)


# ----------------------------------------------------------------------------- one sample at a time
class Stepper:
    """The hardware's structure in Python: per sample, the envelope, each layer's two delay lines
    of depth d (taps now, d and 2d back), the MACs, requantisation, the output layer and the
    integer decision stage. State persists across streams (pre-roll as for the LUT cores)."""

    def __init__(self, Q):
        self.Q = Q
        C = Q["channels"]
        self.env_len = Q["fe"]["env_len"]
        self.xprev, self.ah, self.esum = 0, [0] * self.env_len, 0
        n_in = Q["n_in"]
        self.lines = []
        for i, L in enumerate(Q["layers"]):
            c = n_in if i == 0 else C
            self.lines.append(dict(b1=np.zeros((L["d"], c), np.int64), b2=np.zeros((L["d"], c), np.int64), p=0))
        self.z = np.zeros(Q["n_classes"], np.int64)
        self.zb = np.zeros(2, np.int64)

    def step(self, code, first, speed):
        Q, fe = self.Q, self.Q["fe"]
        code = int(code)
        inp = []
        if fe["raw"]:
            inp.append(code)
        if fe["env"]:
            a = abs(code - self.xprev)
            self.esum += a - self.ah[-1]
            self.ah = [a] + self.ah[:-1]
            inp.append(self.esum)
        self.xprev = code
        if fe["speed"]:
            inp.append(int(speed))
        x = np.array(inp, np.int64) << Q["in_shift"]
        for L, ln in zip(Q["layers"], self.lines):
            p = ln["p"]
            x1, x2 = ln["b1"][p].copy(), ln["b2"][p].copy()
            ln["b2"][p], ln["b1"][p] = x1, x
            ln["p"] = (p + 1) % L["d"]
            taps = np.stack([x2, x1, x], axis=1)                 # (C, 3): k = 0 oldest, 2 newest
            acc = L["B"] + np.einsum("ock,ck->o", L["Q"], taps)
            x = np.clip(rq(acc, L["sh"]), 0, Q["amax"])
        s = rq(Q["Bo"] + Q["Qo"] @ x, Q["osh"])
        if first:
            self.z = s.copy()
        else:
            self.z = self.z + s - (self.z >> 12)
        sb = np.array([s[0], s[1:].max()]) if len(s) == 3 else s
        if first:
            self.zb = sb.copy()
        else:
            self.zb = self.zb + sb - (self.zb >> 12)
        dec = int(np.argmax(self.z))
        dec2 = int(self.zb[1] > self.zb[0]) if len(s) == 3 else dec
        return s, dec, dec2


def stimulus(R, streams):
    """As rtl.stimulus: each stream after R-1 marked zero codes; first = its first real sample."""
    from .rtl import stimulus as st
    return st(R, streams)


# ----------------------------------------------------------------------------- self-test
def random_params(rng, fe, channels=4, n_classes=3, dilations=(1, 4, 16), scale=300.0, scale_env=3000.0):
    fe = pn.fe_norm(fe)
    n_in = int(fe["raw"]) + int(fe["env"]) + int(fe["speed"])
    sd, c = {}, n_in
    for i, _ in enumerate(dilations):
        sd[f"convs.{i}.weight"] = rng.normal(0, 0.6, (channels, c, 3))
        sd[f"convs.{i}.bias"] = rng.normal(0, 0.2, channels)
        c = channels
    sd["out.weight"] = rng.normal(0, 0.5, (n_classes, channels, 1))
    sd["out.bias"] = rng.normal(0, 0.1, n_classes)
    return params_from_state(sd, fe, scale, scale_env, dilations)


def self_test(verbose=True):
    """int16 tracks the float model closely; int8 is coarser but sane; the one-sample Stepper
    (the C++ structure) equals the vectorised integer model on several streams with pre-roll,
    raw and envelope + speed, 3 and 2 classes; rq matches the formula."""
    rng = np.random.default_rng(3)
    assert rq(np.array([5, -5, 6, 7]), np.array([1, 1, 2, -1])).tolist() == [3, -2, 2, 14]
    for fe, K in ((pn.FE_RAW, 3), (pn.FE_PHYS, 3), (pn.FE_RAW, 2)):
        P = random_params(rng, fe, n_classes=K)
        streams = [(rng.integers(-500, 500, int(rng.integers(300, 600))), int(rng.integers(0, 2))) for _ in range(3)]
        streams[1] = (np.full(250, 420), 1 - streams[0][1])
        levels = calibrate(P, streams)
        for wbits, abits, tol in ((16, 16, 0.002), (8, 8, 0.1)):
            Q = quantize(P, levels, wbits, abits)
            for codes, sp in streams:
                fl = float_forward(P, codes, sp)
                it = int_forward(Q, codes, sp) / 2.0 ** Q["out_exp"]
                err = np.abs(fl - it).max() / max(np.abs(fl).max(), 1e-9)
                assert err < tol, (fe, wbits, err)
        # the one-sample structure = the vectorised model, state carried across streams
        Q = quantize(P, levels, 8, 8)
        stim = stimulus(Q["R"], streams)
        stp = Stepper(Q)
        got = [stp.step(c, f, s) for c, f, s in zip(stim["code"], stim["first"], stim["speed"])]
        keep = stim["mark"] == 0
        s_got = np.array([g[0] for g in got])[keep]
        refs = [reference(Q, c, sp) for c, sp in streams]
        s_ref = np.concatenate([r["s"] for r in refs])
        assert np.array_equal(s_got, s_ref), (fe, "scores")
        assert np.array_equal(np.array([g[1] for g in got])[keep], np.concatenate([r["dec"] for r in refs]))
        assert np.array_equal(np.array([g[2] for g in got])[keep], np.concatenate([r["dec2"] for r in refs]))
    if verbose:
        print("CNN fixed-point self-test: PASS (int16 ~ float, int8 sane; one-sample structure = vectorised integer model, "
              "raw and envelope + speed, 3 and 2 classes, state across streams)")
    return True
