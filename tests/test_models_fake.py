"""Runs streamlut/models.py on the NumPy stand-in for torch (tests/fake_torch.py).
Checks the code paths and shapes; the real numerics are checked on the GPU by
models.self_check() in the notebook."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import fake_torch  # noqa: E402

fake_torch.install()
from streamlut import models, pilot_np as pn  # noqa: E402

msb = models.self_check("cpu")
assert msb is False                      # the stand-in is LSB-first by construction

rng = np.random.default_rng(1)
recs = {c: [rng.integers(-500, 500, 5000).astype(np.int16) for _ in range(2)] for c in range(4)}
thr = pn.thermometer_thresholds([r for rs in recs.values() for r in rs], 32)
R = pn.receptive_field()
sampler = pn.CropSampler(recs, R - 1 + 16, per_class=2, seed=0)
for kind in ("A'", "C", "E"):
    for size in ("S", "M"):
        m = models.build(kind, size, thr, scale=100.0, seed=0)
        assert m.R == R, (kind, m.R)
        curve, secs = models.train_model(m, sampler, steps=3, lr=1e-2, device="cpu",
                                         log_every=1, verbose=False)
        assert len(curve) == 3 and np.isfinite(curve[-1][1])
        x = rng.integers(-500, 500, 1500).astype(np.int16)
        s = models.stream_scores(m, x, chunk=400, device="cpu")
        assert s.shape == (1500, 4) and np.isfinite(s).all()
        cost = models.model_cost(m)
        if kind == "E":
            assert cost["macs_per_sample"] == pn.cnn_cost(pn.SIZES["E"][size]["channels"])["macs_per_sample"]
        else:
            ex = models.export_dwn(m, msb)
            xpad = np.concatenate([np.zeros(R - 1, np.int16), x])
            assert np.array_equal(np.rint(s * m.tau).astype(np.int64), pn.dwn_forward_np(ex, xpad))
            widths = [w for _, w, _ in m.spec]
            assert cost["lut_nodes"] == sum(widths) and cost["head_luts"] == widths[-1]
            assert cost["srl"] > 0 and not cost["over_srl_cap"]
        print(f"{kind}-{size}: R {m.R}, params {models.n_params(m)}, cost {cost}")
print("models on the NumPy stand-in: PASS")

# Paderborn sizes (3 classes), including the windowed baseline A
recs3 = {c: [rng.integers(-500, 500, 6000).astype(np.int16) for _ in range(2)] for c in range(3)}
hop = pn.TRAIN_PU["hop"]
for kind in ("A'", "A", "C", "E"):
    m = models.build(kind, "S", thr, scale=100.0, seed=0, n_classes=3, sizes=pn.SIZES_PU, hop=hop)
    crop = (R + 3 * hop) if kind == "A" else (R - 1 + 16)
    smp = pn.CropSampler(recs3, crop, per_class=2, seed=0)
    curve, _ = models.train_model(m, smp, steps=2, lr=1e-2, device="cpu", log_every=1, verbose=False)
    x = rng.integers(-500, 500, 3000).astype(np.int16)
    s = models.stream_scores(m, x, chunk=700, device="cpu")
    assert s.shape == (3000, 3) and np.isfinite(s).all()
    if kind == "A":
        pos = np.arange(R - 1, 3000, hop)
        assert np.all(s[:R - 1] == 0) and len(np.unique(s[pos[0]:pos[1]], axis=0)) == 1
        ex = models.export_dwn(m, False)
        pc = pn.dwn_forward_np(ex, x)
        assert np.array_equal(np.rint(s[pos] * m.tau).astype(np.int64), pc[pos - (R - 1)])
    print(f"PU {kind}-S: tau {getattr(m, 'tau', None)}, cost {models.model_cost(m)}")
print("Paderborn models on the NumPy stand-in: PASS")

# W5b: flat models over candidate subsets (F), D, C' (Cr) and the marginal SRL-cost decay
TINY_W5B = {"F": {"S": dict(w1=18, w2=9)}, "D": {"S": dict(widths=(8, 8, 8, 8, 8), head=9)},
            "Cr": {"S": dict(widths=(8, 8, 8, 8, 8), head=9)}}
R = pn.receptive_field()
for kind, kw in (("F", dict(delays=pn.delays_a(R))), ("F", dict(delays=pn.log_delays(96, R))),
                 ("D", {}), ("Cr", {})):
    m = models.build(kind, "S", thr, seed=0, n_classes=3, sizes=TINY_W5B, hop=341, **kw)
    crop = (R + 3 * 341) if kind == "F" else (R - 1 + 16)
    smp = pn.CropSampler(recs3, crop, per_class=2, seed=0)
    dec = models.TapDecay(m, 0.1, every=1)
    curve, _ = models.train_model(m, smp, steps=3, lr=1e-2, device="cpu", log_every=1, verbose=False,
                                  after_step=dec)
    assert len(dec.log) == 3 and (m.R == R or (kind == "Cr" and m.R <= R))   # C' may reach less far
    x = rng.integers(-500, 500, 3000).astype(np.int16)
    ex = models.export_dwn(m, False)
    s_int = models.stream_scores(models.IntDWN(ex), x, chunk=700, device="cpu")
    pc = pn.dwn_forward_np(ex, x)
    assert np.array_equal(np.rint(s_int[m.R - 1:] * m.tau).astype(np.int64), pc)
    if kind == "F":                                   # trained on windows = the streamed model at those samples
        w = models.window_scores(m, x, device="cpu")
        pos = np.arange(R - 1, 3000, 341)
        assert np.array_equal(np.rint(w[pos] * m.tau).astype(np.int64), pc[pos - (R - 1)])
    print(f"W5b {kind}: delays {[len(sp[0]) for sp in m.spec[:-1]]}, decay log {dec.log}")
# the decay alone (no task gradient) moves the mapping to cheaper taps
m = models.build("F", "S", thr, seed=1, n_classes=3, sizes=TINY_W5B, hop=341, delays=pn.log_delays(96, R))
dec = models.TapDecay(m, 50.0, every=1)
for st in range(1, 31):
    dec(st, 1e-2)
srl = [v for _, v in dec.log]
assert srl[-1] < srl[0] and min(srl) == srl[-1] or srl[-1] <= min(srl) + 2, srl
print("TapDecay alone, SRL over 30 calls:", srl[0], "->", srl[-1])
print("W5b models on the NumPy stand-in: PASS")

# W5d: the physics front end (envelope + speed bit) in every model kind, trained with the
# speed-aware sampler; integer models re-scored = the NumPy reference; the speed bit is free
thr_e = pn.thermometer_thresholds([pn.envelope_np(r) for rs in recs3.values() for r in rs], 32)
side = {c: [0, 1] for c in recs3}
TINY_W5D = dict(TINY_W5B, C={"S": dict(widths=(8, 8, 8, 8, 8), head=9)}, E={"S": dict(channels=4)})
for kind, lam in (("C", 0.0), ("F", 0.16), ("D", 0.16), ("E", 0.0)):
    kw = dict(delays=tuple(range(R))) if kind == "F" else {}
    m = models.build(kind, "S", thr, scale=100.0, seed=0, n_classes=3, sizes=TINY_W5D, hop=341,
                     fe=pn.FE_PHYS, thr_env=thr_e, scale_env=800.0, **kw)
    assert m.R == R + pn.ENV_LEN, (kind, m.R)
    crop = (m.R + 3 * 341) if kind == "F" else (m.R - 1 + 16)
    smp = pn.CropSampler(recs3, crop, per_class=2, seed=0, side_by_class=side)
    dec = models.TapDecay(m, lam, every=1) if kind != "E" else None
    curve, _ = models.train_model(m, smp, steps=3, lr=1e-2, device="cpu", log_every=1, verbose=False,
                                  after_step=dec)
    assert len(curve) == 3 and np.isfinite(curve[-1][1])
    x = rng.integers(-500, 500, 3000).astype(np.int16)
    cost = models.model_cost(m)
    if kind == "E":
        s0 = models.stream_scores(m, x, chunk=700, device="cpu", speed=0)
        s1 = models.stream_scores(m, x, chunk=700, device="cpu", speed=1)
        assert s0.shape == (3000, 3) and np.isfinite(s1).all()
        assert cost["macs_per_sample"] == pn.cnn_cost(4, n_classes=3, in_ch=3)["macs_per_sample"]
        print(f"W5d E: R {m.R}, cost {cost}")
        continue
    assert len(dec.log) == (3 if lam else 0)
    ex = models.export_dwn(m, False)
    for spd in (0, 1):
        s_int = models.stream_scores(models.IntDWN(ex), x, chunk=700, device="cpu", speed=spd)
        pc = pn.dwn_forward_np(ex, x, speed=spd)
        assert np.array_equal(np.rint(s_int[m.R - 1:] * m.tau).astype(np.int64), pc), (kind, spd)
        if kind == "F":
            w = models.window_scores(m, x, device="cpu", speed=spd)
            pos = np.arange(m.R - 1, 3000, 341)
            assert np.array_equal(np.rint(w[pos] * m.tau).astype(np.int64), pc[pos - (m.R - 1)])
        else:
            s_tr = models.stream_scores(m, x, chunk=700, device="cpu", speed=spd)
            assert np.array_equal(np.rint(s_tr[m.R - 1:] * m.tau).astype(np.int64), pc)
    # the saved file round-trips the front end
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        pn.save_export(os.path.join(td, "m.npz"), ex)
        ex2 = pn.load_export(os.path.join(td, "m.npz"))
    assert ex2["fe"] == pn.fe_norm(pn.FE_PHYS) and np.array_equal(ex2["thr_env"], thr_e)
    assert np.array_equal(pn.dwn_forward_np(ex2, x, speed=1), pn.dwn_forward_np(ex, x, speed=1))
    cl = pn.dwn_cost([dict(mapping=L["mapping"], delays=tuple(L["delays"]), n_src=L["n_src"],
                           width=np.asarray(L["mapping"]).shape[0]) for L in ex["layers"]], fe=ex["fe"])
    assert cl == cost and cost["fe_luts"] == (pn.FE_COST["env"]["lut"] + pn.FE_COST["env"]["cmp_lut"]
                                              * cost["env_bits_used"] if cost["env_bits_used"] else 0)
    print(f"W5d {kind}: R {m.R}, env bits used {cost['env_bits_used']}, cost lut_eq {cost['lut_eq']}, "
          f"env taps {pn.tap_delays(ex, 'env')[:6]}...")
# TapDecay never charges the speed bit: a mapping that reads only the speed bit, at long delays, costs no SRL
m = models.build("F", "S", thr, seed=0, n_classes=3, sizes=TINY_W5D, hop=341, delays=tuple(range(R)),
                 fe=pn.FE_PHYS, thr_env=thr_e)
W = m.luts[0].layer.mapping.weights
n_src = m.luts[0].in_size // R
W[:] = 0.0
for j in range(W.shape[1]):                       # every LUT input -> the speed bit at delay 600 + j
    W[((R - 1 - (600 + j % 50)) * n_src + n_src - 1), j] = 1.0
dec = models.TapDecay(m, 1.0, every=1)
dec(1, 1e-2)
assert dec.log == [(1, 0)] and np.all(np.asarray(W).argmax(0) % n_src == n_src - 1)
c0 = models.model_cost(m)
assert c0["srl"] == 0 and c0["n_taps"] == 0 and c0["fe_luts"] == 0
print("W5d models on the NumPy stand-in: PASS")
