"""Week 2 pilot models in PyTorch. The DWN models need a CUDA GPU (torch-dwn has no CPU kernel).

A'  Streamed flat DWN: thermometer bits of the current sample and of 35 past samples
    (pilot_np.delays_a) -> LUT layer with a learnable mapping -> LUT layer with fixed
    wiring -> GroupSum. Taps exist only at the input.
C   StreamLUT with fixed dilated taps: five LUT layers; layer l reads its input at delays
    {0, d_l, 2 d_l} (d = 1, 4, 16, 64, 256) through a learnable mapping over
    (channel x delay); then a fixed-wiring output LUT layer and GroupSum.
E   Causal dilated CNN with the same receptive field (683 samples). Float here; the int8
    version for the FPGA comes with hls4ml.
A   Windowed DWN (standard practice): every thermometer bit of a buffered window of 683
    samples is a candidate for the learnable mapping; one decision per hop, held in between.
    With its hard mapping it is a streamed DWN with dense input taps that is evaluated only
    every hop, so it shares StreamDWN's integer export and cost model.

Every time position is a batch row of the LUT layers, so the weights are shared over time.
Pooling is causal and 'valid': a model trained on crops runs unchanged on a stream of any
length, and its output at time t depends only on samples t-682 ... t.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import pilot_np as pn

try:
    import torch_dwn as dwn
except Exception as err:  # pragma: no cover - only without torch-dwn
    dwn = None
    _DWN_IMPORT_ERROR = err


def temporal_pool(h, delays):
    """h (B, T, C) -> (B, T - max d, C * len(delays)); slot k*C + c of output t holds
    h[:, t + max d - delays[k], c] (the same layout as pilot_np.pool_np)."""
    m = max(delays)
    T = h.shape[1]
    return torch.cat([h[:, m - d:T - d, :] for d in delays], dim=-1)


class LUT(nn.Module):
    """torch-dwn LUTLayer applied at every time position: (B, T, C) -> (B, T, out) of 0/1."""

    def __init__(self, in_size, out_size, mapping, n=pn.LUT_INPUTS):
        super().__init__()
        if dwn is None:
            raise ImportError(f"torch-dwn is not available: {_DWN_IMPORT_ERROR}")
        self.in_size, self.out_size, self.n = int(in_size), int(out_size), int(n)
        if isinstance(mapping, np.ndarray):
            mapping = torch.as_tensor(mapping.astype(np.int32))
        self.layer = dwn.LUTLayer(self.in_size, self.out_size, n=self.n, mapping=mapping)

    def forward(self, h):
        B, T, C = h.shape
        y = self.layer(h.reshape(B * T, C).contiguous())
        return y.reshape(B, T, self.out_size)

    def learnable(self):
        return hasattr(self.layer.mapping, "weights")

    def hard_mapping(self):
        """(out, n) input index of every LUT input: argmax of the learnable mapping, or the
        fixed wiring."""
        m = self.layer.mapping
        idx = m.weights.detach().argmax(dim=0) if hasattr(m, "weights") else m.detach()
        return idx.reshape(self.out_size, self.n).cpu().numpy().astype(np.int64)

    def table(self):
        """(out, 2^n) truth tables as 0/1: the forward pass outputs (LUT value > 0)."""
        return (self.layer.luts.detach() > 0).cpu().numpy().astype(np.uint8)


def envelope_torch(x, env_len=pn.ENV_LEN):
    """pilot_np.envelope_np on (B, L) codes, exact in int64."""
    x = x.long()
    B, L = x.shape
    d = x - torch.cat([torch.zeros((B, 1), dtype=torch.long, device=x.device), x[:, :-1]], 1)
    c = d.abs().cumsum(1)
    if L > env_len:
        c = c - torch.cat([torch.zeros((B, env_len), dtype=torch.long, device=x.device), c[:, :-env_len]], 1)
    return c


class FrontEnd(nn.Module):
    """The bits the first layer may read (pilot_np.source_bits_np): raw thermometer bits,
    envelope thermometer bits and the speed bit. x (B, L) codes, speed (B,) of 0/1 or None."""

    def __init__(self, thresholds, fe=None, thr_env=None):
        super().__init__()
        self.fe = pn.fe_norm(fe)
        self.register_buffer("thr", torch.as_tensor(np.asarray(thresholds, np.float32)))
        if self.fe["env"]:
            if thr_env is None:
                raise ValueError("the envelope front end needs thr_env")
            self.register_buffer("thr_env", torch.as_tensor(np.asarray(thr_env, np.float32)))
        self.n_src = pn.fe_n_src(self.fe, len(thresholds))

    def envelope(self, x):
        return envelope_torch(x, self.fe["env_len"])

    def forward(self, x, speed=None):
        parts = []
        if self.fe["raw"]:
            parts.append((x.float().unsqueeze(-1) > self.thr).float())
        if self.fe["env"]:
            parts.append((self.envelope(x).float().unsqueeze(-1) > self.thr_env).float())
        if self.fe["speed"]:
            B, L = x.shape
            sp = (torch.zeros(B, device=x.device) if speed is None else torch.as_tensor(speed, device=x.device).float())
            parts.append(torch.zeros((B, L, 1), device=x.device) + sp.reshape(B, 1, 1))
        return parts[0] if len(parts) == 1 else torch.cat(parts, -1)


class StreamDWN(nn.Module):
    """Thermometer -> [temporal pool -> LUT layer] x L -> GroupSum.
    spec: one (delays, width, learnable mapping?) tuple per layer; layer 0 reads the
    thermometer bits; a layer with delays (0,) reads only the current output of the layer
    before it."""

    def __init__(self, thresholds, spec, n_classes=pn.N_CLASSES, seed=0, n=pn.LUT_INPUTS,
                 fe=None, thr_env=None):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.register_buffer("thr", torch.as_tensor(np.asarray(thresholds, np.float32)))
        self.frontend = FrontEnd(thresholds, fe, thr_env)
        self.fe, self.skip = self.frontend.fe, pn.fe_skip(fe)
        self.thr_env = None if thr_env is None else np.asarray(thr_env, np.float32)
        self.spec = [(tuple(int(d) for d in delays), int(w), bool(learn))
                     for delays, w, learn in spec]
        self.n_classes, self.n = int(n_classes), int(n)
        self.luts = nn.ModuleList()
        self.n_src = []
        c = self.frontend.n_src
        for delays, w, learn in self.spec:
            in_size = c * len(delays)
            mapping = "learnable" if learn else pn.balanced_mapping(in_size, w, n, rng)
            self.luts.append(LUT(in_size, w, mapping, n))
            self.n_src.append(c)
            c = w
        if c % self.n_classes:
            raise ValueError("the last layer's width must be a multiple of the class count")
        self.tau = pn.group_tau(c // self.n_classes)
        self.head = dwn.GroupSum(self.n_classes, tau=self.tau)
        self.R = 1 + sum(max(d) for d, _, _ in self.spec) + self.skip

    def forward(self, x, speed=None):
        """x (B, L) ADC codes -> scores (B, L - R + 1, n_classes) = popcounts / tau."""
        h = self.frontend(x, speed)[:, self.skip:, :]
        for (delays, _, _), lut in zip(self.spec, self.luts):
            if delays != (0,):
                h = temporal_pool(h, delays)
            h = lut(h)
        B, T, C = h.shape
        return self.head(h.reshape(B * T, C)).reshape(B, T, self.n_classes)


class CausalCNN(nn.Module):
    """Five valid dilated Conv1d layers (kernel 3) with ReLU, then a 1x1 output layer."""

    def __init__(self, channels, dilations=pn.DILATIONS, n_classes=pn.N_CLASSES, scale=1.0,
                 fe=None, scale_env=1.0):
        super().__init__()
        self.channels, self.dilations = int(channels), tuple(dilations)
        self.n_classes, self.scale, self.scale_env = int(n_classes), float(scale), float(scale_env)
        self.fe, self.skip = pn.fe_norm(fe), pn.fe_skip(fe)
        convs, c = [], int(self.fe["raw"]) + int(self.fe["env"]) + int(self.fe["speed"])
        for d in self.dilations:
            convs.append(nn.Conv1d(c, self.channels, 3, dilation=d))
            c = self.channels
        self.convs = nn.ModuleList(convs)
        self.out = nn.Conv1d(self.channels, self.n_classes, 1)
        self.R = 1 + 2 * sum(self.dilations) + self.skip

    def forward(self, x, speed=None):
        """x (B, L) ADC codes -> logits (B, L - R + 1, n_classes)."""
        feats = []
        if self.fe["raw"]:
            feats.append(x.float() / self.scale)
        if self.fe["env"]:
            feats.append(envelope_torch(x, self.fe["env_len"]).float() / self.scale_env)
        if self.fe["speed"]:
            B, L = x.shape
            sp = (torch.zeros(B, device=x.device) if speed is None else torch.as_tensor(speed, device=x.device).float())
            feats.append(torch.zeros((B, L), device=x.device) + sp.reshape(B, 1))
        h = torch.stack(feats, 1)[:, :, self.skip:]
        for conv in self.convs:
            h = torch.relu(conv(h))
        return self.out(h).transpose(1, 2)


class WindowDWN(StreamDWN):
    """Baseline A: flat DWN on a buffered window of `window` samples, one decision per `hop`."""

    def __init__(self, thresholds, window, hop, w1, w2, n_classes=pn.N_CLASSES, seed=0,
                 n=pn.LUT_INPUTS, delays=None, fe=None, thr_env=None):
        # slot k*nbits + c = bit c at delay delays[k]; by default every delay, oldest first
        delays = (tuple(range(window - 1, -1, -1)) if delays is None
                  else tuple(sorted({int(d) for d in delays}, reverse=True)))
        if delays[0] != window - 1:
            raise ValueError("the longest delay must be window - 1")
        spec = [(delays, w1, True), ((0,), w2, False)]
        super().__init__(thresholds, spec, n_classes=n_classes, seed=seed, n=n, fe=fe,
                         thr_env=thr_env)
        self.window, self.hop = int(window), int(hop)
        self.offsets = np.asarray([window - 1 - d for d in delays], np.int64)   # within a window

    def forward(self, x, speed=None):
        """x (B, L) codes -> scores (B, n_win, n_classes) of the windows ending at samples
        skip+window-1, skip+window-1+hop, ... of x."""
        B, L = x.shape
        n_win = (L - self.skip - self.window) // self.hop + 1
        idx = (torch.arange(n_win, device=x.device)[:, None] * self.hop
               + torch.as_tensor(self.offsets, device=x.device)[None, :])
        if self.fe == pn.fe_norm():                    # raw bits only: threshold the window samples
            h = (x[:, idx].float().unsqueeze(-1) > self.thr).float()    # (B, n_win, K, bits)
        else:
            h = self.frontend(x, speed)[:, self.skip:, :][:, idx, :]   # (B, n_win, K, n_src)
        h = h.reshape(B, n_win, idx.shape[1] * h.shape[-1])
        for lut in self.luts:
            h = lut(h)
        Bn, T, C = h.shape
        return self.head(h.reshape(Bn * T, C)).reshape(Bn, T, self.n_classes)


class IntDWN(nn.Module):
    """A saved integer DWN (pilot_np export) evaluated on the GPU: thermometer bits, then per
    layer: temporal pool, gather the hard-mapped inputs, LUT address in the measured bit order,
    truth-table lookup; then popcount per class / tau. It reproduces the trained model's
    scores exactly, so saved models can be re-scored without torch-dwn's training state."""

    def __init__(self, export):
        super().__init__()
        self.register_buffer("thr", torch.as_tensor(np.asarray(export["thr"], np.float32)))
        self.fe, self.skip = pn.fe_norm(export.get("fe")), pn.fe_skip(export.get("fe"))
        if self.fe["env"]:
            self.register_buffer("thr_env", torch.as_tensor(np.asarray(export["thr_env"], np.float32)))
        self.n_classes, self.tau = int(export["n_classes"]), float(export["tau"])
        self.R, self.msb = int(export["R"]), bool(export["msb_first"])
        self.delays, self.n_layers = [], len(export["layers"])
        for i, L in enumerate(export["layers"]):
            m = np.asarray(L["mapping"], np.int64)
            self.register_buffer(f"map{i}", torch.as_tensor(m))
            self.register_buffer(f"tab{i}", torch.as_tensor(np.asarray(L["table"], np.uint8)))
            self.delays.append(tuple(int(d) for d in np.asarray(L["delays"]).ravel()))
        self.n = int(m.shape[1])

    def bits(self, x, speed=0):
        """x (L,) codes -> (L, n_src) of 0/1 (pilot_np.source_bits_np)."""
        parts = []
        if self.fe["raw"]:
            parts.append((x.float().unsqueeze(-1) > self.thr).to(torch.uint8))
        if self.fe["env"]:
            e = envelope_torch(x.reshape(1, -1), self.fe["env_len"])[0]
            parts.append((e.float().unsqueeze(-1) > self.thr_env).to(torch.uint8))
        if self.fe["speed"]:
            parts.append(torch.full((x.shape[0], 1), int(bool(speed)), dtype=torch.uint8, device=x.device))
        return parts[0] if len(parts) == 1 else torch.cat(parts, -1)

    def lut(self, i, h):
        """h (..., C) of 0/1 -> (..., out) of 0/1."""
        m, tab = getattr(self, f"map{i}"), getattr(self, f"tab{i}")
        addr = 0
        for j in range(self.n):
            addr = addr + h[..., m[:, j]].long() * (1 << ((self.n - 1 - j) if self.msb else j))
        return tab[torch.arange(tab.shape[0], device=tab.device), addr]

    def lut_at(self, i, h, pos):
        """Layer i evaluated at the samples pos of h (T, C) of 0/1, reading each LUT input at
        its own delay directly (slot k*C + c -> channel c, delay delays[k]). -> (len(pos), out)."""
        m, tab = getattr(self, f"map{i}"), getattr(self, f"tab{i}")
        C = h.shape[-1]
        d = torch.as_tensor(np.asarray(self.delays[i], np.int64), device=h.device)
        addr = 0
        for j in range(self.n):
            k, c = m[:, j] // C, m[:, j] % C
            v = h[pos[:, None] - d[k][None, :], c[None, :]]
            addr = addr + v.long() * (1 << ((self.n - 1 - j) if self.msb else j))
        return tab[torch.arange(tab.shape[0], device=tab.device), addr]

    def head(self, h):
        shape = tuple(h.shape)
        pc = h.reshape(*shape[:-1], self.n_classes, shape[-1] // self.n_classes).long().sum(-1)
        return pc.float() / self.tau

    def forward(self, x, speed=None):
        """Streamed, like StreamDWN.forward: x (B, L) -> scores (B, L - R + 1, n_classes)."""
        outs = []
        for b in range(x.shape[0]):
            sb = 0 if speed is None else int(torch.as_tensor(speed).reshape(-1)[b])
            h = self.bits(x[b], sb)[self.skip:]                    # (L - skip, n_src)
            for i, delays in enumerate(self.delays):
                md = max(delays)
                pos = torch.arange(md, h.shape[0], device=x.device)
                h = self.lut_at(i, h, pos)                         # (T - md, out)
            outs.append(self.head(h))
        return torch.stack(outs) if len(outs) > 1 else outs[0].unsqueeze(0)

    def at(self, x, pos):
        """Window mode (baseline A): scores at samples pos of the 1-D codes x. The first layer
        is pooled at those samples only (slot k*bits + c = bit c, delay delays[k])."""
        if any(d != (0,) for d in self.delays[1:]) or self.fe != pn.fe_norm():
            raise ValueError("window mode needs raw bits only and delay 0 after the first layer")
        h = self.lut_at(0, self.bits(x), pos)
        for i in range(1, self.n_layers):
            h = self.lut(i, h)
        return self.head(h)


@torch.no_grad()
def int_window_scores(model, codes, hop, chunk_windows=2048, device="cuda"):
    """window_scores for an IntDWN of baseline A: decisions at W-1+j*hop, held in between."""
    model.to(device)
    W = model.R
    codes = np.asarray(codes, np.int16)
    T = len(codes)
    out = np.zeros((T, model.n_classes), np.float32)
    pos = np.arange(W - 1, T, hop)
    if len(pos) == 0:
        return out
    vals = np.empty((len(pos), model.n_classes), np.float32)
    for s in range(0, len(pos), chunk_windows):
        p = pos[s:s + chunk_windows]
        lo = p[0] - W + 1
        xt = torch.as_tensor(np.ascontiguousarray(codes[lo:p[-1] + 1]), device=device)
        pt = torch.as_tensor(p - lo, device=device)
        vals[s:s + len(p)] = model.at(xt, pt).float().cpu().numpy()
    j = np.searchsorted(pos, np.arange(T), side="right") - 1
    out[j >= 0] = vals[j[j >= 0]]
    return out


def export_scores(model, codes, hop=None, chunk=16384, device="cuda", speed=None):
    """Scores of a saved integer model: streamed (A', C), or once per hop (A, hop given)."""
    if hop:
        return int_window_scores(model, codes, hop, device=device)
    return stream_scores(model, codes, chunk=chunk, device=device, speed=speed)


def build(kind, size, thresholds, scale=1.0, seed=0, n_classes=pn.N_CLASSES, sizes=None,
          hop=None, delays=None, fe=None, thr_env=None, scale_env=1.0):
    """kind in {"A'", "A", "C", "E"} (W2/W4) or {"F", "D", "Cr"} (W5b), size in {"S", "M"};
    sizes defaults to pilot_np.SIZES (CWRU, 4 classes), pilot_np.SIZES_PU for Paderborn.
    F: flat DWN over the candidate delays `delays` (default: all), trained on windows at `hop`
    like A and streamed per sample. D: C with 9 learnable candidate delays per layer.
    Cr: C with fixed random taps (C'). fe: the front end (pilot_np.FE_RAW by default;
    pilot_np.FE_PHYS adds the envelope bits, with thresholds thr_env, and the speed bit)."""
    cfg = (sizes or pn.SIZES)[kind][size]
    fk = dict(fe=fe, thr_env=thr_env)
    torch.manual_seed(seed)
    R = pn.receptive_field()
    if kind == "A'":
        spec = [(pn.delays_a(R), cfg["w1"], True), ((0,), cfg["w2"], False)]
        return StreamDWN(thresholds, spec, n_classes=n_classes, seed=seed, **fk)
    if kind == "A":
        return WindowDWN(thresholds, R, hop or R // 2, cfg["w1"], cfg["w2"],
                         n_classes=n_classes, seed=seed, **fk)
    if kind == "F":                       # flat, trained on windows like A, streamed per sample
        return WindowDWN(thresholds, R, hop or R // 2, cfg["w1"], cfg["w2"], n_classes=n_classes,
                         seed=seed, delays=delays, **fk)
    if kind in ("C", "D", "Cr"):
        rng = np.random.default_rng(20261205)  # C': the same random taps for every fold and seed
        taps = {"C": lambda d: (0, d, 2 * d), "D": pn.d_candidates,
                "Cr": lambda d: pn.random_taps(d, rng)}[kind]
        spec = [(taps(d), w, True) for d, w in zip(pn.DILATIONS, cfg["widths"])]
        spec.append(((0,), cfg["head"], False))
        return StreamDWN(thresholds, spec, n_classes=n_classes, seed=seed, **fk)
    if kind == "E":
        return CausalCNN(cfg["channels"], n_classes=n_classes, scale=scale, fe=fe, scale_env=scale_env)
    raise ValueError(f"unknown model {kind}")


def n_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


class TapDecay:
    """W5b: marginal SRL-cost decay of the learnable mapping scores, applied after each
    optimizer step (decoupled from Adam). Every `every` steps, from the current hard mapping:
    an unused tap (delay, bit) is pushed down for every LUT input by the SRLs it would add, and
    a tap in use is pushed down for its users by the SRLs saved if it were dropped, shared among
    them. Shared taps, shared chains and segment-end taps are free (pilot_np.chain_cost). The
    push per step is lam * (current learning rate) * cost; lam sets the accuracy-cost trade-off.
    No push before step `start`, so the task shapes the mapping first."""

    def __init__(self, model, lam, every=50, start=0):
        self.lam, self.every, self.start, self.log = float(lam), int(every), int(start), []
        fe = getattr(model, "fe", None)
        self.layers = []
        for i, (lut, spec) in enumerate(zip(model.luts, model.spec)):
            if lut.learnable():
                n_src = lut.in_size // len(spec[0])
                static = pn.static_sources(fe, n_src) if i == 0 else ()   # the speed bit is free
                self.layers.append((lut, tuple(spec[0]), n_src, static))

    @torch.no_grad()
    def __call__(self, step, lr):
        if not self.lam or step % self.every or step < self.start:
            return
        srl = 0
        for lut, delays, n_src, static in self.layers:
            W = lut.layer.mapping.weights
            idx = W.argmax(dim=0)
            users = np.bincount(idx.cpu().numpy(), minlength=W.shape[0])
            add, save = pn.marginal_tap_costs_fast((users > 0).reshape(len(delays), n_src), delays)
            for c in static:
                add[:, c] = 0
                save[:, c] = 0
            k = self.lam * lr * self.every
            W -= torch.as_tensor(k * add.reshape(-1), device=W.device, dtype=W.dtype)[:, None]
            per_user = save.reshape(-1) / np.maximum(users, 1)
            W[idx, torch.arange(W.shape[1], device=W.device)] -= torch.as_tensor(
                k * per_user, device=W.device, dtype=W.dtype)[idx]
            taps = pn.taps_from_pool(idx.cpu().numpy().reshape(lut.out_size, lut.n), delays, n_src, static)
            srl += pn.taps_cost(taps)["srl"]
        self.log.append((int(step), int(srl)))


def train_model(model, sampler, steps, lr, milestones=(0.6, 0.85), device="cuda",
                log_every=100, seed=0, verbose=True, after_step=None):
    """Adam with step decay; cross-entropy at every output position of every crop.
    Returns the training curve [(step, mean loss over the last log_every steps)] and seconds."""
    torch.manual_seed(seed)
    model.to(device).train()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, [max(1, int(m * steps)) for m in milestones], gamma=0.1)
    curve, run, t0 = [], [], time.time()
    for step in range(1, steps + 1):
        batch = sampler.batch()
        X, Y = batch[0], batch[1]
        x = torch.as_tensor(X, device=device)
        out = model(x, torch.as_tensor(batch[2], device=device)) if len(batch) > 2 else model(x)
        B, T, C = out.shape
        y = torch.as_tensor(Y, device=device).repeat_interleave(T)
        loss = F.cross_entropy(out.reshape(B * T, C), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if after_step is not None:
            after_step(step, opt.param_groups[0]["lr"])
        sched.step()
        run.append(float(loss.item()))
        if step % log_every == 0 or step == steps:
            curve.append((step, float(np.mean(run))))
            if verbose and (step % (log_every * 5) == 0 or step == steps):
                print(f"    step {step:5d}/{steps}  loss {curve[-1][1]:.4f}  "
                      f"({time.time() - t0:.0f} s)", flush=True)
            run = []
    return curve, time.time() - t0


@torch.no_grad()
def window_scores(model, codes, chunk_windows=2048, device="cuda", speed=None):
    """Baseline A on a stream: decision j covers samples p_j-W+1 .. p_j with p_j = W-1+j*hop;
    each decision is held until the next one, and before the first one the scores are 0."""
    model.to(device).eval()
    W, H, K = model.window + model.skip, model.hop, model.skip
    sp = None if speed is None else torch.as_tensor([int(speed)], device=device)
    codes = np.asarray(codes, np.int16)
    T = len(codes)
    out = np.zeros((T, model.n_classes), np.float32)
    pos = np.arange(W - 1, T, H)
    if len(pos) == 0:
        return out
    vals = np.empty((len(pos), model.n_classes), np.float32)
    for s in range(0, len(pos), chunk_windows):
        p = pos[s:s + chunk_windows]
        xt = torch.as_tensor(np.ascontiguousarray(codes[p[0] - W + 1:p[-1] + 1])[None],
                             device=device)
        vals[s:s + len(p)] = model(xt, sp)[0].float().cpu().numpy()
    j = np.searchsorted(pos, np.arange(T), side="right") - 1
    out[j >= 0] = vals[j[j >= 0]]
    return out


@torch.no_grad()
def stream_scores(model, codes, chunk=16384, device="cuda", speed=None):
    """Scores for every sample of one episode, computed in chunks. The stream is left-padded
    with R-1 zero codes; the protocol's 1 s warm-up (12,000 samples) is longer than R.
    Baseline A (WindowDWN) is scored once per hop instead (window_scores). speed: the
    episode's speed bit, for models that read it."""
    if isinstance(model, WindowDWN):
        return window_scores(model, codes, device=device, speed=speed)
    model.to(device).eval()
    sp = None if speed is None else torch.as_tensor([int(speed)], device=device)
    R = model.R
    codes = np.asarray(codes, np.int16)
    x = np.concatenate([np.zeros(R - 1, np.int16), codes])
    out = np.empty((len(codes), model.n_classes), np.float32)
    for s, e, lo, hi in pn.chunk_plan(len(codes), chunk, R):
        xt = torch.as_tensor(np.ascontiguousarray(x[lo:hi])[None], device=device)
        out[s:e] = model(xt, sp)[0].float().cpu().numpy()
    return out


def export_dwn(model, msb_first):
    """Integer model for pilot_np.dwn_forward_np (and, later, the Verilog generator)."""
    layers = [dict(delays=np.asarray(d), n_src=int(c), width=int(w),
                   mapping=lut.hard_mapping(), table=lut.table())
              for (d, w, _), c, lut in zip(model.spec, model.n_src, model.luts)]
    return dict(thr=model.thr.detach().cpu().numpy(), layers=layers, n_classes=model.n_classes,
                tau=float(model.tau), msb_first=bool(msb_first), R=int(model.R), fe=dict(model.fe),
                thr_env=model.thr_env)


def model_cost(model):
    """Pilot cost estimate (pilot_np): LUT+SRL for the DWN models, MAC/sample for the CNN."""
    if isinstance(model, CausalCNN):
        fe = model.fe
        return pn.cnn_cost(model.channels, model.dilations, model.n_classes,
                           in_ch=int(fe["raw"]) + int(fe["env"]) + int(fe["speed"]))
    layers = [dict(mapping=lut.hard_mapping(), delays=d, n_src=c, width=w)
              for (d, w, _), c, lut in zip(model.spec, model.n_src, model.luts)]
    return pn.dwn_cost(layers, fe=model.fe)


def probe_address_order(device="cuda"):
    """How torch-dwn's CUDA kernel forms a LUT address: True if input 0 is the most
    significant bit. Read from the kernel's behaviour on one LUT, not assumed."""
    n = pn.LUT_INPUTS
    mapping = torch.arange(n, dtype=torch.int32).reshape(1, n)
    layer = dwn.LUTLayer(n, 1, n=n, mapping=mapping).to(device)
    with torch.no_grad():
        layer.luts.fill_(-1.0)
        layer.luts[0, 1] = 1.0
    layer.eval()
    with torch.no_grad():
        out = layer(torch.eye(n, device=device))[:, 0].float().cpu().numpy()
    if out[0] == 1 and out[1:].sum() == 0:
        return False
    if out[n - 1] == 1 and out[:n - 1].sum() == 0:
        return True
    raise RuntimeError(f"unexpected LUT addressing in torch-dwn: {out.tolist()}")


def self_check(device="cuda", verbose=True):
    """Run before any training. Checks: pooling == the NumPy reference; LUT address order;
    for small A', C and E models: chunked streaming == one pass, causality (changing the
    future leaves the past unchanged), the exported integer model == the torch model
    (popcount = score x tau, exactly), and the cost model runs."""
    rng = np.random.default_rng(0)
    h = rng.integers(0, 2, (2, 50, 3)).astype(np.float32)
    for delays in [(0, 1, 2), (0, 4, 8), pn.delays_a(30)]:
        a = temporal_pool(torch.as_tensor(h, device=device), delays).cpu().numpy()
        assert np.array_equal(a, pn.pool_np(h, delays)), f"pooling differs for {delays}"
    msb = probe_address_order(device)
    thr = pn.thermometer_thresholds([rng.integers(-300, 300, 20000)], 8)
    torch.manual_seed(0)
    small = {
        "A'": StreamDWN(thr, [(pn.delays_a(40), 48, True), ((0,), 32, False)]),
        "C": StreamDWN(thr, [((0, 1, 2), 24, True), ((0, 4, 8), 24, True), ((0,), 32, False)]),
        "E": CausalCNN(8, dilations=(1, 4), scale=100.0),
        "C3": StreamDWN(thr, [((0, 2, 4), 24, True), ((0,), 30, False)], n_classes=3),
    }
    for name, m in small.items():
        m.to(device).eval()
        L = 3 * m.R + 400
        x = rng.integers(-400, 400, L).astype(np.int16)
        full = stream_scores(m, x, chunk=10 ** 9, device=device)
        part = stream_scores(m, x, chunk=37, device=device)
        assert np.allclose(full, part, atol=1e-5), f"{name}: chunked != one pass"
        t0 = L // 2
        x2 = x.copy()
        x2[t0:] = rng.integers(-400, 400, L - t0)
        s2 = stream_scores(m, x2, chunk=10 ** 9, device=device)
        assert np.allclose(full[:t0], s2[:t0], atol=1e-5), f"{name}: not causal"
        cost = model_cost(m)
        if isinstance(m, StreamDWN):
            ex = export_dwn(m, msb)
            xpad = np.concatenate([np.zeros(m.R - 1, np.int16), x])
            pc = pn.dwn_forward_np(ex, xpad)
            assert np.array_equal(np.rint(full * m.tau).astype(np.int64), pc), \
                f"{name}: exported integer model != torch model"
            assert cost["lut_eq"] > 0
        else:
            assert cost["macs_per_sample"] > 0
    # baseline A: decisions every hop equal the integer model (dense taps) at those samples,
    # are held in between, and do not depend on the future
    a = WindowDWN(thr, 37, 9, 48, 30, n_classes=3).to(device).eval()
    L = 400
    x = rng.integers(-400, 400, L).astype(np.int16)
    s = window_scores(a, x, chunk_windows=5, device=device)
    pos = np.arange(a.window - 1, L, a.hop)
    pc = pn.dwn_forward_np(export_dwn(a, msb), x)              # output i = sample i + W - 1
    assert np.array_equal(np.rint(s[pos] * a.tau).astype(np.int64), pc[pos - (a.window - 1)])
    assert np.all(s[:pos[0]] == 0) and np.array_equal(s[pos[0]:pos[1]], np.repeat(s[pos[:1]], pos[1] - pos[0], 0))
    x2 = x.copy()
    x2[250:] = rng.integers(-400, 400, L - 250)
    assert np.allclose(window_scores(a, x2, device=device)[:250], s[:250])
    assert model_cost(a)["lut_eq"] > 0
    # a flat model over a subset of delays: windows = the integer model at those samples
    fsub = WindowDWN(thr, 37, 9, 48, 30, n_classes=3, delays=(36, 20, 9, 3, 0)).to(device).eval()
    sf = window_scores(fsub, x, chunk_windows=7, device=device)
    pcf = pn.dwn_forward_np(export_dwn(fsub, msb), x)
    assert np.array_equal(np.rint(sf[pos] * fsub.tau).astype(np.int64), pcf[pos - 36])
    assert np.array_equal(np.rint(stream_scores(IntDWN(export_dwn(fsub, msb)), x, chunk=150,
                                                device=device)[36:] * fsub.tau).astype(np.int64), pcf)
    # the physics front end: envelope + speed bits, streamed and windowed, = the integer model
    xe = rng.integers(-400, 400, L).astype(np.int16)
    thr_e = pn.thermometer_thresholds([pn.envelope_np(xe)], 8)
    thr8 = pn.thermometer_thresholds([xe], 8)
    pe = StreamDWN(thr8, [((0, 3, 9), 24, True), ((0,), 30, False)], n_classes=3, fe=pn.FE_PHYS,
                   thr_env=thr_e).to(device).eval()
    for spd in (0, 1):
        ref = pn.dwn_forward_np(export_dwn(pe, msb), xe, speed=spd)
        got = stream_scores(pe, xe, chunk=97, device=device, speed=spd)
        assert pe.R == 1 + 9 + pn.ENV_LEN and np.array_equal(np.rint(got[pe.R - 1:] * pe.tau).astype(np.int64), ref)
        got_i = stream_scores(IntDWN(export_dwn(pe, msb)), xe, chunk=97, device=device, speed=spd)
        assert np.array_equal(got_i, got)
    fw = WindowDWN(thr8, 37, 9, 48, 30, n_classes=3, delays=(36, 20, 9, 3, 0), fe=pn.FE_PHYS,
                   thr_env=thr_e).to(device).eval()
    ref = pn.dwn_forward_np(export_dwn(fw, msb), xe, speed=1)
    wsc = window_scores(fw, xe, chunk_windows=7, device=device, speed=1)
    pw = np.arange(fw.R - 1, L, 9)
    assert np.array_equal(np.rint(wsc[pw] * fw.tau).astype(np.int64), ref[pw - (fw.R - 1)])
    assert np.array_equal(np.rint(stream_scores(IntDWN(export_dwn(fw, msb)), xe, chunk=97, device=device,
                                                speed=1)[fw.R - 1:] * fw.tau).astype(np.int64), ref)
    ce = CausalCNN(4, dilations=(1, 4), n_classes=3, scale=100.0, fe=pn.FE_PHYS, scale_env=500.0).to(device).eval()
    assert ce.R == 1 + 10 + pn.ENV_LEN and stream_scores(ce, xe, chunk=97, device=device, speed=1).shape == (L, 3)
    # saved integer models re-scored on the device equal the trained models
    ia = IntDWN(export_dwn(a, msb))
    assert np.array_equal(int_window_scores(ia, x, a.hop, chunk_windows=5, device=device), s)
    for name in ("A'", "C", "C3"):
        mdl = small[name].to(device).eval()
        ref = stream_scores(mdl, x, chunk=150, device=device)
        got = stream_scores(IntDWN(export_dwn(mdl, msb)), x, chunk=150, device=device)
        assert np.array_equal(got, ref), name
    if verbose:
        print(f"models self-check: PASS (pooling, address order = "
              f"{'MSB' if msb else 'LSB'}-first, chunking, causality, integer export, "
              f"windowed baseline, integer re-scoring, envelope and speed front end, cost)")
    return msb
