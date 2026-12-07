"""Week 7: Verilog for the streamed LUT networks (C-S, Cenv, A'), generated from their integer
export, with a self-checking testbench and the bit-exact reference of everything it outputs.

Hardware, per sample (one sample per clock when in_valid is high every cycle):
  in_code (12-bit) -> [envelope: |x[t] - x[t-1]|, 16-sample running sum] -> thermometer bits
  (x > T_i, e > Te_i; the speed bit) -> LUT layers, each reading its input bits now and d or 2d
  samples back from shift registers that move on valid -> output LUT layer -> popcount per class
  -> running average per class, Z <- Z + s - (Z >> 12) (Z <- s on the first sample of a stream)
  -> argmax, ties to the lower class. For 3 classes also healthy vs damaged: the same running
  average of max(IR, OR) against the healthy one.
Every stage is one register; all state moves only when its input is valid, so a slow input
(16 kHz on the board) gives the same outputs as one sample per clock.

Streams and history: the Python models pad each stream with R-1 zero codes. The hardware gets the
same R-1 zeros as a pre-roll (marked, outputs ignored) before each stream; then every output of
the stream equals the Python reference, whatever the stream before it, because no output reads
further back than R-1 samples (and the envelope settles after 17 zero samples).

`structure` decodes the export into explicit wiring (input bit, delay) per LUT input; `simulate`
runs that wiring with the hardware's arithmetic and state (zero-initialised shift registers,
pre-roll, envelope recursion, integer running average); `reference` is the Python models' own
answer (dwn_forward_np + pilot_np.ema_int). The self-test checks simulate == reference, and the
Verilog is a direct rendering of `structure`.
"""
from __future__ import annotations

import numpy as np

from . import pilot_np as pn

EMA_BITS = 12
CODE_BITS = 12


# ----------------------------------------------------------------------------- structure
def structure(export):
    """Explicit wiring of an integer export: thermometer constants, and per layer the LUTs'
    inputs as (input bit, delay in samples), their 64-bit INIT values (bit a = output for
    address a) and the shift-register length needed per input bit."""
    fe = pn.fe_norm(export.get("fe"))
    n_bits = len(export["thr"])
    n_src = pn.fe_n_src(fe, n_bits)
    thr = np.floor(np.asarray(export["thr"], np.float64)).astype(np.int64)     # x > thr  <=>  x > floor(thr)
    thr_env = (np.floor(np.asarray(export["thr_env"], np.float64)).astype(np.int64)
               if fe["env"] else None)
    layers, n_in = [], n_src
    for L in export["layers"]:
        delays = [int(d) for d in L["delays"]]
        mapping, table = np.asarray(L["mapping"]), np.asarray(L["table"]).astype(np.int64)
        ns = int(L["n_src"])
        assert ns == n_in, f"layer reads {ns} bits, the previous one has {n_in}"
        W, n = mapping.shape
        assert table.shape == (W, 2 ** n)
        luts, sr = [], {}
        for i in range(W):
            ins = []
            for j in range(n):
                k, c = divmod(int(mapping[i, j]), ns)
                d = delays[k]
                ins.append((c, d))
                if d > 0:
                    sr[c] = max(sr.get(c, 0), d)
            init = int(sum(int(table[i, a]) << a for a in range(2 ** n)))
            luts.append(dict(ins=ins, init=init))
        layers.append(dict(n_in=ns, delays=delays, luts=luts, sr=sr, width=W, n=n))
        n_in = W
    C = int(export["n_classes"])
    assert n_in % C == 0
    G = n_in // C
    return dict(fe=fe, n_bits=n_bits, n_src=n_src, thr=thr, thr_env=thr_env, layers=layers,
                n_classes=C, group=G, pc_bits=int(G).bit_length(), msb_first=bool(export["msb_first"]),
                R=int(export["R"]), env_len=pn.ENV_LEN, ema_bits=EMA_BITS)


def cost_summary(st):
    """What the RTL instantiates: LUTs per layer, shift-register bits, comparators."""
    srl_bits = sum(sum(L["sr"].values()) for L in st["layers"])
    return dict(luts=[L["width"] for L in st["layers"]], lut_total=int(sum(L["width"] for L in st["layers"])),
                sr_bits=int(srl_bits), sr_lines=int(sum(len(L["sr"]) for L in st["layers"])),
                comparators=int(st["n_bits"] * (1 + int(st["fe"]["env"]))), popcount_inputs=int(st["group"] * st["n_classes"]))


# ----------------------------------------------------------------------------- reference and simulation
def reference(export, codes, speed=0, chunk=32768):
    """The Python models' answer for one stream: popcounts (T, C), running averages Z (T, C),
    the class decision (argmax, ties to the lower index) and, for 3 classes, healthy vs damaged.
    The popcounts are computed in chunks of the padded stream (overlap R - 1, exact as in the
    models' own streaming), so memory stays bounded for long streams."""
    R = int(export["R"])
    x = np.concatenate([np.zeros(R - 1, np.int64), np.asarray(codes, np.int64)])
    T = len(codes)
    pc = np.empty((T, int(export["n_classes"])), np.int64)
    for s0, e0, lo, hi in pn.chunk_plan(T, chunk, R):
        pc[s0:e0] = pn.dwn_forward_np(export, x[lo:hi], speed)
    z = pn.ema_int([pc], EMA_BITS)[0]
    dec = np.argmax(z, axis=1)
    if pc.shape[1] == 3:
        zb = pn.ema_int([pn.binary_counts(pc)], EMA_BITS)[0]
        dec2 = (zb[:, 1] > zb[:, 0]).astype(np.int64)
    else:
        dec2 = dec.copy()
    return dict(pc=pc, z=z, dec=dec, dec2=dec2)


def stimulus(R, streams):
    """streams: [(codes, speed)] -> per-sample inputs of the hardware: code, first, mark (pre-roll),
    speed. Each stream is preceded by R-1 zero codes, marked."""
    code, first, mark, spd = [], [], [], []
    for codes, sp in streams:
        n = len(codes)
        code += [np.zeros(R - 1, np.int64), np.asarray(codes, np.int64)]
        first += [np.zeros(R - 1, np.int8), np.r_[1, np.zeros(n - 1, np.int8)].astype(np.int8)]
        mark += [np.ones(R - 1, np.int8), np.zeros(n, np.int8)]
        spd += [np.full(R - 1 + n, int(sp), np.int8)]
    return dict(code=np.concatenate(code), first=np.concatenate(first), mark=np.concatenate(mark),
                speed=np.concatenate(spd))


def simulate(st, stim):
    """The hardware's arithmetic on a stimulus, sample by sample in state (vectorised over time
    where the state allows): zero-initialised registers and shift registers, the envelope as a
    running sum, integer thresholds, LUT INITs, popcount, Z <- Z + s - (Z >> 12) with Z <- s on
    'first'. Returns outputs for every input sample (pre-roll included, marked)."""
    x = np.asarray(stim["code"], np.int64)
    T = len(x)
    parts = [(x[:, None] > st["thr"][None, :])]
    if st["fe"]["env"]:
        xp = np.concatenate([[0], x[:-1]])                       # x_prev register, initially 0
        a = np.abs(x - xp)
        ah = np.concatenate([np.zeros(st["env_len"], np.int64), a])[:T]   # a[t-16], zero-initialised
        e = np.cumsum(a - ah)                                    # e[t] = e[t-1] + a[t] - a[t-16], e[-1] = 0
        parts.append(e[:, None] > st["thr_env"][None, :])
    if st["fe"]["speed"]:
        parts.append(np.asarray(stim["speed"], bool)[:, None])
    h = np.concatenate(parts, axis=1).astype(np.uint8)
    for L in st["layers"]:
        hist = {d: np.concatenate([np.zeros((d, h.shape[1]), np.uint8), h[:T - d]]) for d in set(L["delays"]) if d}
        hist[0] = h
        out = np.empty((T, L["width"]), np.uint8)
        n = L["n"]
        for i, lut in enumerate(L["luts"]):
            addr = np.zeros(T, np.int64)
            for j, (c, d) in enumerate(lut["ins"]):
                w = 1 << (n - 1 - j) if st["msb_first"] else 1 << j
                addr += hist[d][:, c].astype(np.int64) * w
            tab = np.array([(lut["init"] >> a) & 1 for a in range(2 ** n)], np.uint8)
            out[:, i] = tab[addr]
        h = out
    C, G = st["n_classes"], st["group"]
    pc = h.reshape(T, C, G).sum(-1).astype(np.int64)
    first = np.asarray(stim["first"], bool)

    def ema(s):
        Z = np.zeros(s.shape[1], np.int64)
        out = np.empty_like(s)
        for t in range(T):
            Z = s[t].copy() if first[t] else Z + s[t] - (Z >> st["ema_bits"])
            out[t] = Z
        return out

    z = ema(pc)
    dec = np.argmax(z, axis=1)
    if C == 3:
        zb = ema(np.stack([pc[:, 0], pc[:, 1:].max(axis=1)], axis=1))
        dec2 = (zb[:, 1] > zb[:, 0]).astype(np.int64)
    else:
        dec2 = dec.copy()
    return dict(pc=pc, z=z, dec=dec, dec2=dec2, mark=np.asarray(stim["mark"], np.int8))


def expected(export, streams):
    """The reference outputs of the real (unmarked) samples of a stimulus, stream after stream."""
    outs = [reference(export, codes, sp) for codes, sp in streams]
    return {k: np.concatenate([o[k] for o in outs]) for k in ("pc", "z", "dec", "dec2")}


# ----------------------------------------------------------------------------- Verilog
def _hex(v, w):
    return f"{w}'h{v & ((1 << w) - 1):0{(w + 3) // 4}X}"


def verilog(st, name):
    """The core as one Verilog-2001 module (synthesis and simulation)."""
    fe, C, G, PW = st["fe"], st["n_classes"], st["group"], st["pc_bits"]
    b = st["ema_bits"]
    ZW = PW + b + 1
    o = []
    w = o.append
    w(f"// {name}: streamed LUT network, generated by streamlut.rtl from its integer export. Do not edit.")
    w(f"// Front end: raw{' + envelope' if fe['env'] else ''}{' + speed' if fe['speed'] else ''}; "
      f"{len(st['layers'])} LUT layers {[L['width'] for L in st['layers']]}; {C} classes x {G} LUTs; R = {st['R']}.")
    w("`timescale 1ns / 1ps")
    w(f"module {name} (")
    w("    input  wire                 clk,")
    w("    input  wire                 rst,        // clears the valid pipeline only")
    w("    input  wire                 in_valid,")
    w("    input  wire                 in_first,   // first sample of a stream: the running averages restart")
    w("    input  wire                 in_mark,    // carried to out_mark unchanged (the pre-roll)")
    w("    input  wire                 in_speed,   // the speed bit (used only if the model reads it)")
    w(f"    input  wire signed [{CODE_BITS - 1}:0]   in_code,")
    w("    output reg                  out_valid,")
    w("    output reg                  out_mark,")
    w(f"    output reg  [{C * PW - 1}:0]          out_pc,     // popcount of class c at [{PW}*c +: {PW}]")
    w(f"    output reg  [{ZW * C - 1}:0]          out_z,      // running average of class c at [{ZW}*c +: {ZW}]")
    w("    output reg  [1:0]           out_dec,    // argmax of the running averages, ties to the lower class")
    w("    output reg                  out_dec2    // 3 classes: healthy (0) vs damaged (1); else = out_dec")
    w(");")
    w("    integer qa0, qa1, qp, qz;")
    # stage 0: input register
    w("    // stage 0: input register")
    w("    reg v0 = 1'b0, f0 = 1'b0, m0 = 1'b0, sp0 = 1'b0;")
    w(f"    reg signed [{CODE_BITS - 1}:0] x0 = 0;")
    w("    always @(posedge clk) begin")
    w("        v0 <= rst ? 1'b0 : in_valid;")
    w("        if (in_valid) begin x0 <= in_code; f0 <= in_first; m0 <= in_mark; sp0 <= in_speed; end")
    w("    end")
    vx, fx, mx, sx, xx = "v0", "f0", "m0", "sp0", "x0"
    if fe["env"]:
        w("    // envelope, stage E1: a = |x[t] - x[t-1]|")
        w(f"    reg signed [{CODE_BITS - 1}:0] xprev = 0, x1 = 0;")
        w(f"    reg [{CODE_BITS - 1}:0] a1 = 0;")
        w("    reg v1 = 1'b0, f1 = 1'b0, m1 = 1'b0, sp1 = 1'b0;")
        w(f"    wire signed [{CODE_BITS}:0] dlt = x0 - xprev;")
        w("    always @(posedge clk) begin")
        w("        v1 <= rst ? 1'b0 : v0;")
        w(f"        if (v0) begin xprev <= x0; a1 <= dlt[{CODE_BITS}] ? -dlt : dlt; x1 <= x0; f1 <= f0; m1 <= m0; sp1 <= sp0; end")
        w("    end")
        EW = CODE_BITS + int(st["env_len"] - 1).bit_length()
        w(f"    // envelope, stage E2: e[t] = e[t-1] + a[t] - a[t-{st['env_len']}]")
        w(f"    reg [{CODE_BITS - 1}:0] ah [0:{st['env_len'] - 1}];")
        w(f"    initial for (qa0 = 0; qa0 < {st['env_len']}; qa0 = qa0 + 1) ah[qa0] = 0;")
        w(f"    reg [{EW - 1}:0] e2 = 0;")
        w(f"    reg signed [{CODE_BITS - 1}:0] x2 = 0;")
        w("    reg v2 = 1'b0, f2 = 1'b0, m2 = 1'b0, sp2 = 1'b0;")
        w("    always @(posedge clk) begin")
        w("        v2 <= rst ? 1'b0 : v1;")
        w("        if (v1) begin")
        w(f"            e2 <= e2 + a1 - ah[{st['env_len'] - 1}];")
        w("            ah[0] <= a1;")
        w(f"            for (qa1 = 1; qa1 < {st['env_len']}; qa1 = qa1 + 1) ah[qa1] <= ah[qa1 - 1];")
        w("            x2 <= x1; f2 <= f1; m2 <= m1; sp2 <= sp1;")
        w("        end")
        w("    end")
        vx, fx, mx, sx, xx = "v2", "f2", "m2", "sp2", "x2"
    # thermometer
    n_src = st["n_src"]
    w(f"    // thermometer: {st['n_bits']} raw bits" + (f", {st['n_bits']} envelope bits" if fe["env"] else "")
      + (", the speed bit" if fe["speed"] else ""))
    w(f"    reg [{n_src - 1}:0] t0 = 0;")
    w("    reg vt = 1'b0, ft = 1'b0, mt = 1'b0;")
    w("    always @(posedge clk) begin")
    w(f"        vt <= rst ? 1'b0 : {vx};")
    w(f"        if ({vx}) begin")
    lo, hi = -(1 << (CODE_BITS - 1)), (1 << (CODE_BITS - 1)) - 1
    for i, T in enumerate(st["thr"]):
        T = int(T)
        if T < lo:
            w(f"            t0[{i}] <= 1'b1;")
        elif T >= hi:
            w(f"            t0[{i}] <= 1'b0;")
        else:
            w(f"            t0[{i}] <= ({xx} > $signed({_hex(T, CODE_BITS)}));")
    if fe["env"]:
        emax = (1 << EW) - 1
        for i, T in enumerate(st["thr_env"]):
            T = int(T)
            k = st["n_bits"] + i
            if T < 0:
                w(f"            t0[{k}] <= 1'b1;")
            elif T >= emax:
                w(f"            t0[{k}] <= 1'b0;")
            else:
                w(f"            t0[{k}] <= (e2 > {_hex(T, EW)});")
    if fe["speed"]:
        w(f"            t0[{n_src - 1}] <= {sx};")
    w(f"            ft <= {fx}; mt <= {mx};")
    w("        end")
    w("    end")
    # layers
    prev, pv, pf, pm = "t0", "vt", "ft", "mt"
    for li, L in enumerate(st["layers"]):
        tag = f"l{li + 1}"
        W = L["width"]
        w(f"    // layer {li + 1}: {W} LUTs, inputs {L['n_in']} bits at delays {L['delays']}")
        for c in sorted(L["sr"]):
            D = L["sr"][c]
            w(("    (* srl_style = \"srl\" *) " if D >= 4 else "    ") + f"reg [{D - 1}:0] sr_{tag}_{c} = 0;")
        w(f"    reg [{W - 1}:0] {tag} = 0;")
        w(f"    reg v{tag} = 1'b0, f{tag} = 1'b0, m{tag} = 1'b0;")
        for i, lut in enumerate(L["luts"]):
            w(f"    localparam [{2 ** L['n'] - 1}:0] I_{tag}_{i} = {_hex(lut['init'], 2 ** L['n'])};")
        w("    always @(posedge clk) begin")
        w(f"        v{tag} <= rst ? 1'b0 : {pv};")
        w(f"        if ({pv}) begin")
        for c in sorted(L["sr"]):
            D = L["sr"][c]
            w(f"            sr_{tag}_{c} <= " + (f"{prev}[{c}];" if D == 1 else f"{{sr_{tag}_{c}[{D - 2}:0], {prev}[{c}]}};"))
        for i, lut in enumerate(L["luts"]):
            sig = [f"{prev}[{c}]" if d == 0 else f"sr_{tag}_{c}[{d - 1}]" for c, d in lut["ins"]]
            addr = sig if st["msb_first"] else sig[::-1]        # concatenation is MSB first
            w(f"            {tag}[{i}] <= I_{tag}_{i}[{{{', '.join(addr)}}}];")
        w(f"            f{tag} <= {pf}; m{tag} <= {pm};")
        w("        end")
        w("    end")
        prev, pv, pf, pm = tag, f"v{tag}", f"f{tag}", f"m{tag}"
    # popcount: sums of 6 (stage P1), then a balanced adder tree (stage P2)
    w(f"    // popcount per class ({G} LUT outputs each): sums of 6, registered; then a balanced adder tree, registered")
    groups = [list(range(k, min(k + 6, G))) for k in range(0, G, 6)]
    for c in range(C):
        for k, g in enumerate(groups):
            w(f"    reg [2:0] g{c}_{k} = 0;")
    w("    reg vg = 1'b0, fg = 1'b0, mg = 1'b0;")
    w("    always @(posedge clk) begin")
    w(f"        vg <= rst ? 1'b0 : {pv};")
    w(f"        if ({pv}) begin")
    for c in range(C):
        for k, g in enumerate(groups):
            terms = " + ".join(f"{{2'b0, {prev}[{c * G + i}]}}" for i in g)
            w(f"            g{c}_{k} <= {terms};")
    w(f"            fg <= {pf}; mg <= {pm};")
    w("        end")
    w("    end")
    w(f"    reg [{PW - 1}:0] pc [0:{C - 1}];")
    w(f"    initial for (qp = 0; qp < {C}; qp = qp + 1) pc[qp] = 0;")
    w("    reg vp = 1'b0, fp = 1'b0, mp = 1'b0;")
    for c in range(C):
        level = [(f"g{c}_{k}", 3, len(g)) for k, g in enumerate(groups)]     # (signal, width, max value)
        depth = 0
        while len(level) > 1:
            nxt = []
            for j in range(0, len(level) - 1, 2):
                (a, wa, ma), (b_, wb, mb) = level[j], level[j + 1]
                m = ma + mb
                wn = max(int(m).bit_length(), 1)
                name = f"s{c}_{depth}_{j // 2}"
                w(f"    wire [{wn - 1}:0] {name} = {{{{{wn - wa}{{1'b0}}}}, {a}}} + {{{{{wn - wb}{{1'b0}}}}, {b_}}};"
                  if wn > max(wa, wb) else f"    wire [{wn - 1}:0] {name} = {a} + {b_};")
                nxt.append((name, wn, m))
            if len(level) % 2:
                nxt.append(level[-1])
            level, depth = nxt, depth + 1
        top, wt, _ = level[0]
        w(f"    wire [{PW - 1}:0] cnt{c} = " + (f"{{{{{PW - wt}{{1'b0}}}}, {top}}};" if PW > wt else f"{top};"))
    w("    always @(posedge clk) begin")
    w("        vp <= rst ? 1'b0 : vg;")
    w("        if (vg) begin")
    for c in range(C):
        w(f"            pc[{c}] <= cnt{c};")
    w("            fp <= fg; mp <= mg;")
    w("        end")
    w("    end")
    # running averages
    nz = C + (1 if C == 3 else 0)
    w(f"    // running averages: Z <- Z + s - (Z >> {b}); Z <- s on the first sample of a stream")
    w(f"    reg [{ZW - 1}:0] z [0:{nz - 1}];")
    w(f"    reg [{PW - 1}:0] pcz [0:{C - 1}];")
    w(f"    initial begin for (qz = 0; qz < {nz}; qz = qz + 1) z[qz] = 0; for (qz = 0; qz < {C}; qz = qz + 1) pcz[qz] = 0; end")
    w("    reg vz = 1'b0, mz = 1'b0;")
    w(f"    wire [{PW - 1}:0] sfault = " + ("(pc[1] > pc[2]) ? pc[1] : pc[2];" if C == 3 else "pc[1];"))
    w("    always @(posedge clk) begin")
    w("        vz <= rst ? 1'b0 : vp;")
    w("        if (vp) begin")
    for c in range(C):
        w(f"            z[{c}] <= fp ? {{{{{ZW - PW}{{1'b0}}}}, pc[{c}]}} : z[{c}] + pc[{c}] - (z[{c}] >> {b});")
        w(f"            pcz[{c}] <= pc[{c}];")
    if C == 3:
        w(f"            z[3] <= fp ? {{{{{ZW - PW}{{1'b0}}}}, sfault}} : z[3] + sfault - (z[3] >> {b});")
    w("            mz <= mp;")
    w("        end")
    w("    end")
    # decisions
    w("    // decisions: argmax, ties to the lower class")
    w("    always @(posedge clk) begin")
    w("        out_valid <= rst ? 1'b0 : vz;")
    w("        if (vz) begin")
    w("            out_mark <= mz;")
    if C == 3:
        w("            out_dec <= (z[0] >= z[1] && z[0] >= z[2]) ? 2'd0 : ((z[1] >= z[2]) ? 2'd1 : 2'd2);")
        w("            out_dec2 <= (z[3] > z[0]);")
    else:
        w("            out_dec <= (z[1] > z[0]) ? 2'd1 : 2'd0;")
        w("            out_dec2 <= (z[1] > z[0]);")
    for c in range(C):
        w(f"            out_pc[{PW * c} +: {PW}] <= pcz[{c}];")
        w(f"            out_z[{ZW * c} +: {ZW}] <= z[{c}];")
    w("        end")
    w("    end")
    w("    initial begin out_valid = 1'b0; out_mark = 1'b0; out_pc = 0; out_z = 0; out_dec = 0; out_dec2 = 0; end")
    w("endmodule")
    return "\n".join(o) + "\n"


def testbench(st, name, gap=0):
    """Self-checking testbench (iverilog, Verilator --binary --timing, Vivado xsim). Reads
    stim.txt (hex: code flags; flags bit 0 first, bit 1 mark, bit 2 speed) and expect.txt (hex:
    popcounts, decision, healthy-vs-damaged; one line per unmarked sample), drives one sample
    per clock (or every 1 + gap clocks), compares every unmarked output and prints a summary."""
    C, PW = st["n_classes"], st["pc_bits"]
    ZW = PW + st["ema_bits"] + 1
    rd = " ".join(["%h"] * (C + 2))
    pcs = ", ".join(f"e_pc{c}" for c in range(C))
    return f"""// testbench for {name}, generated by streamlut.rtl. Usage: see hw/README.md
`timescale 1ns / 1ps
module tb;
    reg clk = 1'b0, rst = 1'b1, in_valid = 1'b0, in_first = 1'b0, in_mark = 1'b0, in_speed = 1'b0;
    reg signed [{CODE_BITS - 1}:0] in_code = 0;
    wire out_valid, out_mark, out_dec2;
    wire [1:0] out_dec;
    wire [{C * PW - 1}:0] out_pc;
    wire [{ZW * C - 1}:0] out_z;
    {name} dut (.clk(clk), .rst(rst), .in_valid(in_valid), .in_first(in_first), .in_mark(in_mark),
               .in_speed(in_speed), .in_code(in_code), .out_valid(out_valid), .out_mark(out_mark),
               .out_pc(out_pc), .out_z(out_z), .out_dec(out_dec), .out_dec2(out_dec2));
    always #5 clk = ~clk;
    integer fs, fe, r1, r2, code, flags, n_in, n_out, n_bad, n_marked, done, g;
    reg [31:0] {pcs}, e_dec, e_dec2;
    initial begin
        fs = $fopen("stim.txt", "r");
        fe = $fopen("expect.txt", "r");
        if (fs == 0 || fe == 0) begin $display("ERROR: stim.txt or expect.txt not found"); $finish; end
        n_in = 0; n_out = 0; n_bad = 0; n_marked = 0; done = 0;
        repeat (3) @(posedge clk);
        rst <= 1'b0;
        while (!done) begin
            r1 = $fscanf(fs, "%h %h\\n", code, flags);
            if (r1 != 2) done = 1;
            else begin
                @(negedge clk);
                in_code = code[{CODE_BITS - 1}:0]; in_first = flags[0]; in_mark = flags[1]; in_speed = flags[2];
                in_valid = 1'b1;
                n_in = n_in + 1;
                @(posedge clk);
                #1 in_valid = 1'b0;
                for (g = 0; g < {gap}; g = g + 1) @(posedge clk);
            end
        end
        repeat (40) @(posedge clk);
        $display("RESULT: %0d samples in, %0d checked, %0d pre-roll, %0d MISMATCHES", n_in, n_out, n_marked, n_bad);
        if (n_bad == 0 && n_out > 0 && n_out + n_marked == n_in) $display("PASS: bit-exact");
        else $display("FAIL");
        $finish;
    end
    always @(posedge clk) begin
        if (out_valid) begin
            if (out_mark) n_marked = n_marked + 1;
            else begin
                r2 = $fscanf(fe, "{rd}\\n", {pcs}, e_dec, e_dec2);
                if (r2 != {C + 2}) begin
                    n_bad = n_bad + 1;
                    if (n_bad <= 10) $display("output %0d: expect.txt ended early", n_out);
                end else if ({" || ".join(f"out_pc[{PW * c} +: {PW}] != e_pc{c}[{PW - 1}:0]" for c in range(C))}
                             || out_dec != e_dec[1:0] || out_dec2 != e_dec2[0]) begin
                    n_bad = n_bad + 1;
                    if (n_bad <= 10) $display("MISMATCH at output %0d: got pc %h dec %0d dec2 %0d, expected {' '.join(['%h'] * C)} %0d %0d",
                                              n_out, out_pc, out_dec, out_dec2, {pcs}, e_dec, e_dec2);
                end
                n_out = n_out + 1;
            end
        end
    end
endmodule
"""


_HEX = np.frombuffer(b"0123456789abcdef", np.uint8)


def _hex_lines(columns, widths):
    """Text lines of zero-padded hex fields, built as one byte array (no Python objects per value)."""
    n = len(columns[0])
    parts = []
    for i, (v, w) in enumerate(zip(columns, widths)):
        v = np.asarray(v, np.int64)
        if i:
            parts.append(np.full((n, 1), ord(" "), np.uint8))
        digits = np.empty((n, w), np.uint8)
        for k in range(w):
            digits[:, w - 1 - k] = _HEX[(v >> (4 * k)) & 0xF]
        parts.append(digits)
    parts.append(np.full((n, 1), ord("\n"), np.uint8))
    return np.concatenate(parts, axis=1).tobytes()


def _stim_bytes(stim):
    code = np.asarray(stim["code"], np.int64) & ((1 << CODE_BITS) - 1)
    flags = np.asarray(stim["first"], np.int64) | (np.asarray(stim["mark"], np.int64) << 1) | \
        (np.asarray(stim["speed"], np.int64) << 2)
    return _hex_lines([code, flags], [3, 1])


def _expect_bytes(exp):
    pc = np.asarray(exp["pc"], np.int64)
    w = max(1, (int(pc.max(initial=0)).bit_length() + 3) // 4) if pc.size else 1
    w = max(w, 2)
    return _hex_lines([pc[:, c] for c in range(pc.shape[1])] + [exp["dec"], exp["dec2"]],
                      [w] * pc.shape[1] + [1, 1])


def write_stimulus(path_stim, path_expect, stim, exp):
    """stim.txt: one line per input sample, 'code flags' in hex (code as 12-bit two's complement);
    expect.txt: one line per unmarked sample, 'pc_0 .. pc_C-1 dec dec2' in hex (zero-padded)."""
    with open(path_stim, "wb") as f:
        f.write(_stim_bytes(stim))
    with open(path_expect, "wb") as f:
        f.write(_expect_bytes(exp))
    return dict(samples=len(stim["code"]), checked=len(exp["dec"]))


def write_streams(path_stim, path_expect, export, streams, chunk=32768):
    """The same two files for many streams, written stream by stream (each with its R-1 pre-roll),
    so memory stays bounded however long the test set is."""
    R = int(export["R"])
    n_in = n_chk = 0
    with open(path_stim, "wb") as fs, open(path_expect, "wb") as fe:
        for codes, sp in streams:
            stim = stimulus(R, [(codes, sp)])
            fs.write(_stim_bytes(stim))
            fe.write(_expect_bytes(reference(export, codes, sp, chunk=chunk)))
            n_in, n_chk = n_in + len(stim["code"]), n_chk + len(codes)
    return dict(samples=n_in, checked=n_chk)


def read_stimulus(path_stim):
    """Inverse of write_stimulus for stim.txt (the testbench's reading of it)."""
    raw = np.loadtxt(path_stim, dtype=str, ndmin=2)
    code = np.array([int(c, 16) for c in raw[:, 0]], np.int64)
    code = np.where(code >= 1 << (CODE_BITS - 1), code - (1 << CODE_BITS), code)
    flags = np.array([int(f, 16) for f in raw[:, 1]], np.int64)
    return dict(code=code, first=(flags & 1).astype(np.int8), mark=((flags >> 1) & 1).astype(np.int8),
                speed=((flags >> 2) & 1).astype(np.int8))


def check_files(st, path_stim, path_expect):
    """What the testbench does, in Python: run `simulate` on stim.txt and compare every unmarked
    output with expect.txt. Returns the testbench's RESULT line (used to test the file formats)."""
    stim = read_stimulus(path_stim)
    sim = simulate(st, stim)
    keep = sim["mark"] == 0
    exp = np.loadtxt(path_expect, dtype=str, ndmin=2)
    exp = np.vectorize(lambda v: int(v, 16))(exp).astype(np.int64)
    got = np.concatenate([sim["pc"][keep], sim["dec"][keep, None], sim["dec2"][keep, None]], axis=1)
    n = min(len(got), len(exp))
    bad = int((got[:n] != exp[:n]).any(axis=1).sum()) + abs(len(got) - len(exp))
    n_in, n_mark = len(stim["code"]), int((~keep).sum())
    ok = bad == 0 and int(keep.sum()) > 0 and int(keep.sum()) + n_mark == n_in
    return (f"RESULT: {n_in} samples in, {int(keep.sum())} checked, {n_mark} pre-roll, {bad} MISMATCHES\n"
            + ("PASS: bit-exact" if ok else "FAIL"))


def parse_result(text):
    """The testbench's summary line -> dict (or None if the run did not finish)."""
    import re
    m = re.search(r"RESULT: (\d+) samples in, (\d+) checked, (\d+) pre-roll, (\d+) MISMATCHES", text)
    if not m:
        return None
    n_in, n_out, n_mark, n_bad = (int(g) for g in m.groups())
    return dict(samples=n_in, checked=n_out, preroll=n_mark, mismatches=n_bad, passed="PASS: bit-exact" in text)


PARTS = dict(a35t="xc7a35tcpg236-1", s15="xc7s15csga225-1")     # Cmod A7-35T; Einhaus et al.'s Spartan-7 S15


def vivado_files(builds, period_ns=10.0):
    """Tcl for out-of-context synthesis + implementation of each (name, part key) in one Vivado
    session (one in-memory project per build), with utilisation, timing and vectorless power
    reports. A failing build (for example a device that is not installed) is reported and skipped."""
    lines = [
        "# Run in the Vivado Tcl Shell:   cd C:/streamlut_hw   then   source run_all.tcl",
        "# Out-of-context builds (no I/O pins): resources, timing at the target clock, vectorless power.",
        "set here [pwd]",
        "proc build {here name part period} {",
        "    cd $here/$name",
        "    set out ${name}_${part}",
        "    set f [open clock.xdc w]",
        "    puts $f \"create_clock -period $period -name clk \\[get_ports clk\\]\"",
        "    close $f",
        "    create_project -in_memory -part $part",
        "    read_verilog ${name}.v",
        "    read_xdc -mode out_of_context clock.xdc",
        "    synth_design -top $name -part $part -mode out_of_context",
        "    opt_design",
        "    place_design",
        "    route_design",
        "    report_utilization -file ${out}_util.txt",
        "    report_utilization -hierarchical -file ${out}_util_hier.txt",
        "    report_timing_summary -file ${out}_timing.txt",
        "    report_power -file ${out}_power.txt",
        "    close_project",
        "    cd $here",
        "}",
        "set failed {}",
    ]
    for name, key in builds:
        lines.append(f"if {{[catch {{build $here {name} {PARTS[key]} {period_ns:.3f}}} err]}} "
                     f"{{ puts \"BUILD FAILED: {name} {PARTS[key]}: $err\"; lappend failed {name}_{key}; "
                     f"catch {{close_project}}; cd $here }}")
    lines.append('puts "ALL BUILDS DONE; failed: $failed"')
    return "\n".join(lines) + "\n"


def self_test(verbose=True):
    """simulate (the hardware's arithmetic on the explicit wiring, with pre-roll and state carried
    across streams) equals reference (the Python models) on random C-like models: raw, and
    envelope + speed; plus the Verilog and testbench render."""
    rng = np.random.default_rng(7)

    def random_export(fe, n_classes=3, widths=(6, 6, 6), dil=(1, 4, 16), head=9, n=6):
        fe = pn.fe_norm(fe)
        thr = np.sort(rng.choice(np.arange(-300, 300), 8, replace=False)) + 0.5
        thr_env = np.sort(rng.choice(np.arange(0, 2000), 8, replace=False)) + 0.5 if fe["env"] else None
        n_in = pn.fe_n_src(fe, 8)
        layers = []
        for wd, d in zip(widths, dil):
            delays = (0, d, 2 * d)
            layers.append(dict(delays=np.array(delays), n_src=n_in, width=wd,
                               mapping=rng.integers(0, n_in * 3, size=(wd, n)),
                               table=rng.integers(0, 2, size=(wd, 2 ** n)).astype(np.uint8)))
            n_in = wd
        layers.append(dict(delays=np.array([0]), n_src=n_in, width=head,
                           mapping=rng.integers(0, n_in, size=(head, n)),
                           table=rng.integers(0, 2, size=(head, 2 ** n)).astype(np.uint8)))
        R = 1 + 2 * sum(dil) + (pn.ENV_LEN if fe["env"] else 0)
        return dict(thr=thr.astype(np.float32), layers=layers, n_classes=n_classes, tau=1.0, msb_first=False,
                    R=R, fe=fe, thr_env=None if thr_env is None else thr_env.astype(np.float32))

    for fe in (pn.FE_RAW, pn.FE_PHYS):
        ex = random_export(fe)
        st = structure(ex)
        streams = [(rng.integers(-400, 400, int(rng.integers(150, 400))), int(rng.integers(0, 2))) for _ in range(4)]
        streams[1] = (np.full(200, 380), 1)                  # a long constant stretch, then a jump
        stim = stimulus(ex["R"], streams)
        sim = simulate(st, stim)
        keep = sim["mark"] == 0
        exp = expected(ex, streams)
        for k in ("pc", "z", "dec", "dec2"):
            assert np.array_equal(sim[k][keep], exp[k]), (fe, k)
        small = [reference(ex, c, sp, chunk=37) for c, sp in streams]          # chunked = whole stream
        for k in ("pc", "z", "dec", "dec2"):
            assert np.array_equal(np.concatenate([o[k] for o in small]), exp[k]), (fe, "chunk", k)
        assert sim["dec"].min() >= 0 and np.unique(exp["dec"]).size >= 1
        v = verilog(st, "core")
        assert v.count("module core") == 1 and v.count("endmodule") == 1 and "I_l4_8" in v
        tb = testbench(st, "core")
        assert "core dut" in tb
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            ps, pe = os.path.join(d, "stim.txt"), os.path.join(d, "expect.txt")
            info = write_stimulus(ps, pe, stim, exp)
            ps2, pe2 = os.path.join(d, "stim2.txt"), os.path.join(d, "expect2.txt")
            assert write_streams(ps2, pe2, ex, streams, chunk=53) == info
            assert open(ps, "rb").read() == open(ps2, "rb").read() and open(pe, "rb").read() == open(pe2, "rb").read()
            res = parse_result(check_files(st, ps, pe))
            assert res == dict(samples=info["samples"], checked=info["checked"], preroll=info["samples"] - info["checked"],
                               mismatches=0, passed=True), res
            exp_bad = dict(exp, dec=exp["dec"].copy())
            exp_bad["dec"][5] = (exp_bad["dec"][5] + 1) % 3
            write_stimulus(ps, pe, stim, exp_bad)
            res = parse_result(check_files(st, ps, pe))
            assert res["mismatches"] == 1 and not res["passed"]
    # the 2-class form, and the thermometer at the code range's edges
    ex = random_export(pn.FE_RAW, n_classes=2, head=8)
    ex["thr"][0], ex["thr"][-1] = -5000.5, 5000.5
    st = structure(ex)
    streams = [(rng.integers(-2048, 2048, 300), 0)]
    stim = stimulus(ex["R"], streams)
    sim, exp = simulate(st, stim), expected(ex, streams)
    for k in ("pc", "z", "dec", "dec2"):
        assert np.array_equal(sim[k][sim["mark"] == 0], exp[k]), k
    v = verilog(st, "core2")
    assert "t0[0] <= 1'b1;" in v and "t0[7] <= 1'b0;" in v
    if verbose:
        print("RTL self-test: PASS (explicit wiring + hardware arithmetic = the Python models, raw and envelope + speed, "
              "2 and 3 classes, state across streams)")
    return True
