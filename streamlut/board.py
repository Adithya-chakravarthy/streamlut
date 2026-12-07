"""Week 8: the board test on the Cmod A7-35T. The PC streams every test sample of a fold to the FPGA
over the USB-UART; the FPGA runs the generated core (rtl.verilog) at 100 MHz and sends back one byte
per output sample (the class decision and the healthy-vs-damaged decision) and, per stream, a
report with the number of outputs and a CRC-32 of every popcount and running average. The PC
compares every byte with the Python reference (rtl.reference), so the board is checked on the same
numbers as the paper's results.

Link: 8N1 at BAUD (CPB clocks per bit at 100 MHz). PC -> FPGA, two bytes per word:
  byte A = 0 a6..a0, then byte B = 1 b6..b0 (bit 7 frames the pair: a lost byte costs one word and
  sets an error flag); word = b6..b0 a6..a0 (14 bits):
    sample:  word[13] = 0, word[12] = mark (pre-roll), word[11:0] = code (12-bit two's complement)
    command: word[13] = 1, word[12:7] = op, word[6:0] = arg
      START  (op 1, arg[0] = the stream's speed bit): the next unmarked sample is the stream's first;
             the output counts and the CRC restart
      REPORT (op 2): the report packet, once every sample before it is done
      ID     (op 3): clears the error flags; the identification packet
FPGA -> PC: one byte per unmarked output, 0xA0 | dec2 << 2 | dec; the packets below (little endian).
Commands wait until every sample before them has left the core, so the bytes back are in the order
of the words sent, and the expected byte stream is fixed: `stream_bytes` writes it from the
reference, `emulate` computes it independently from the protocol and the hardware arithmetic
(rtl.simulate), and the board's Verilog is checked against it at the UART pins (iverilog,
Verilator) before it goes on the board.
"""
from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import numpy as np

from . import pilot_np as pn
from . import rtl

CLK_HZ = 100_000_000
BAUD = 2_000_000
CPB = CLK_HZ // BAUD                      # 50 clocks per bit
OP_START, OP_REPORT, OP_ID = 1, 2, 3
DEC_BASE = 0xA0
ERR_BITS = ("frame", "stop", "word", "command", "fifo", "crc")      # bit 0 .. bit 5 of the error flags
ERR_FRAME, ERR_CMD = 1, 8
MMCM = dict(CLKIN1_PERIOD="83.333", DIVCLK_DIVIDE="1", CLKFBOUT_MULT_F="50.000", CLKOUT0_DIVIDE_F="6.000")  # 12 MHz -> 100 MHz, VCO 600 MHz
STRAY = b"\x81\x05"                       # a B byte with no A, then a lone A: both flagged, then cleared by ID

# packets: (field, bits, fixed value or None). The Python packer and the Verilog concatenation are
# both built from these lists, so the two cannot disagree on the layout.
REPORT_LAYOUT = (("head", 8, 0x5A), ("n_out", 32, None), ("crc", 32, None), ("n_pre", 16, None),
                 ("errors", 8, None), ("tail", 8, 0xA5))
ID_LAYOUT = (("head", 8, 0x49), ("design_id", 32, None), ("R", 16, None), ("C", 8, None), ("PW", 8, None),
             ("ZW", 8, None), ("FE", 8, None), ("cpb", 16, None), ("tail", 8, 0xA5))
REPORT_LEN = sum(w for _, w, _ in REPORT_LAYOUT) // 8          # 13
ID_LEN = sum(w for _, w, _ in ID_LAYOUT) // 8                  # 14


def pack(layout, **values):
    out = b""
    for name, bits, fixed in layout:
        v = fixed if fixed is not None else int(values[name])
        assert 0 <= v < 1 << bits, (name, v)
        out += int(v).to_bytes(bits // 8, "little")
    return out


def unpack(layout, data):
    out, i = {}, 0
    for name, bits, _ in layout:
        out[name] = int.from_bytes(bytes(data[i:i + bits // 8]), "little")
        i += bits // 8
    return out


def _vconcat(layout, exprs):
    """The packet as one Verilog concatenation, first field in the low bits (= first byte sent)."""
    parts = []
    for name, bits, fixed in layout:
        parts.append(f"{bits}'h{fixed:0{bits // 4}X}" if fixed is not None else exprs[name])
    return "{" + ", ".join(reversed(parts)) + "}"


# ----------------------------------------------------------------------------- the design's numbers
def dims(st):
    C, PW = int(st["n_classes"]), int(st["pc_bits"])
    ZW = PW + int(st["ema_bits"]) + 1
    PB, ZB = (PW + 7) // 8, (ZW + 7) // 8
    fe = st["fe"]
    return dict(C=C, PW=PW, ZW=ZW, PB=PB, ZB=ZB, NB=C * (PB + ZB) * 8, R=int(st["R"]),
                FE=int(fe["env"]) | int(fe["speed"]) << 1)


def design_id(core_verilog):
    """32-bit identity of a generated core: the CRC-32 of its Verilog text."""
    return zlib.crc32(core_verilog.encode()) & 0xFFFFFFFF


def id_packet(st, did, cpb=CPB):
    d = dims(st)
    return pack(ID_LAYOUT, design_id=did, R=d["R"], C=d["C"], PW=d["PW"], ZW=d["ZW"], FE=d["FE"], cpb=cpb)


def report_packet(n_out, crc, n_pre, errors=0):
    return pack(REPORT_LAYOUT, n_out=n_out, crc=crc, n_pre=n_pre, errors=errors)


# ----------------------------------------------------------------------------- words and bytes
def sample_words(codes, mark):
    return (np.asarray(codes, np.int64) & 0xFFF) | (int(mark) << 12)


def cmd_word(op, arg=0):
    return (1 << 13) | ((int(op) & 0x3F) << 7) | (int(arg) & 0x7F)


def word_bytes(words):
    w = np.atleast_1d(np.asarray(words, np.int64))
    out = np.empty((len(w), 2), np.uint8)
    out[:, 0] = w & 0x7F
    out[:, 1] = 0x80 | ((w >> 7) & 0x7F)
    return out.tobytes()


def decision_bytes(dec, dec2):
    return (DEC_BASE | (np.asarray(dec2, np.int64) << 2) | np.asarray(dec, np.int64)).astype(np.uint8).tobytes()


def crc_payload(pc, z, st):
    """Per output, the bytes the board's CRC covers: each popcount (PB bytes), then each running
    average (ZB bytes), little endian. Shape (n, C * (PB + ZB))."""
    d = dims(st)
    pc, z = np.asarray(pc, np.int64), np.asarray(z, np.int64)
    cols = [(pc[:, c] >> (8 * k)) & 0xFF for c in range(d["C"]) for k in range(d["PB"])]
    cols += [(z[:, c] >> (8 * k)) & 0xFF for c in range(d["C"]) for k in range(d["ZB"])]
    assert pc.min(initial=0) >= 0 and pc.max(initial=0) < 1 << d["PW"] and z.min(initial=0) >= 0 and z.max(initial=0) < 1 << d["ZW"]
    return np.stack(cols, axis=1).astype(np.uint8).reshape(len(pc), -1)


def crc_bitserial(payload_rows):
    """The board's CRC, bit by bit as the Verilog does it (LSB first, reflected 0xEDB88320,
    start 0xFFFFFFFF, inverted at the end): must equal zlib.crc32 (checked in the self-test)."""
    crc = 0xFFFFFFFF
    for row in np.asarray(payload_rows, np.uint8):
        for byte in row:
            for k in range(8):
                fb = (crc ^ (int(byte) >> k)) & 1
                crc = (crc >> 1) ^ (0xEDB88320 if fb else 0)
    return crc ^ 0xFFFFFFFF


def stream_bytes(export, st, codes, speed, chunk=32768):
    """One stream: the words the PC sends (START, R-1 pre-roll zeros, the samples, REPORT) and the
    bytes the board must send back (one per sample, then the report), from the reference."""
    R = int(export["R"])
    ref = rtl.reference(export, codes, speed, chunk=chunk)
    words = np.concatenate([[cmd_word(OP_START, speed)], sample_words(np.zeros(R - 1), 1),
                            sample_words(codes, 0), [cmd_word(OP_REPORT)]])
    crc = zlib.crc32(crc_payload(ref["pc"], ref["z"], st).tobytes()) & 0xFFFFFFFF
    back = decision_bytes(ref["dec"], ref["dec2"]) + report_packet(len(codes), crc, R - 1)
    return word_bytes(words), back, dict(n=int(len(codes)), speed=int(speed), crc=int(crc),
                                         decisions=np.bincount(ref["dec"], minlength=st["n_classes"]).tolist())


def write_board_files(folder, export, streams, did, name, labels=None, chunk=32768, cpb=CPB):
    """tx.bin (every byte the PC sends), rx_expect.bin (every byte the board must send back) and
    index.json for streams [(codes, speed)], written stream by stream (bounded memory)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    st = rtl.structure(export)
    d = dims(st)
    idx = []
    with open(folder / "tx.bin", "wb") as ft, open(folder / "rx_expect.bin", "wb") as fr:
        t0, r0 = word_bytes(cmd_word(OP_ID)), id_packet(st, did, cpb)
        ft.write(t0)
        fr.write(r0)
        to, ro = len(t0), len(r0)
        for i, (codes, sp) in enumerate(streams):
            t, r, info = stream_bytes(export, st, codes, sp, chunk)
            ft.write(t)
            fr.write(r)
            info.update(stream=i, label=None if labels is None else labels[i], tx_offset=to, tx_len=len(t),
                        rx_offset=ro, rx_len=len(r))
            idx.append(info)
            to, ro = to + len(t), ro + len(r)
    index = dict(name=name, design_id=f"{did:08X}", baud=CLK_HZ // cpb, cpb=cpb, clk_hz=CLK_HZ, R=d["R"],
                 C=d["C"], PW=d["PW"], ZW=d["ZW"], FE=d["FE"], report_len=REPORT_LEN, id_len=ID_LEN,
                 tx_bytes=to, rx_bytes=ro, samples=int(sum(s["n"] for s in idx)), preroll=len(idx) * (d["R"] - 1),
                 streams=idx, err_bits=list(ERR_BITS))
    (folder / "index.json").write_text(json.dumps(index, indent=1))
    return index


# ----------------------------------------------------------------------------- the board in Python
def emulate(st, tx, did, cpb=CPB):
    """The board's answer to the bytes tx, from the protocol and the core's hardware arithmetic
    (rtl.simulate on every sample in order, its state carried across streams), independently of
    the reference. Returns (bytes back, avail): avail[i] = bytes sent back once tx[:i+1] is in."""
    data = bytes(tx)
    events, have_a, a, errs = [], False, 0, 0
    for i, v in enumerate(data):
        if v < 0x80:
            if have_a:
                errs |= ERR_FRAME
            have_a, a = True, v
        elif have_a:
            have_a = False
            w = ((v & 0x7F) << 7) | a
            events.append((w, i, errs))
            op = (w >> 7) & 0x3F
            if w >> 13 and op == OP_ID:
                errs = 0
            elif w >> 13 and op not in (OP_START, OP_REPORT):
                errs |= ERR_CMD
        else:
            errs |= ERR_FRAME
    code, first, mark, speed = [], [], [], []
    armed, sp = False, 0
    for w, _, _ in events:
        if not w >> 13:
            m = (w >> 12) & 1
            c = w & 0xFFF
            code.append(c - 4096 if c >= 2048 else c)
            mark.append(m)
            speed.append(sp)
            first.append(int(armed and not m))
            if not m:
                armed = False
        elif (w >> 7) & 0x3F == OP_START:
            armed, sp = True, w & 1
    sim = None
    if code:
        sim = rtl.simulate(st, dict(code=np.array(code), first=np.array(first, np.int8), mark=np.array(mark, np.int8),
                                    speed=np.array(speed, np.int8)))
        rows = crc_payload(sim["pc"], sim["z"], st)
    out, avail = bytearray(), np.zeros(len(data), np.int64)
    k, n_out, n_pre, crc = 0, 0, 0, 0
    for w, i, e in events:
        if not w >> 13:
            if sim["mark"][k]:
                n_pre += 1
            else:
                out.append(DEC_BASE | int(sim["dec2"][k]) << 2 | int(sim["dec"][k]))
                n_out += 1
                crc = zlib.crc32(rows[k].tobytes(), crc)
            k += 1
        else:
            op = (w >> 7) & 0x3F
            if op == OP_START:
                n_out, n_pre, crc = 0, 0, 0
            elif op == OP_REPORT:
                out += report_packet(n_out, crc & 0xFFFFFFFF, n_pre, e)
            elif op == OP_ID:
                out += id_packet(st, did, cpb)
        avail[i] = len(out)
    return bytes(out), np.maximum.accumulate(avail) if len(avail) else avail


# ----------------------------------------------------------------------------- Verilog
def uart_verilog():
    return """// uart.v: 8N1 UART receiver and transmitter, CPB clocks per bit. Generated by streamlut.board. Do not edit.
`timescale 1ns / 1ps
module uart_rx #(parameter CPB = 50) (
    input  wire       clk,
    input  wire       rx,
    output reg        valid = 1'b0,      // one cycle per byte received
    output reg  [7:0] data = 8'd0,
    output reg        stop_err = 1'b0    // one cycle: the stop bit was 0 (the byte is dropped)
);
    reg  [2:0] s = 3'b111;                // synchroniser
    always @(posedge clk) s <= {s[1:0], rx};
    wire r = s[2];
    localparam IDLE = 2'd0, START = 2'd1, DATA = 2'd2, STOP = 2'd3;
    reg  [1:0] state = IDLE;
    reg [15:0] cnt = 16'd0;
    reg  [2:0] nb = 3'd0;
    reg  [7:0] sh = 8'd0;
    always @(posedge clk) begin
        valid <= 1'b0;
        stop_err <= 1'b0;
        case (state)
            IDLE: begin
                cnt <= 16'd0;
                if (!r) state <= START;
            end
            START: if (cnt == CPB / 2 - 1) begin            // the middle of the start bit
                cnt <= 16'd0;
                nb <= 3'd0;
                state <= r ? IDLE : DATA;                     // shorter than half a bit: a glitch
            end else cnt <= cnt + 16'd1;
            DATA: if (cnt == CPB - 1) begin                   // the middle of each data bit, LSB first
                cnt <= 16'd0;
                sh <= {r, sh[7:1]};
                if (nb == 3'd7) state <= STOP;
                else nb <= nb + 3'd1;
            end else cnt <= cnt + 16'd1;
            default: if (cnt == CPB - 1) begin                // STOP: the middle of the stop bit
                cnt <= 16'd0;
                state <= IDLE;
                if (r) begin
                    valid <= 1'b1;
                    data <= sh;
                end else stop_err <= 1'b1;
            end else cnt <= cnt + 16'd1;
        endcase
    end
endmodule

module uart_tx #(parameter CPB = 50) (
    input  wire       clk,
    input  wire       start,              // taken when not busy
    input  wire [7:0] data,
    output reg        tx = 1'b1,
    output reg        busy = 1'b0
);
    reg  [8:0] sh = 9'h1FF;               // the data bits, then the stop bit
    reg  [3:0] nb = 4'd0;
    reg [15:0] cnt = 16'd0;
    always @(posedge clk) begin
        if (!busy) begin
            if (start) begin
                busy <= 1'b1;
                tx <= 1'b0;                                   // the start bit
                sh <= {1'b1, data};
                nb <= 4'd0;
                cnt <= 16'd0;
            end
        end else if (cnt == CPB - 1) begin
            cnt <= 16'd0;
            if (nb == 4'd9) begin                             // the stop bit has been sent
                busy <= 1'b0;
                tx <= 1'b1;
            end else begin
                tx <= sh[0];
                sh <= {1'b1, sh[8:1]};
                nb <= nb + 4'd1;
            end
        end else cnt <= cnt + 16'd1;
    end
endmodule
"""


def board_verilog(st, name, did, cpb=CPB):
    """The board's top module: clock (MMCM, 100 MHz), UART, word framing, commands, the core, the
    output bytes, counts and CRC-32, and a 64-byte FIFO to the UART."""
    d = dims(st)
    C, PW, ZW, PB, ZB, NB = d["C"], d["PW"], d["ZW"], d["PB"], d["ZB"], d["NB"]
    assert C in (2, 3) and NB < 1 << 16 and cpb < 1 << 16 and d["R"] < 1 << 16
    pkt_w = 8 * max(REPORT_LEN, ID_LEN)
    pieces = []                                             # the CRC payload, MSB first
    for c in reversed(range(C)):
        if 8 * ZB > ZW:
            pieces.append(f"{8 * ZB - ZW}'d0")
        pieces.append(f"o_z[{ZW * c + ZW - 1}:{ZW * c}]")
    for c in reversed(range(C)):
        if 8 * PB > PW:
            pieces.append(f"{8 * PB - PW}'d0")
        pieces.append(f"o_pc[{PW * c + PW - 1}:{PW * c}]")
    rep = _vconcat(REPORT_LAYOUT, dict(n_out="n_out", crc="~crc", n_pre="n_pre", errors="errs"))
    idv = _vconcat(ID_LAYOUT, dict(design_id=f"32'h{did:08X}", R=f"16'd{d['R']}", C=f"8'd{C}", PW=f"8'd{PW}",
                                   ZW=f"8'd{ZW}", FE=f"8'd{d['FE']}", cpb=f"16'd{cpb}"))
    pad_r = f"{pkt_w - 8 * REPORT_LEN}'d0, " if pkt_w > 8 * REPORT_LEN else ""
    pad_i = f"{pkt_w - 8 * ID_LEN}'d0, " if pkt_w > 8 * ID_LEN else ""
    mm = ", ".join(f".{k}({v})" for k, v in MMCM.items())
    return f"""// board_{name}: the Cmod A7-35T board test for {name}, generated by streamlut.board. Do not edit.
// The PC sends 2-byte words over the USB-UART (8N1, {CLK_HZ // cpb:,} baud = {cpb} clocks per bit at 100 MHz). Samples go to
// the core; every unmarked output sends back one byte, 0xA0 | dec2 << 2 | dec. Commands: START (the stream's speed bit;
// the counts and the CRC restart; the next unmarked sample is the stream's first), REPORT ({REPORT_LEN} bytes: outputs,
// CRC-32 of every popcount and running average, pre-roll outputs, error flags), ID ({ID_LEN} bytes; clears the error
// flags). Commands wait until every sample before them has left the core. Protocol: streamlut/board.py.
`timescale 1ns / 1ps
module board_{name} (
    input  wire       sysclk,          // 12 MHz (L17). With SIM defined: the 100 MHz clock itself
    input  wire       uart_txd_in,     // PC -> FPGA (J17)
    output wire       uart_rxd_out,    // FPGA -> PC (J18)
    output wire [1:0] led              // led[0] (A17) blinks while the clock runs; led[1] (C16): an error was flagged
);
    localparam CPB = {cpb};
    // ---------------------------------------------------------------- clock: 12 MHz -> 100 MHz (MMCM, VCO 600 MHz)
    wire clk, locked;
`ifdef SIM
    assign clk = sysclk;
    assign locked = 1'b1;
`else
    wire clkfb, clkfb_g, clk_m;
    MMCME2_BASE #({mm}) mmcm (
        .CLKIN1(sysclk), .CLKFBIN(clkfb_g), .CLKFBOUT(clkfb), .CLKOUT0(clk_m), .LOCKED(locked), .PWRDWN(1'b0), .RST(1'b0));
    BUFG bufg_fb (.I(clkfb), .O(clkfb_g));
    BUFG bufg_clk (.I(clk_m), .O(clk));
`endif
    reg  [3:0] rst_sh = 4'hF;
    always @(posedge clk) rst_sh <= {{rst_sh[2:0], ~locked}};          // reset until the MMCM locks (programming resets everything else)
    wire rst = rst_sh[3];
    // ---------------------------------------------------------------- state
    wire       rx_valid, rx_stop_err, tx_busy;
    wire [7:0] rx_data;
    reg        have_a = 1'b0, pend = 1'b0;
    reg  [6:0] byte_a = 7'd0;
    reg [13:0] word = 14'd0;
    localparam S_IDLE = 2'd0, S_DRAIN = 2'd1, S_PKT = 2'd2;
    reg  [1:0] state = S_IDLE;
    reg  [7:0] inflight = 8'd0;                 // samples in the core
    reg [15:0] crc_left = 16'd0;                // CRC bits still to take in
    reg [31:0] crc = 32'hFFFFFFFF;
    reg [{NB - 1}:0] crc_sh = {NB}'d0;
    reg [31:0] n_out = 32'd0;
    reg [15:0] n_pre = 16'd0;
    reg  [7:0] errs = 8'd0;                     // {", ".join(f"bit {i} {b}" for i, b in enumerate(ERR_BITS))}
    reg [{pkt_w - 1}:0] pkt = {pkt_w}'d0;
    reg  [3:0] pkt_n = 4'd0;
    reg        c_valid = 1'b0, c_first = 1'b0, c_mark = 1'b0, c_speed = 1'b0;
    reg [11:0] c_code = 12'd0;
    reg        first_armed = 1'b0, speed_reg = 1'b0;
    reg  [7:0] fifo [0:63];
    reg  [6:0] wp = 7'd0, rp = 7'd0;
    reg [26:0] beat = 27'd0;
    wire [7:0] tx_data = fifo[rp[5:0]];
    wire       o_valid, o_mark, o_dec2;
    wire [1:0] o_dec;
    wire [{C * PW - 1}:0] o_pc;
    wire [{ZW * C - 1}:0] o_z;
    // ---------------------------------------------------------------- control signals
    wire       is_cmd = word[13];
    wire [5:0] op = word[12:7];
    wire       drained = (inflight == 8'd0) && (crc_left == 16'd0);
    wire       take = !rst && pend && ((state == S_IDLE && !is_cmd) || (state == S_DRAIN && drained));
    wire       take_sample = take && !is_cmd;
    wire       do_start = take && is_cmd && (op == 6'd{OP_START});
    wire       do_report = take && is_cmd && (op == 6'd{OP_REPORT});
    wire       do_id = take && is_cmd && (op == 6'd{OP_ID});
    wire       o_real = o_valid && !o_mark;
    wire [6:0] fcount = wp - rp;
    wire       fempty = (fcount == 7'd0);
    wire       ffull = (fcount == 7'd64);
    wire       pkt_push = (state == S_PKT) && !ffull && !o_real;
    wire       push = o_real || pkt_push;
    wire [7:0] push_byte = o_real ? {{5'b10100, o_dec2, o_dec}} : pkt[7:0];
    wire       tx_start = !rst && !tx_busy && !fempty;
    wire [{NB - 1}:0] payload = {{{", ".join(pieces)}}};
    wire       e_frame = rx_valid && (rx_data[7] ^ have_a);
    wire       e_word = rx_valid && rx_data[7] && have_a && pend && !take;
    wire       e_cmd = take && is_cmd && !(op == 6'd{OP_START} || op == 6'd{OP_REPORT} || op == 6'd{OP_ID});
    wire       e_fifo = o_real && ffull;
    wire       e_crc = o_real && (crc_left != 16'd0);
    wire [7:0] err_set = {{2'b00, e_crc, e_fifo, e_cmd, e_word, rx_stop_err, e_frame}};
    // ---------------------------------------------------------------- bytes in -> words
    uart_rx #(.CPB(CPB)) urx (.clk(clk), .rx(uart_txd_in), .valid(rx_valid), .data(rx_data), .stop_err(rx_stop_err));
    always @(posedge clk) begin
        if (rst) begin
            have_a <= 1'b0;
            pend <= 1'b0;
        end else begin
            if (take) pend <= 1'b0;
            if (rx_valid) begin
                if (!rx_data[7]) begin
                    have_a <= 1'b1;
                    byte_a <= rx_data[6:0];
                end else if (have_a) begin
                    have_a <= 1'b0;
                    word <= {{rx_data[6:0], byte_a}};
                    pend <= 1'b1;
                end
            end
        end
    end
    // ---------------------------------------------------------------- the core, one sample per word
    always @(posedge clk) begin
        c_valid <= take_sample;
        if (take_sample) begin
            c_code <= word[11:0];
            c_mark <= word[12];
            c_first <= first_armed & ~word[12];
            c_speed <= speed_reg;
            if (!word[12]) first_armed <= 1'b0;
        end
        if (do_start) begin
            first_armed <= 1'b1;
            speed_reg <= word[0];
        end
    end
    {name} core (.clk(clk), .rst(rst), .in_valid(c_valid), .in_first(c_first), .in_mark(c_mark), .in_speed(c_speed),
        .in_code(c_code), .out_valid(o_valid), .out_mark(o_mark), .out_pc(o_pc), .out_z(o_z), .out_dec(o_dec), .out_dec2(o_dec2));
    // ---------------------------------------------------------------- counts; CRC-32 of the outputs (bit-serial, LSB first = zlib.crc32)
    always @(posedge clk) begin
        if (rst) inflight <= 8'd0;
        else inflight <= inflight + {{7'd0, c_valid}} - {{7'd0, o_valid}};
        if (rst || do_start) begin
            n_out <= 32'd0;
            n_pre <= 16'd0;
        end else if (o_valid) begin
            if (o_mark) n_pre <= n_pre + 16'd1;
            else n_out <= n_out + 32'd1;
        end
        if (rst) crc_left <= 16'd0;
        else if (o_real) begin
            crc_sh <= payload;
            crc_left <= 16'd{NB};
        end else if (crc_left != 16'd0) begin
            crc <= {{1'b0, crc[31:1]}} ^ ((crc[0] ^ crc_sh[0]) ? 32'hEDB88320 : 32'h00000000);
            crc_sh <= {{1'b0, crc_sh[{NB - 1}:1]}};
            crc_left <= crc_left - 16'd1;
        end
        if (do_start) crc <= 32'hFFFFFFFF;
    end
    // ---------------------------------------------------------------- commands; packets into the FIFO, first byte first
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE;
            pkt_n <= 4'd0;
        end else case (state)
            S_IDLE: if (pend && is_cmd) state <= S_DRAIN;
            S_DRAIN: if (drained) begin
                if (do_report) begin
                    pkt <= {{{pad_r}{rep}}};
                    pkt_n <= 4'd{REPORT_LEN};
                    state <= S_PKT;
                end else if (do_id) begin
                    pkt <= {{{pad_i}{idv}}};
                    pkt_n <= 4'd{ID_LEN};
                    state <= S_PKT;
                end else state <= S_IDLE;
            end
            default: if (pkt_push) begin
                pkt <= {{8'd0, pkt[{pkt_w - 1}:8]}};
                pkt_n <= pkt_n - 4'd1;
                if (pkt_n == 4'd1) state <= S_IDLE;
            end
        endcase
    end
    always @(posedge clk) begin
        if (rst) errs <= 8'd0;
        else errs <= (do_id ? 8'd0 : errs) | err_set;
    end
    // ---------------------------------------------------------------- FIFO (64 bytes) -> UART out
    always @(posedge clk) begin
        if (push && !ffull) fifo[wp[5:0]] <= push_byte;
        if (rst) begin
            wp <= 7'd0;
            rp <= 7'd0;
        end else begin
            if (push && !ffull) wp <= wp + 7'd1;
            if (tx_start) rp <= rp + 7'd1;
        end
    end
    uart_tx #(.CPB(CPB)) utx (.clk(clk), .start(tx_start), .data(tx_data), .tx(uart_rxd_out), .busy(tx_busy));
    always @(posedge clk) beat <= beat + 27'd1;
    assign led = {{|errs, beat[26]}};
endmodule
"""


def board_testbench(name, n_tx, n_rx, cpb=CPB):
    """UART-level testbench (iverilog, Verilator --binary --timing; compile with SIM defined): sends
    tx.hex bit by bit into uart_txd_in, decodes uart_rxd_out and compares every byte with
    rx_expect.hex (one hex byte per line each)."""
    return f"""// tb_board for board_{name}, generated by streamlut.board. Compile with SIM defined.
`timescale 1ns / 1ps
module tb_board;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg line_in = 1'b1;                          // PC -> FPGA
    wire line_out;                               // FPGA -> PC
    wire [1:0] led;
    board_{name} dut (.sysclk(clk), .uart_txd_in(line_in), .uart_rxd_out(line_out), .led(led));
    localparam CPB = {cpb};
    localparam NTX = {n_tx};
    localparam NRX = {n_rx};
    reg [7:0] txm [0:NTX - 1];
    reg [7:0] rxm [0:NRX - 1];
    reg [7:0] got;
    integer i, k, k2, n_got, n_bad, waited;
    initial begin
        $readmemh("tx.hex", txm);
        $readmemh("rx_expect.hex", rxm);
        n_got = 0;
        n_bad = 0;
        repeat (50) @(negedge clk);
        for (i = 0; i < NTX; i = i + 1) begin
            line_in = 1'b0;                                    // start bit
            repeat (CPB) @(negedge clk);
            for (k = 0; k < 8; k = k + 1) begin
                line_in = txm[i][k];
                repeat (CPB) @(negedge clk);
            end
            line_in = 1'b1;                                    // stop bit
            repeat (CPB) @(negedge clk);
            if ((i % 13) == 5) repeat (3 * CPB + 7) @(negedge clk);   // idle time now and then, as on a real link
        end
        waited = 0;
        while (n_got < NRX && waited < 400 * CPB) begin
            @(negedge clk);
            waited = waited + 1;
        end
        repeat (30 * CPB) @(negedge clk);                      // anything extra would arrive now
        $display("BOARD RESULT: %0d bytes in, %0d bytes back, %0d expected, %0d MISMATCHES, error led %0d",
                 NTX, n_got, NRX, n_bad, led[1]);
        if (n_bad == 0 && n_got == NRX && led[1] == 1'b0) $display("PASS: board bit-exact at the UART pins");
        else $display("FAIL");
        $finish;
    end
    initial begin                                              // the PC's receiver
        forever begin
            @(negedge line_out);
            repeat (CPB / 2) @(posedge clk);
            for (k2 = 0; k2 < 8; k2 = k2 + 1) begin
                repeat (CPB) @(posedge clk);
                got[k2] = line_out;
            end
            repeat (CPB) @(posedge clk);
            if (line_out !== 1'b1) begin
                n_bad = n_bad + 1;
                if (n_bad <= 10) $display("byte %0d: no stop bit", n_got);
            end
            if (n_got >= NRX) begin
                n_bad = n_bad + 1;
                if (n_bad <= 10) $display("byte %0d: more bytes than expected (%h)", n_got, got);
            end else if (got !== rxm[n_got]) begin
                n_bad = n_bad + 1;
                if (n_bad <= 10) $display("MISMATCH at byte %0d: got %h, expected %h", n_got, got, rxm[n_got]);
            end
            n_got = n_got + 1;
        end
    end
endmodule
"""


def hex_lines(data):
    b = np.frombuffer(bytes(data), np.uint8)
    hx = np.frombuffer(b"0123456789abcdef", np.uint8)
    out = np.empty((len(b), 3), np.uint8)
    out[:, 0], out[:, 1], out[:, 2] = hx[b >> 4], hx[b & 15], ord("\n")
    return out.tobytes()


def excerpt(folder, export, streams, did, name, stray=STRAY, cpb=CPB):
    """Simulation files for a short excerpt: tx.hex (stray bytes first, then ID and the streams),
    rx_expect.hex and tb_board.v. Returns their sizes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    st = rtl.structure(export)
    tx, rx = bytes(stray) + word_bytes(cmd_word(OP_ID)), id_packet(st, did, cpb)
    for codes, sp in streams:
        t, r, _ = stream_bytes(export, st, codes, sp)
        tx, rx = tx + t, rx + r
    (folder / "tx.hex").write_bytes(hex_lines(tx))
    (folder / "rx_expect.hex").write_bytes(hex_lines(rx))
    (folder / "tb_board.v").write_text(board_testbench(name, len(tx), len(rx), cpb))
    return dict(tx=len(tx), rx=len(rx), samples=int(sum(len(c) for c, _ in streams)), tx_bytes=tx, rx_bytes=rx)


def parse_board_result(text):
    m = re.search(r"BOARD RESULT: (\d+) bytes in, (\d+) bytes back, (\d+) expected, (\d+) MISMATCHES, error led (\d)", text)
    if not m:
        return None
    n_in, n_back, n_exp, n_bad, led = (int(g) for g in m.groups())
    return dict(bytes_in=n_in, bytes_back=n_back, expected=n_exp, mismatches=n_bad, error_led=led,
                passed="PASS: board bit-exact" in text)


# ----------------------------------------------------------------------------- Vivado and the board
XDC = """## Cmod A7-35T: the pins of the board test (Digilent's Cmod-A7-Master.xdc)
set_property -dict { PACKAGE_PIN L17 IOSTANDARD LVCMOS33 } [get_ports sysclk]
create_clock -name sysclk -period 83.333 [get_ports sysclk]
set_property -dict { PACKAGE_PIN J17 IOSTANDARD LVCMOS33 } [get_ports uart_txd_in]
set_property -dict { PACKAGE_PIN J18 IOSTANDARD LVCMOS33 } [get_ports uart_rxd_out]
set_property -dict { PACKAGE_PIN A17 IOSTANDARD LVCMOS33 } [get_ports {led[0]}]
set_property -dict { PACKAGE_PIN C16 IOSTANDARD LVCMOS33 } [get_ports {led[1]}]
## the UART is asynchronous to the clock; the LEDs are slow
set_false_path -from [get_ports uart_txd_in]
set_false_path -to [get_ports {uart_rxd_out led[*]}]
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]
"""


def build_tcl(names, part="xc7a35tcpg236-1"):
    """Bitstreams for every model-fold (one in-memory project each), with utilisation and timing."""
    return "\n".join([
        "# Bitstreams for the Cmod A7 board test. In Vivado's Tcl Console:   cd C:/streamlut_board   then   source build_board.tcl",
        "set here [pwd]",
        "catch {set f [open $here/vivado_path.txt w]; puts $f \"$::env(XILINX_VIVADO)/bin/vivado.bat\"; close $f}",
        "set log [open $here/board_builds.txt w]",
        "proc board {here name part log} {",
        "    cd $here/$name",
        "    create_project -in_memory -part $part",
        "    read_verilog [list $here/uart.v ${name}.v board_${name}.v]",
        "    read_xdc $here/cmod_a7.xdc",
        "    synth_design -top board_${name} -part $part",
        "    opt_design",
        "    place_design",
        "    route_design",
        "    report_utilization -file board_${name}_util.txt",
        "    report_timing_summary -file board_${name}_timing.txt",
        "    set wns [get_property SLACK [lindex [get_timing_paths -max_paths 1 -nworst 1 -setup] 0]]",
        "    write_bitstream -force board_${name}.bit",
        "    puts \"BOARD BUILD $name: worst setup slack $wns ns, bitstream board_${name}.bit\"",
        "    puts $log \"$name $wns\"",
        "    flush $log",
        "    close_project",
        "    cd $here",
        "}",
        "set failed {}",
        f"foreach name {{{' '.join(names)}}} {{",
        f"    if {{[catch {{board $here $name {part} $log}} err]}} {{ puts \"BUILD FAILED: $name: $err\"; lappend failed $name; catch {{close_project}}; cd $here }}",
        "}",
        "close $log",
        "puts \"ALL BOARD BUILDS DONE; failed: $failed\"",
    ]) + "\n"


PROGRAM_TCL = """# Programs the Cmod A7 (the first xc7a35t found):  vivado -mode batch -source program.tcl -tclargs <file.bit>
set bit [lindex $argv 0]
open_hw_manager
connect_hw_server
open_hw_target
set dev [lindex [get_hw_devices xc7a35t*] 0]
current_hw_device $dev
set_property PROGRAM.FILE $bit $dev
program_hw_devices $dev
puts "PROGRAMMED OK: $bit"
close_hw_target
disconnect_hw_server
close_hw_manager
"""


# ----------------------------------------------------------------------------- self-test
def self_test(verbose=True):
    """The expected bytes (from the reference) equal the board's answer computed independently
    (emulate: protocol + hardware arithmetic), with stray bytes before ID; a lost or corrupted
    byte shows; the bit-serial CRC equals zlib's; packets and the Verilog agree on the layout."""
    import tempfile
    rng = np.random.default_rng(11)
    # CRC: bit-serial (as the Verilog) = zlib
    rows = rng.integers(0, 256, size=(7, 12)).astype(np.uint8)
    assert crc_bitserial(rows) == zlib.crc32(rows.tobytes())
    assert crc_bitserial(rows[:0]) == zlib.crc32(b"")
    # packets
    p = report_packet(123456, 0xDEADBEEF, 682, 5)
    assert len(p) == REPORT_LEN and p[0] == 0x5A and p[-1] == 0xA5
    assert unpack(REPORT_LAYOUT, p) == dict(head=0x5A, n_out=123456, crc=0xDEADBEEF, n_pre=682, errors=5, tail=0xA5)
    v = _vconcat(REPORT_LAYOUT, dict(n_out="n_out", crc="~crc", n_pre="n_pre", errors="errs"))
    assert v == "{8'hA5, errs, n_pre, ~crc, n_out, 8'h5A}", v
    # words: samples and commands round-trip through the framing
    codes = np.array([-2048, -1, 0, 1, 2047, -700])
    b = word_bytes(sample_words(codes, 1))
    w = (np.frombuffer(b, np.uint8)[1::2].astype(np.int64) & 0x7F) << 7 | np.frombuffer(b, np.uint8)[0::2]
    assert np.all(np.frombuffer(b, np.uint8)[0::2] < 0x80) and np.all(np.frombuffer(b, np.uint8)[1::2] >= 0x80)
    back = w & 0xFFF
    assert np.array_equal(np.where(back >= 2048, back - 4096, back), codes) and np.all((w >> 12) == 1)
    assert cmd_word(OP_START, 1) >> 13 == 1 and (cmd_word(OP_START, 1) >> 7) & 0x3F == OP_START
    # models: raw 3 classes, envelope + speed 3 classes, raw 2 classes
    exports = []
    for fe, C, head in ((pn.FE_RAW, 3, 9), (pn.FE_PHYS, 3, 9), (pn.FE_RAW, 2, 8)):
        fe = pn.fe_norm(fe)
        thr = np.sort(rng.choice(np.arange(-300, 300), 8, replace=False)) + 0.5
        thr_env = np.sort(rng.choice(np.arange(0, 2000), 8, replace=False)) + 0.5 if fe["env"] else None
        n_in, layers = pn.fe_n_src(fe, 8), []
        for wd, dl in zip((6, 6, 6), (1, 4, 16)):
            layers.append(dict(delays=np.array((0, dl, 2 * dl)), n_src=n_in, width=wd, mapping=rng.integers(0, n_in * 3, size=(wd, 6)),
                               table=rng.integers(0, 2, size=(wd, 64)).astype(np.uint8)))
            n_in = wd
        layers.append(dict(delays=np.array([0]), n_src=n_in, width=head, mapping=rng.integers(0, n_in, size=(head, 6)),
                           table=rng.integers(0, 2, size=(head, 64)).astype(np.uint8)))
        exports.append(dict(thr=thr.astype(np.float32), layers=layers, n_classes=C, tau=1.0, msb_first=False,
                            R=1 + 2 * 21 + (pn.ENV_LEN if fe["env"] else 0), fe=fe,
                            thr_env=None if thr_env is None else thr_env.astype(np.float32)))
    for j, ex in enumerate(exports):
        st = rtl.structure(ex)
        core = rtl.verilog(st, f"core{j}")
        did = design_id(core)
        streams = [(rng.integers(-400, 400, int(rng.integers(120, 300))), int(rng.integers(0, 2))) for _ in range(3)]
        streams[1] = (np.full(150, 390), 1 - streams[0][1])
        with tempfile.TemporaryDirectory() as tmp:
            idx = write_board_files(tmp, ex, streams, did, f"core{j}", chunk=41)
            tx, rx = (Path(tmp) / "tx.bin").read_bytes(), (Path(tmp) / "rx_expect.bin").read_bytes()
            assert idx["tx_bytes"] == len(tx) and idx["rx_bytes"] == len(rx) and idx["samples"] == sum(len(c) for c, _ in streams)
            ex2 = excerpt(tmp + "/sim", ex, streams, did, f"core{j}")
            assert ex2["tx_bytes"] == STRAY + tx and ex2["rx_bytes"] == rx
            assert (Path(tmp) / "sim/tx.hex").read_text().split() == [f"{v:02x}" for v in ex2["tx_bytes"]]
        got, avail = emulate(st, tx, did)
        assert got == rx, ("emulate != reference", j)
        assert avail[-1] == len(rx) and np.all(np.diff(avail) >= 0)
        got_s, _ = emulate(st, STRAY + tx, did)                  # stray bytes before ID: flagged, then cleared
        assert got_s == rx
        # a lost byte inside a stream: one word lost, the error flag in that stream's report, the count short
        s1 = idx["streams"][1]
        cut = s1["tx_offset"] + 2 + 2 * (ex["R"] - 1) + 21
        got_l, _ = emulate(st, tx[:cut] + tx[cut + 1:], did)
        assert got_l != rx and len(got_l) == len(rx) - 1
        rep = unpack(REPORT_LAYOUT, got_l[s1["rx_offset"] + s1["n"] - 1:s1["rx_offset"] + s1["n"] - 1 + REPORT_LEN])
        assert rep["n_out"] == s1["n"] - 1 and rep["errors"] & ERR_FRAME, rep
        # the reports: count and CRC of each stream
        for s in idx["streams"]:
            r = unpack(REPORT_LAYOUT, rx[s["rx_offset"] + s["n"]:s["rx_offset"] + s["rx_len"]])
            assert r["n_out"] == s["n"] and r["crc"] == s["crc"] and r["n_pre"] == ex["R"] - 1 and r["errors"] == 0
        assert unpack(ID_LAYOUT, rx[:ID_LEN])["design_id"] == did
        # Verilog: renders, with the packets and the payload of the right widths
        bv = board_verilog(st, f"core{j}", did)
        d = dims(st)
        assert bv.count(f"module board_core{j} (") == 1 and bv.count("endmodule") == 1 and f"core{j} core (" in bv
        assert f"32'h{did:08X}" in bv and f"16'd{d['NB']}" in bv and "`ifdef SIM" in bv
        m = re.search(r"wire \[(\d+):0\] payload = \{(.*)\};", bv)
        widths = 0
        for piece in m.group(2).split(", "):
            mm = re.match(r"(\d+)'d0$", piece) or re.match(r"o_\w+\[(\d+):(\d+)\]$", piece)
            widths += int(mm.group(1)) if mm.lastindex == 1 else int(mm.group(1)) - int(mm.group(2)) + 1
        assert widths == int(m.group(1)) + 1 == d["NB"], (widths, d["NB"])
        tb = board_testbench(f"core{j}", 10, 20)
        assert f"board_core{j} dut" in tb and "localparam NTX = 10;" in tb
    assert "uart_rx" in uart_verilog() and "uart_tx" in uart_verilog()
    tcl = build_tcl(["a_f0", "b_f1"])
    assert "foreach name {a_f0 b_f1}" in tcl and "write_bitstream" in tcl
    assert parse_board_result("BOARD RESULT: 10 bytes in, 20 bytes back, 20 expected, 0 MISMATCHES, error led 0\n"
                              "PASS: board bit-exact at the UART pins")["passed"]
    if verbose:
        print("board self-test: PASS (expected bytes = the board's answer computed independently, with stray bytes "
              "before ID; a lost byte shows; CRC bit-serial = zlib; packets and Verilog agree)")
    return True
