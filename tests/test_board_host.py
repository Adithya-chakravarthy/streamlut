"""The Windows host script (streamlut/board_host.py) against a fake serial port that behaves like the
board: it answers with board.emulate (the protocol and the core's hardware arithmetic, independent
of the reference that wrote rx_expect.bin), releasing each byte only once the bytes that cause it
have been written. Checks: all pass; window mode; a corrupted byte (1 mismatch, located); a lost
byte (missing bytes, flagged); the wrong bitstream (ID mismatch, nothing streamed)."""
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from streamlut import board, rtl, pilot_np as pn  # noqa: E402
from streamlut import board_host as bh  # noqa: E402


def random_export(rng, fe, C=3, head=9):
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
    return dict(thr=thr.astype(np.float32), layers=layers, n_classes=C, tau=1.0, msb_first=False,
                R=1 + 2 * 21 + (pn.ENV_LEN if fe["env"] else 0), fe=fe, thr_env=None if thr_env is None else thr_env.astype(np.float32))


class FakeBoard:
    """The programmed board: which model, and its answer to the full tx (emulated once)."""
    def __init__(self, models):
        self.models, self.name = models, None
        self.drop, self.flip = set(), set()

    def program(self, name, bit):
        assert Path(bit).exists()
        self.name = name
        return True, "PROGRAMMED OK (fake)"

    def open(self, port, baud):
        assert port == "FAKE" and baud == board.BAUD
        return FakeSerial(self)


class FakeSerial:
    def __init__(self, fb):
        st, did, tx_full = fb.models[fb.name]
        self.tx_full, self.written = tx_full, 0
        out, avail = board.emulate(st, tx_full, did)
        keep = [i for i in range(len(out)) if i not in fb.drop]
        self.out = bytes((out[i] ^ 1) if i in fb.flip else out[i] for i in keep)
        # bytes available after each tx byte, in the dropped stream's terms
        pos = np.searchsorted(np.array(keep), np.arange(len(out) + 1))
        self.avail = pos[avail] if len(avail) else avail
        self.rpos, self.lock = 0, threading.Lock()

    def _ready(self):
        return int(self.avail[self.written - 1]) if self.written else 0

    @property
    def in_waiting(self):
        with self.lock:
            return max(0, self._ready() - self.rpos)

    def read(self, n):
        with self.lock:
            k = min(n, self._ready() - self.rpos)
            if k > 0:
                data = self.out[self.rpos:self.rpos + k]
                self.rpos += k
                return data
        time.sleep(0.002)
        return b""

    def write(self, data):
        data = bytes(data)
        with self.lock:
            assert self.tx_full[self.written:self.written + len(data)] == data, "the host sent something other than tx.bin"
            self.written += len(data)
        return len(data)

    def reset_input_buffer(self):
        with self.lock:
            self.rpos = self._ready()

    def close(self):
        pass


def main():
    rng = np.random.default_rng(5)
    tmp = Path(tempfile.mkdtemp())
    models = {}
    for name, fe in (("cs_f0", pn.FE_RAW), ("cenv_f0", pn.FE_PHYS)):
        ex = random_export(rng, fe)
        st = rtl.structure(ex)
        did = board.design_id(rtl.verilog(st, name))
        streams = [(rng.integers(-400, 400, int(rng.integers(300, 900))), int(rng.integers(0, 2))) for _ in range(4)]
        idx = board.write_board_files(tmp / name, ex, streams, did, name, labels=[f"ep{i}" for i in range(4)])
        (tmp / name / f"board_{name}.bit").write_bytes(b"fake")
        models[name] = (st, did, (tmp / name / "tx.bin").read_bytes())
        assert idx["baud"] == board.BAUD
    (tmp / "cs_f0" / "board_cs_f0_timing.txt").write_text(
        "| Design Timing Summary\n| ---------------------\n\n    WNS(ns)      TNS(ns)  TNS Failing Endpoints  TNS Total Endpoints"
        "      WHS(ns)      THS(ns)\n    -------      -------  ---------------------  -------------------      -------      -------\n"
        "      1.234        0.000                      0                 1000        0.045        0.000\n\n"
        "All user specified timing constraints are met.\n")
    (tmp / "cs_f0" / "board_cs_f0_util.txt").write_text("| Slice LUTs*             | 2345 |     0 |          0 |     20800 | 11.27 |\n"
                                                         "| Slice Registers         | 3456 |     0 |\n| LUT as Memory  | 789 |\n")
    fb = FakeBoard(models)
    args = ["--folder", str(tmp)]
    # 1. all pass
    rep = bh.main(args, opener=fb.open, programmer=fb.program, port="FAKE")
    assert rep["all_passed"], json.dumps(rep, indent=1)[:3000]
    for name, r in rep["results"].items():
        idx = json.loads((tmp / name / "index.json").read_text())
        assert r["decisions_ok"] == idx["samples"] and r["streams_report_ok"] == 4 and r["mismatches"] == 0
    b = rep["results"]["cs_f0"]["build"]
    assert b == dict(timing_met=True, wns_ns=1.234, whs_ns=0.045, lut=2345, ff=3456, lutram=789), b
    assert json.loads((tmp / "board_report.json").read_text())["all_passed"] is True
    # 2. window mode (small window: many waits)
    rep = bh.main(args + ["--window", "200"], opener=fb.open, programmer=fb.program, port="FAKE")
    assert rep["all_passed"]
    # 3. one corrupted decision byte: exactly one mismatch, located in its stream
    idx = json.loads((tmp / "cenv_f0" / "index.json").read_text())
    s2 = idx["streams"][2]
    fb.flip = {s2["rx_offset"] + 17}
    rep = bh.main(args + ["--only", "cenv_f0"], opener=fb.open, programmer=fb.program, port="FAKE")
    r = rep["results"]["cenv_f0"]
    assert not rep["all_passed"] and r["mismatches"] == 1, r
    m = r["first_mismatches"][0]
    assert m["where"] == "decision" and m["stream"] == 2 and m["sample"] == 17 and m["label"] == "ep2", m
    assert r["decisions_ok"] == idx["samples"] - s2["n"] and r["streams_report_ok"] == 4
    # 4. a lost byte: missing bytes, flagged with the advice
    fb.flip, fb.drop = set(), {s2["rx_offset"] + 5}
    rep = bh.main(args + ["--only", "cenv_f0"], opener=fb.open, programmer=fb.program, port="FAKE")
    r = rep["results"]["cenv_f0"]
    assert not r["passed"] and r["rx_received"] == r["rx_expected"] - 1 and "--window 3000" in r["note"], r
    fb.drop = set()
    # 5. the wrong bitstream: the ID check fails before anything is streamed
    wrong = FakeBoard(models)
    wrong.program = lambda name, bit: (FakeBoard.program(wrong, "cs_f0" if name == "cenv_f0" else name, bit))
    rep = bh.main(args + ["--only", "cenv_f0"], opener=wrong.open, programmer=wrong.program, port="FAKE")
    r = rep["results"]["cenv_f0"]
    assert r["id_ok"] is False and not r["passed"] and "board_cenv_f0.bit" in r["note"], r
    # the due() of window mode: never more than what the written bytes can cause
    idx = json.loads((tmp / "cs_f0" / "index.json").read_text())
    st, did, tx = models["cs_f0"]
    out, avail = board.emulate(st, tx, did)
    due = bh.make_due(idx)
    for o in list(range(0, len(tx) - 2, 37)) + [len(tx) - 2]:
        assert due(o) == (avail[o + 1] if o + 2 > 0 else idx["id_len"]) - idx["id_len"], (o, due(o), avail[o + 1])
    print("BOARD HOST TEST: PASS (all pass; window mode; a corrupted byte located; a lost byte flagged; wrong bitstream caught)")


if __name__ == "__main__":
    main()
