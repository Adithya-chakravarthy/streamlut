#!/usr/bin/env python3
"""StreamLUT Week 10b: log the power of the Cmod A7 (INA219 through the Nano) while the energy-test design runs,
then work out the energy per decision. Windows, Python 3.9 or later; the logging needs pyserial:

    python -m pip install pyserial
    python w10b_log.py                    # finds the Nano's port, logs 22 minutes, then analyses
    python w10b_log.py --port COM5        # if it picks the wrong port or finds several
    python w10b_log.py --minutes 30       # longer (Ctrl+C stops early; the analysis still runs)
    python w10b_log.py --analyze w10b_log_20261208_101500.csv     # analyse a saved log again

Writes w10b_log_<date>_<time>.csv (every line from the Nano) and w10b_energy.json: send both back.

How the numbers are made (w10b_ina219_logger.ino, hdl/w10b_top.v):
- The Nano sums every INA219 conversion (about 940 per second) into 250-ms windows, each with one mode.
- Consecutive windows of one mode form a segment (one 20-s slot of the schedule). The first 3 s and the last
  0.5 s of each segment are dropped. Power = mean(bus voltage x current), at the board's VU pin.
- Each active segment is compared with the idle segments just before and after it (their mean), so slow drifts
  (temperature, the laptop's 5 V) cancel. A mode's extra power is the mean over its segments; its uncertainty
  is the standard error over the segments.
- Energy per decision = extra power / decisions per second: 16 000 (16 kHz modes), 100 000 000 (StreamLUT at one
  sample per cycle) and 100 MHz / CNN interval (the CNN back to back; the interval measured in the build's RTL simulation,
  from w10b_build.json, else the HLS schedule's, else 3307 cycles). StreamLUT's core alone at 100 MS/s subtracts the REPLAY mode (the sample memory read every
  cycle without StreamLUT).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = {0: "IDLE", 1: "S16K", 2: "S100M", 3: "REPLAY", 4: "C16K", 5: "CMAX", 6: "UNKNOWN6", 7: "NOT CONFIGURED"}
SHUNT_LSB_V, BUS_LSB_V = 10e-6, 4e-3


# ----------------------------------------------------------------------------- analysis
def parse_lines(lines):
    """Data rows (t_ms, n, sum_shunt, sum_bus, mode) and the Nano's comment lines."""
    rows, notes = [], []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            notes.append(line)
            continue
        p = line.split(",")
        if len(p) != 5:
            continue
        try:
            t, n, ssh, sbus, mode = (int(v) for v in p)
        except ValueError:
            continue
        if n > 0:
            rows.append((t, n, ssh, sbus, mode))
    return rows, notes


def _mean_se(xs):
    k = len(xs)
    if k == 0:
        return None, None
    m = sum(xs) / k
    if k < 2:
        return m, None
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (k - 1))
    return m, sd / math.sqrt(k)


def segments(rows, r_shunt=0.1, discard_s=3.0, tail_s=0.5, min_s=5.0):
    """Consecutive windows of one mode -> segments with their mean power (mW) after dropping the edges."""
    segs, cur = [], None
    prev_t = rows[0][0] - 250 if rows else 0
    for t, n, ssh, sbus, mode in rows:
        if t < prev_t:                                                  # the Nano was reset: a new run of segments
            cur = None
            prev_t = t - 250
        if cur is None or mode != cur["mode"]:
            cur = dict(mode=mode, t0=prev_t, t1=t, w=[])
            segs.append(cur)
        cur["w"].append((prev_t, t, n, ssh, sbus))
        cur["t1"] = t
        prev_t = t
    out = []
    for s in segs:
        keep = [w for w in s["w"] if w[0] >= s["t0"] + discard_s * 1000 and w[1] <= s["t1"] - tail_s * 1000]
        d = dict(mode=s["mode"], name=MODES.get(s["mode"], str(s["mode"])), t0_s=s["t0"] / 1000, t1_s=s["t1"] / 1000,
                 length_s=(s["t1"] - s["t0"]) / 1000, kept_s=(keep[-1][1] - keep[0][0]) / 1000 if keep else 0.0,
                 conversions=sum(w[2] for w in keep))
        if keep:
            n_all = d["conversions"]
            i_ma = sum(w[3] for w in keep) / n_all * SHUNT_LSB_V / r_shunt * 1000
            v = sum(w[4] for w in keep) / n_all * BUS_LSB_V
            pw = [(w[3] / w[2] * SHUNT_LSB_V / r_shunt * 1000) * (w[4] / w[2] * BUS_LSB_V) for w in keep]
            p = sum(x * w[2] for x, w in zip(pw, keep)) / n_all
            _, se = _mean_se(pw)
            d.update(current_ma=i_ma, bus_v=v, power_mw=p, power_se_mw=se, windows=len(keep))
        d["valid"] = bool(keep) and d["kept_s"] >= min_s
        out.append(d)
    return out


def analyze(rows, ii=3307, r_shunt=0.1, discard_s=3.0, tail_s=0.5, min_s=5.0, notes=()):
    segs = segments(rows, r_shunt, discard_s, tail_s, min_s)
    warnings = [n for n in notes if "WARNING" in n or "ERROR" in n]
    secs = {}
    for s in segs:
        secs[s["mode"]] = secs.get(s["mode"], 0.0) + s["length_s"]
    if secs.get(7):
        warnings.append(f"mode 7 (all mode pins high: FPGA not configured, or wires 8 loose) for {secs[7]:.0f} s")
    if secs.get(6):
        warnings.append(f"mode 6 (not in the schedule) for {secs[6]:.0f} s: check wires 8")
    longest = max((s["length_s"] for s in segs), default=0)
    if longest > 60:
        warnings.append(f"one mode lasted {longest:.0f} s without a change: is the W10b design running?")
    idle = [s for s in segs if s["mode"] == 0 and s["valid"]]
    for i, s in enumerate(segs):
        if s["mode"] in (0, 6, 7) or not s["valid"]:
            continue
        base = [segs[j]["power_mw"] for j in (i - 1, i + 1)
                if 0 <= j < len(segs) and segs[j]["mode"] == 0 and segs[j]["valid"]]
        if base:
            s["baseline_mw"] = sum(base) / len(base)
            s["baselines"] = len(base)
            s["delta_mw"] = s["power_mw"] - s["baseline_mw"]
    rates = {1: 16000.0, 2: 1e8, 4: 16000.0, 5: 1e8 / ii}
    modes = {}
    for m in (1, 2, 3, 4, 5):
        ss = [s for s in segs if s["mode"] == m and "delta_mw" in s]
        d, se = _mean_se([s["delta_mw"] for s in ss])
        p, _ = _mean_se([s["power_mw"] for s in ss])
        r = dict(name=MODES[m], segments=len(ss), power_mw=p, delta_mw=d, delta_se_mw=se,
                 decisions_per_s=rates.get(m))
        if d is not None and m in rates:
            r["energy_nj"] = d * 1e6 / rates[m]
            r["energy_se_nj"] = se * 1e6 / rates[m] if se is not None else None
            r["resolved"] = se is not None and abs(d) > 2 * se
            if not r["resolved"] and se is not None:
                r["energy_bound_nj"] = (abs(d) + 2 * se) * 1e6 / rates[m]
        if len(ss) < 2:
            warnings.append(f"{MODES[m]}: only {len(ss)} complete segment(s); log longer for an uncertainty")
        modes[MODES[m]] = r
    res = dict(settings=dict(r_shunt_ohm=r_shunt, discard_s=discard_s, tail_s=tail_s, min_s=min_s, cnn_interval=ii),
               windows=len(rows), conversions=sum(r[1] for r in rows),
               logged_s=(rows[-1][0] - rows[0][0]) / 1000 if rows else 0.0, seconds_per_mode=secs, modes=modes)
    ip, ip_se = _mean_se([s["power_mw"] for s in idle])
    res["idle"] = dict(segments=len(idle), power_mw=ip, power_sd_mw=(ip_se * math.sqrt(len(idle)) if ip_se else None),
                       power_min_mw=min((s["power_mw"] for s in idle), default=None),
                       power_max_mw=max((s["power_mw"] for s in idle), default=None),
                       current_ma=_mean_se([s["current_ma"] for s in idle])[0], bus_v=_mean_se([s["bus_v"] for s in idle])[0])
    s100, rep = modes["S100M"], modes["REPLAY"]
    e = {}
    if s100.get("delta_mw") is not None:
        e["streamlut_100msps_nj"] = s100["energy_nj"]
        if rep.get("delta_mw") is not None:
            core = s100["delta_mw"] - rep["delta_mw"]
            se = math.sqrt((s100["delta_se_mw"] or 0) ** 2 + (rep["delta_se_mw"] or 0) ** 2)
            e["streamlut_core_100msps_nj"] = core * 1e6 / 1e8
            e["streamlut_core_100msps_se_nj"] = se * 1e6 / 1e8
    for key, m in (("streamlut_16khz", "S16K"), ("cnn_16khz", "C16K"), ("cnn_max", "CMAX")):
        if modes[m].get("energy_nj") is not None:
            e[key + "_nj"] = modes[m]["energy_nj"]
            e[key + "_se_nj"] = modes[m].get("energy_se_nj")
            e[key + "_resolved"] = modes[m].get("resolved")
            if "energy_bound_nj" in modes[m]:
                e[key + "_bound_nj"] = modes[m]["energy_bound_nj"]
    ref = e.get("streamlut_core_100msps_nj", e.get("streamlut_100msps_nj"))
    if ref and e.get("cnn_16khz_nj"):
        e["cnn16k_over_streamlut100m"] = e["cnn_16khz_nj"] / ref
    res["energy_per_decision"] = e
    res["segments"] = [{k: v for k, v in s.items()} for s in segs]
    res["warnings"] = warnings
    return res


def report(res):
    out = [f"{res['logged_s'] / 60:.1f} min logged, {res['conversions']} conversions in {res['windows']} windows",
           f"idle: {res['idle']['power_mw'] or 0:.2f} mW ({res['idle']['segments']} segments, "
           f"{res['idle']['current_ma'] or 0:.2f} mA at {res['idle']['bus_v'] or 0:.3f} V; range "
           f"{res['idle']['power_min_mw'] or 0:.2f}-{res['idle']['power_max_mw'] or 0:.2f} mW)",
           "", f"{'mode':8s} {'segs':>4s} {'extra mW':>16s} {'decisions/s':>12s} {'energy per decision':>22s}"]
    for name, r in res["modes"].items():
        d = "-" if r["delta_mw"] is None else f"{r['delta_mw']:.3f}" + ("" if r["delta_se_mw"] is None else f" +- {r['delta_se_mw']:.3f}")
        rate = "-" if r["decisions_per_s"] is None else f"{r['decisions_per_s']:.4g}"
        if r.get("energy_nj") is None:
            en = "-"
        elif r.get("resolved") is False and "energy_bound_nj" in r:
            en = f"below resolution (< {r['energy_bound_nj']:.3g} nJ)"
        else:
            en = f"{r['energy_nj']:.4g} nJ"
        out.append(f"{name:8s} {r['segments']:4d} {d:>16s} {rate:>12s} {en:>22s}")
    e = res["energy_per_decision"]
    if "streamlut_core_100msps_nj" in e:
        out.append(f"\nStreamLUT core at 100 MS/s (S100M minus REPLAY): {e['streamlut_core_100msps_nj']:.4g} "
                   f"+- {e['streamlut_core_100msps_se_nj']:.2g} nJ per decision")
    if "cnn16k_over_streamlut100m" in e:
        out.append(f"CNN at 16 kHz / StreamLUT: {e['cnn16k_over_streamlut100m']:.0f} times the energy per decision")
    for w in res["warnings"]:
        out.append("WARNING: " + w)
    return "\n".join(out)


def cnn_interval(folder):
    """Clock cycles per CNN decision back to back: as measured in the build's RTL simulation (w10b_build.json),
    else the HLS schedule's interval, else 3307."""
    try:
        b = json.loads((folder / "w10b_build.json").read_text())
    except Exception:                                                   # noqa: BLE001
        return 3307
    sim = b.get("sim") or {}
    lo, hi = sim.get("cnn_interval_min"), sim.get("cnn_interval_max")
    if lo and lo == hi and 3000 <= lo <= 3600:
        return int(lo)
    try:
        return int(b["cnn_hls"]["interval"])
    except Exception:                                                   # noqa: BLE001
        return 3307


def analyze_file(csv_path, out_json, ii):
    lines = Path(csv_path).read_text(errors="replace").splitlines()
    rows, notes = parse_lines(lines)
    if not rows:
        print("No data lines in the log.")
        return None
    res = analyze(rows, ii=ii, notes=notes)
    res["log"] = str(csv_path)
    res["nano_notes"] = notes[:20]
    Path(out_json).write_text(json.dumps(res, indent=1))
    print(report(res))
    print(f"\nSaved {Path(out_json).name}. Send it and {Path(csv_path).name} back.")
    return res


# ----------------------------------------------------------------------------- logging
def find_port(given):
    if given:
        return given
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    keys = ("CH340", "CH341", "1A86", "USB-SERIAL", "USB SERIAL")
    cands = [p for p in ports if any(k in f"{p.description} {p.hwid}".upper() for k in keys)]
    if len(cands) == 1:
        return cands[0].device
    if len(ports) == 1:
        return ports[0].device
    print("Serial ports found:" if ports else "No serial port found: is the Nano plugged in?")
    for p in ports:
        print(f"   {p.device}: {p.description}")
    if ports:
        print("Run again with the Nano's port, e.g.   python w10b_log.py --port COM5")
    return None


def log(port, minutes, csv_path):
    import serial
    print(f"Logging {port} for {minutes} min into {csv_path.name} (Ctrl+C stops early) ...", flush=True)
    data, last_mode, t_start, t_show, t_data = 0, None, time.time(), time.time(), time.time()
    sums = {}
    with serial.Serial(port, 115200, timeout=1) as ser, open(csv_path, "w", encoding="ascii", errors="replace") as out:
        try:
            while time.time() - t_start < minutes * 60:
                line = ser.readline().decode("ascii", errors="replace").strip()
                now = time.time()
                if not line:
                    if now - t_data > 15:
                        print("   (no data for 15 s: is the W10b sketch uploaded and the Serial Monitor closed?)", flush=True)
                        t_data = now
                    continue
                out.write(line + "\n")
                if line.startswith("#"):
                    print("   Nano: " + line, flush=True)
                    continue
                rows, _ = parse_lines([line])
                if not rows:
                    continue
                t, n, ssh, sbus, mode = rows[0]
                data += 1
                t_data = now
                p = (ssh / n * SHUNT_LSB_V / 0.1 * 1000) * (sbus / n * BUS_LSB_V)
                a = sums.setdefault(mode, [0.0, 0])
                a[0] += p
                a[1] += 1
                if mode != last_mode:
                    print(f"   {now - t_start:6.0f} s  mode {mode} ({MODES.get(mode, '?')}): {p:.1f} mW", flush=True)
                    last_mode = mode
                    if mode == 7:
                        print("   mode 7 = all pins high: the FPGA is not configured or wires 8 are loose.", flush=True)
                if now - t_show > 60:
                    t_show = now
                    print("   means so far: " + ", ".join(f"{MODES.get(m, m)} {s / k:.1f} mW" for m, (s, k) in sorted(sums.items())),
                          flush=True)
        except KeyboardInterrupt:
            print("\nStopped.")
    print(f"{data} windows logged.")
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=None)
    ap.add_argument("--minutes", type=float, default=22.0)
    ap.add_argument("--analyze", default=None, help="analyse a saved log instead of logging")
    ap.add_argument("--interval", type=int, default=None, help="CNN clock cycles per sample (default: w10b_build.json, else 3307)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    ii = args.interval or cnn_interval(HERE)
    if args.analyze:
        res = analyze_file(args.analyze, args.out or HERE / "w10b_energy.json", ii)
        return 0 if res else 1
    try:
        import serial  # noqa: F401
    except ImportError:
        print("pyserial is missing. Run   python -m pip install pyserial   and then this again.")
        return 2
    port = find_port(args.port)
    if not port:
        return 2
    csv_path = HERE / time.strftime("w10b_log_%Y%m%d_%H%M%S.csv")
    try:
        n = log(port, args.minutes, csv_path)
    except Exception as e:                                              # noqa: BLE001
        print(f"Could not log from {port}: {e}\n(Close the Arduino Serial Monitor; check the port with --port.)")
        return 1
    if not n:
        return 1
    res = analyze_file(csv_path, args.out or HERE / "w10b_energy.json", ii)
    return 0 if res else 1


if __name__ == "__main__":
    sys.exit(main())
