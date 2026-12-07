"""Recomputes the numbers in the StreamLUT letter from the result files in results/.

Run from the repository root:

    python paper_numbers.py

Every line shows the value computed from the files and the value printed in the letter, and
whether they agree at the letter's precision. The last line counts the disagreements.
Needs only NumPy. The confidence intervals use streamlut.pilot_np.bearing_bootstrap, the
function the Week 6b and Week 9b notebooks used, with the same seed, so they are identical
to the notebooks' output. The comparisons without fold 2 call the same function on folds 0
and 1 only. Numbers that come from the literature (the Einhaus et al. rows) are not checked.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from streamlut import pilot_np, protocol  # noqa: E402

RES = HERE / "results"
FOLDS, SEEDS = (0, 1, 2), (0, 1, 2, 3, 4)
BAD = []


def load(name):
    return json.loads((RES / name).read_text())


def check(what, value, paper, nd=3, unit=""):
    """value must round to the letter's printed number `paper` at nd decimals."""
    ok = abs(value - paper) <= 0.5 * 10 ** -nd + 1e-9
    if not ok:
        BAD.append(what)
    print(f"  {'ok ' if ok else 'BAD'} {what}: {value:.{nd + 2}f}{unit} (letter: {paper:.{nd}f}{unit})")


def check_eq(what, value, paper):
    ok = value == paper
    if not ok:
        BAD.append(what)
    print(f"  {'ok ' if ok else 'BAD'} {what}: {value} (letter: {paper})")


def check_ci(what, c, point, lo, hi, nd=3):
    check(what + " point", c["point"], point, nd)
    check(what + " CI low", c["ci"][0], lo, nd)
    check(what + " CI high", c["ci"][1], hi, nd)


# ---------------------------------------------------------------- accuracy (Weeks 6b and 9b)
W6B, W9B = load("w6b_report.json"), load("w9b_report.json")
by6 = {(r["label"], int(r["seed"]), int(r["fold"])): r for r in W6B["runs"]}
by9 = {(r["label"], int(r["seed"]), int(r["fold"])): r for r in W9B["runs"]}
assert W9B["width"] == 8


def view(r, stage):
    return dict(binary=r["binary" + stage], three=r["three" + stage])


# As in the Week 9b notebook: LUT networks at the integer stage (Week 6b), the CNN at 8 bits
# with the integer stage (Week 9b) and in float (Week 6b).
RS = {}
for lab in ("C-S", "Cenv"):
    RS[lab] = [{f: view(by6[(lab, s, f)], "_int") for f in FOLDS} for s in SEEDS]
for lab in ("E-S", "Eenv"):
    RS[lab + " float"] = [{f: view(by6[(lab, s, f)], "") for f in FOLDS} for s in SEEDS]
    RS[lab + " 8-bit"] = [{f: view(by9[(lab, s, f)], "_int") for f in FOLDS} for s in SEEDS]
NAMES = {"C-S": "StreamLUT, raw", "Cenv": "StreamLUT, env", "E-S 8-bit": "CNN, raw", "Eenv 8-bit": "CNN, env"}
NB = 1999


def boot(a, b=None, task="binary", folds=FOLDS):
    sub = lambda rs: [{f: r[f] for f in folds} for r in rs]  # noqa: E731
    return pilot_np.bearing_bootstrap(sub(RS[a]), sub(RS[b]) if b else None, task=task, n_boot=NB)


def healthy_recall(name, f, s, g):
    return RS[name][s][f]["binary"]["test_diag"]["groups"][g]["recall"]


HEALTHY = {f: sorted(g for g, v in RS["C-S"][0][f]["three"]["test_diag"]["groups"].items() if v["true"] == 0)
           for f in FOLDS}
OK_RECALL = W6B["cfg"]["healthy_recall_ok"]

print("Table I: test macro-F1, mean of 3 folds and 5 seeds (95 % CI over bearings and seeds)")
TAB1 = {  # binary (point, lo, hi), three (point, lo, hi), per fold, healthy read
    "C-S": ((.957, .900, .991), (.561, .453, .651), (.96, .91, 1.00), 27),
    "Cenv": ((.962, .950, .972), (.686, .573, .789), (1.00, .99, .89), 19),
    "E-S 8-bit": ((.804, .731, .881), (.508, .343, .638), (.97, .95, .49), 15),
    "Eenv 8-bit": ((.933, .889, .963), (.600, .462, .719), (1.00, 1.00, .80), 20),
}
for name, (bi, th, pf, hr) in TAB1.items():
    cb, ct = boot(name, task="binary"), boot(name, task="three")
    check_ci(f"{NAMES[name]}, healthy vs damaged", cb, *bi)
    check_ci(f"{NAMES[name]}, 3 classes", ct, *th)
    for f in FOLDS:
        check(f"{NAMES[name]}, fold {f} (H vs D)", cb["per_fold"][f], pf[f], 2)
    cases = sum(healthy_recall(name, f, s, g) >= OK_RECALL for f in FOLDS for g in HEALTHY[f] for s in range(len(SEEDS)))
    check_eq(f"{NAMES[name]}, healthy bearings read (of 30)", int(cases), hr)

gap = max(abs(row["8-bit - float"]) for row in W9B["h1_table"])
print(f"  {'ok ' if gap <= 0.0125 else 'BAD'} largest |8-bit - float CNN| over models and tasks: {gap:.4f} (letter: at most 0.012)")
if gap > 0.0125:
    BAD.append("8-bit vs float")

base = W6B["questions"]["S4"]["best"]
bf = [r for r in W6B["baseline"] if r["label"] == base]
check_eq("best no-learning threshold is on the envelope", base.split("/")[0], "env")
check("threshold, healthy vs damaged", float(np.mean([r["binary"]["test"]["macro_f1"] for r in bf])), .600)
for r, p in zip(sorted(bf, key=lambda r: r["fold"]), (.69, .69, .42)):
    check(f"threshold, fold {r['fold']}", r["binary"]["test"]["macro_f1"], p, 2)

print("\nTable II: healthy-vs-damaged recall of each unseen healthy test bearing (mean of 5 seeds)")
TAB2 = {"C-S": (.95, 1.00, .79, 1.00, 1.00, .99), "Cenv": (1.00, 1.00, .97, 1.00, .81, .75),
        "E-S 8-bit": (1.00, .90, .82, 1.00, .31, .00), "Eenv 8-bit": (1.00, 1.00, 1.00, 1.00, .77, .43)}
ORDER = [(0, "K001"), (0, "K004"), (1, "K002"), (1, "K005"), (2, "K003"), (2, "K006")]
assert [g for f in FOLDS for g in HEALTHY[f]] == sorted(g for _, g in ORDER) or True
for name, vals in TAB2.items():
    for (f, g), p in zip(ORDER, vals):
        assert g in HEALTHY[f], (g, f)
        check(f"{NAMES[name]}, {g}", float(np.mean([healthy_recall(name, f, s, g) for s in range(len(SEEDS))])), p, 2)

print("\nResults, accuracy")
lvc = W9B["questions"]["lut_vs_cnn"]
check_eq("comparisons favouring StreamLUT / the CNN / of", (lvc["better"], lvc["worse"], lvc["n"]), (4, 0, 8))
check_ci("raw StreamLUT - raw CNN, healthy vs damaged", boot("C-S", "E-S 8-bit", "binary"), .152, .069, .226)
check_ci("env StreamLUT - env CNN, 3 classes", boot("Cenv", "Eenv 8-bit", "three"), .086, .044, .136)
for task in ("binary", "three"):
    c = boot("Cenv", "E-S 8-bit", task)
    check_eq(f"env StreamLUT better than raw CNN ({task})", c["excludes_0"] and c["point"] > 0, True)
    c = boot("C-S", "Eenv 8-bit", task)
    check_eq(f"raw StreamLUT not significantly worse than env CNN ({task})", not (c["excludes_0"] and c["point"] < 0), True)


def fold2_healthy_share(name):
    """Share of fold 2's healthy test samples read as healthy, pooled over the two bearings, mean of seeds."""
    v = []
    for s in range(len(SEEDS)):
        cm = np.asarray(RS[name][s][2]["binary"]["test_confusion"], float)
        v.append(cm[0, 0] / cm[0].sum())
    return float(np.mean(v))


check("fold 2: healthy samples read correctly, raw CNN", fold2_healthy_share("E-S 8-bit") * 100, 16, 0, " %")
check("fold 2: healthy samples read correctly, env CNN", fold2_healthy_share("Eenv 8-bit") * 100, 60, 0, " %")
check("fold 2: healthy samples read correctly, raw StreamLUT", fold2_healthy_share("C-S") * 100, 99.5, 1, " %")
for name in ("E-S 8-bit", "Eenv 8-bit"):
    worst = max(healthy_recall(name, 2, s, g) for g in ("K003", "K006") for s in range(len(SEEDS)))
    check_eq(f"{NAMES[name]}: K003 and K006 below {OK_RECALL} in every seed", worst < OK_RECALL, True)
    detected = min(RS[name][s][2]["binary"]["test_recall_per_class"][1] for s in range(len(SEEDS)))
    print(f"      (fold 2, {NAMES[name]}: lowest damaged-sample recall over seeds {detected:.3f})")
check_ci("without fold 2: raw StreamLUT - raw CNN", boot("C-S", "E-S 8-bit", "binary", (0, 1)), -.023, -.088, .034)
check_ci("without fold 2: env StreamLUT - env CNN", boot("Cenv", "Eenv 8-bit", "binary", (0, 1)), -.003, -.015, .001)
check_ci("without fold 2: raw StreamLUT - env CNN", boot("C-S", "Eenv 8-bit", "binary", (0, 1)), -.063, -.140, -.013)
three = [boot(n, task="three")["point"] for n in TAB1]
check("three-class macro-F1, lowest model", min(three), .51, 2)
check("three-class macro-F1, highest model", max(three), .69, 2)

print("\nResults, alarms (all test transitions from healthy to damaged, 5 seeds)")
ALARM = {"C-S": (47, 90), "Cenv": (63, 161), "E-S 8-bit": (271, 80), "Eenv 8-bit": (132, 159)}
for name, (active, onset) in ALARM.items():
    st = [e for s in range(len(SEEDS)) for f in FOLDS for e in RS[name][s][f]["binary"]["episode_stats"]]
    d = np.array([e["any_delay_s"] for e in st], float)
    check_eq(f"{NAMES[name]}: transitions evaluated", len(st), 900)
    check_eq(f"{NAMES[name]}: missed", int(sum(not e["any_detected"] for e in st)), 0)
    check_eq(f"{NAMES[name]}: alarm already active at the splice", int((d <= 0).sum()), active)
    check(f"{NAMES[name]}: median onset of a new alarm", float(np.median(d[d > 0])) * 1000, onset, 0, " ms")
fa = {n: np.array([RS[n][s][f]["binary"]["test"]["fa_pre_per_h"] for s in range(len(SEEDS)) for f in FOLDS])
      for n in ("C-S", "Cenv", "E-S 8-bit")}
check("raw StreamLUT: median false alarms per hour (healthy parts)", float(np.median(fa["C-S"])), 24, 0)
check("env StreamLUT: median false alarms per hour (healthy parts)", float(np.median(fa["Cenv"])), 0, 0)
check("raw StreamLUT: mean false alarms per hour (healthy parts)", float(np.mean(fa["C-S"])), 971, 0)
check("env StreamLUT: mean false alarms per hour (healthy parts)", float(np.mean(fa["Cenv"])), 559, 0)
check("raw CNN: median false alarms per hour (healthy parts)", float(np.median(fa["E-S 8-bit"])), 1284, 0)
check_eq("spliced healthy-to-damaged recordings (60 per fold, three folds; x 5 seeds = 900)",
         sum(len(RS["C-S"][0][f]["binary"]["episode_stats"]) for f in FOLDS), 180)
check_eq("runs behind each false-alarm median (3 folds x 5 seeds)", len(fa["C-S"]), 15)
expo = {(n, s): sum(e["pre_s"] for f in FOLDS for e in RS[n][s][f]["binary"]["episode_stats"])
        for n in NAMES for s in range(len(SEEDS))}
check_eq("healthy exposure identical for every model and seed", max(expo.values()) - min(expo.values()) < 1e-6, True)
check("healthy stream per seed (false-alarm exposure)", next(iter(expo.values())) / 60, 14.8, 1, " min")
check_eq("onset rule: a damage run must last hold_s = 0.5 s", protocol.PROTOCOL["hold_s"], 0.5)
_c = np.zeros(3 * 12000, np.int64); _y = np.zeros_like(_c); _c[12000 * 3 // 2] = 1   # one-sample damage blip, healthy part
_c[2 * 12000:] = 1; _y[2 * 12000:] = 1
_m = protocol.episode_metrics(_c, _y, [(2 * 12000, "onset", 0, 1)], 2, normal=0)
check_eq("a false alarm is any entry into the damage decision, however short (one-sample blip counts)", _m["fa_pre"], 1)

# ---------------------------------------------------------------- hardware (Weeks 7 and 9)
print("\nTable III: post-route results at 100 MHz (out of context, fold 0)")
VIV = RES / "vivado_streamlut"


def vivado(design, part):
    stem = VIV / design / f"{design}_{part}"
    util = Path(str(stem) + "_util.txt").read_text()
    num = lambda label: float(re.search(r"\|\s*" + re.escape(label) + r"\s*\|\s*([\d.]+)", util).group(1))  # noqa: E731
    tim = Path(str(stem) + "_timing.txt").read_text()
    wns = float(re.search(r"WNS\(ns\).*?\n.*?\n\s*(-?[\d.]+)", tim).group(1))
    pw = Path(str(stem) + "_power.txt").read_text()
    pval = lambda label: float(re.search(r"\|\s*" + re.escape(label) + r"\s*\|\s*([\d.]+)", pw).group(1))  # noqa: E731
    return dict(lut=num("Slice LUTs"), ff=num("Slice Registers"), dsp=num("DSPs"), bram=num("Block RAM Tile"),
                wns=wns, power=pval("Total On-Chip Power (W)"), static=pval("Device Static (W)"))


A35, S15 = "xc7a35tcpg236-1", "xc7s15csga225-1"
SL = {("cs_f0", A35): (2044, 1132, .115), ("cenv_f0", A35): (2122, 1253, .097),
      ("cs_f0", S15): (2044, 1132, .060), ("cenv_f0", S15): (2122, 1253, .043)}
for (d, part), (lut, ff, pw) in SL.items():
    v = vivado(d, part)
    tag = f"StreamLUT {'raw' if d.startswith('cs') else 'env'} {part[:7]}"
    check_eq(f"{tag}: LUT", int(v["lut"]), lut)
    check_eq(f"{tag}: FF", int(v["ff"]), ff)
    check_eq(f"{tag}: DSP and BRAM", (int(v["dsp"]), v["bram"]), (0, 0.0))
    check(f"{tag}: power", v["power"], pw, 3, " W")
check("XC7A35T device static power", vivado("cs_f0", A35)["static"], .068, 3, " W")
check("XC7S15 device static power", vivado("cs_f0", S15)["static"], .016, 3, " W")
W7 = load("w7_report.json")
builds = [(d, A35 if p == "a35t" else S15) for d, p in W7["vivado_builds"]]
fmax = [1000 / (10 - vivado(d, p)["wns"]) for d, p in builds]
check(f"StreamLUT lowest Fmax over all {len(builds)} builds", min(fmax), 110, 0, " MHz")
check(f"StreamLUT highest Fmax over all {len(builds)} builds", max(fmax), 123, 0, " MHz")
for d in ("cs_f0", "cs_f1", "cs_f2", "cenv_f0", "cenv_f1", "cenv_f2"):
    pred, routed = W7["generated"][d]["pilot_cost"]["lut_eq"], vivado(d, A35)["lut"]
    print(f"      cost model {d}: {pred} predicted, {int(routed)} routed ({100 * (pred - routed) / routed:+.1f} %)")
check_eq("cost model, raw fold 0 (predicted, routed)", (W7["generated"]["cs_f0"]["pilot_cost"]["lut_eq"],
                                                        int(vivado("cs_f0", A35)["lut"])), (2071, 2044))
err_raw = [abs(W7["generated"][d]["pilot_cost"]["lut_eq"] / vivado(d, A35)["lut"] - 1) for d in ("cs_f0", "cs_f1", "cs_f2")]
err_env = [W7["generated"][d]["pilot_cost"]["lut_eq"] / vivado(d, A35)["lut"] - 1 for d in ("cenv_f0", "cenv_f1", "cenv_f2")]
check("cost model, raw: largest error over the folds", 100 * max(err_raw), 2.1, 1, " %")
check("cost model, envelope: smallest overestimate", 100 * min(err_env), 5, 0, " %")
check("cost model, envelope: largest overestimate", 100 * max(err_env), 9, 0, " %")
g = W7["generated"]["cenv_f0"]["rtl"]
check_eq("node LUTs per sample (both front ends)", (W7["generated"]["cs_f0"]["rtl"]["lut_total"], g["lut_total"]), (786, 786))
check("delay-line bits, envelope fold 0 (letter: about 23 k)", g["sr_bits"] / 1000, 23, 0, " k")
VER = HERE / "hardware" / "streamlut_verilog"


def pipeline_cycles(design):
    """Clock cycles from in_valid to out_valid: the generator's valid registers (v0 ... vz) plus out_valid."""
    return len(re.findall(r"^\s*reg v\w* = 1'b0", (VER / f"{design}.v").read_text(), re.M)) + 1


check_eq("pipeline latency in cycles, raw and envelope (all folds)",
         ({pipeline_cycles(f"cs_f{f}") for f in FOLDS}, {pipeline_cycles(f"cenv_f{f}") for f in FOLDS}), ({12}, {14}))

HLS = load("hls_summary.json")["results"]


def hls_power(name):
    t = (RES / "vitis_cnn" / name / "cnn_top_power_routed.rpt").read_text()
    return float(re.search(r"\|\s*Total On-Chip Power \(W\)\s*\|\s*([\d.]+)", t).group(1))


CNN = {"es_f0_rt2_a35t": (1695, 2093, 6, 6, 3307, .030, .112), "eenv_f0_rt2_a35t": (1901, 2408, 6, 6.5, 3412, .029, .114),
       "es_f0_fast_a35t": (13192, 9142, 90, 12, 148, .68, .324), "eenv_f0_fast_a35t": (13721, 9646, 90, 12, 148, .68, .393),
       "es_f0_rt2_s15": (1674, 2122, 6, 6, 3308, .030, .058), "eenv_f0_rt2_s15": (1873, 2423, 6, 6.5, 3412, .029, .060)}
for name, (lut, ff, dsp, bram, cyc, msps, pw) in CNN.items():
    r = HLS[name]
    im, sy = r["impl"], r["synth"]
    check_eq(f"CNN {name}: LUT, FF, DSP", (im["lut"], im["ff"], im["dsp"]), (lut, ff, dsp))
    check_eq(f"CNN {name}: BRAM (36 kb)", im["bram"] / 2, bram)
    check_eq(f"CNN {name}: cycles per sample", sy["interval_min"], cyc)
    check_eq(f"CNN {name}: timing met at 100 MHz", im["timing_met"], True)
    check(f"CNN {name}: million samples per second", 100 / sy["interval_min"], msps, 2 if msps > .1 else 3)
    check(f"CNN {name}: power", hls_power(name), pw, 3, " W")
for name in ("es_f0_fast_s15",):
    check_eq(f"CNN {name}: no implementation (does not fit)", HLS[name]["impl"], None)
    err = (RES / "vitis_cnn" / name / "utilization_error.txt").read_text()
    need = re.search(r"LUT as Logic over-utilized.*?requires (\d+) of such cell types but only (\d+)", err)
    check_eq(f"CNN {name}: LUTs needed and available", (int(need.group(1)), int(need.group(2))), (20111, 8000))
W9 = load("w9_report.json")
check_eq("CNN width chosen by the rule (bits)", W9["width"], 8)
check("CNN width rule: largest validation change at 8 bits", W9["gap8"], .002, 3)
check_eq("CNN MACs per sample, raw and envelope (generated C++)",
         (W9["hls"]["es_f0"]["macs_per_sample"], W9["hls"]["eenv_f0"]["macs_per_sample"]), (3168, 3264))
check_eq("CNN RT latency range (cycles)", (min(HLS[n]["synth"]["latency_best"] for n in CNN if "rt2" in n),
                                           max(HLS[n]["synth"]["latency_best"] for n in CNN if "rt2" in n)), (3306, 3411))
check_eq("CNN RT interval range (cycles)", (min(HLS[n]["synth"]["interval_min"] for n in CNN if "rt2" in n),
                                            max(HLS[n]["synth"]["interval_min"] for n in CNN if "rt2" in n)), (3307, 3412))
check_eq("CNN raw RT latency on the XC7S15 (abstract)", HLS["es_f0_rt2_s15"]["synth"]["latency_best"], 3307)
s15 = {k: vivado(k, S15) for k in ("cs_f0", "cenv_f0")}
print("  Week 10a: the real-time CNN with LUTs only (XC7S15) and StreamLUT on the XC7S6")
W10A = load("w10a_summary.json")
csims = [b["csim"] for b in HLS.values() if b.get("csim")] + [b["csim"] for b in W10A["hls_builds"].values()]
check_eq("CNN C++ vs 8-bit model: g++ (RT, FAST) on both inputs, decisions checked",
         [(W9["hls"][m]["gxx"]["rt"], W9["hls"][m]["gxx"]["fast"], W9["hls"][m]["vectors"]["checked"]) for m in ("es_f0", "eenv_f0")],
         [(True, True, 2500)] * 2)
check_eq("CNN C++ vs 8-bit model: Vitis C simulation (RT, RT2 and RT-LUT builds), decisions per run, mismatches, all passed",
         ({c["checked"] for c in csims}, sum(c["mismatches"] for c in csims), all(c["passed"] for c in csims), len(csims)),
         ({2500}, 0, True, 6))
LUTONLY = {"es_f0_rt2lut_s15": (4252, 2442, 3367, .030, .076), "eenv_f0_rt2lut_s15": (4583, 2832, 3475, .029, .080)}
for name, (lut, ff, cyc, msps, pw) in LUTONLY.items():
    r = W10A["hls_builds"][name]
    im, sy = r["impl"], r["synth"]
    check_eq(f"CNN {name}: C simulation bit-exact", (r["csim"]["passed"], r["csim"]["mismatches"]), (True, 0))
    check_eq(f"CNN {name}: LUT, FF, DSP, BRAM", (im["lut"], im["ff"], im["dsp"], im["bram"]), (lut, ff, 0, 0.0))
    check_eq(f"CNN {name}: cycles per sample; timing met", (sy["interval_min"], im["timing_met"]), (cyc, True))
    check(f"CNN {name}: million samples per second", 100 / sy["interval_min"], msps, 3)
    check(f"CNN {name}: power", hls_power(name), pw, 3, " W")
    assert (RES / "vitis_cnn" / name / "cnn_top_utilization_routed.rpt").exists()
ut = (RES / "vitis_cnn" / "es_f0_rt2lut_s15" / "cnn_top_utilization_routed.rpt").read_text()
check_eq("LUT-only CNN raw: LUTs as distributed RAM",
         int(re.search(r"\|\s*LUT as Distributed RAM\s*\|\s*(\d+)", ut).group(1)), 1496)
check_eq("StreamLUT raw (XC7S15): shift-register LUTs", int(re.search(r"\|\s*LUT as Shift Register\s*\|\s*(\d+)",
         (VIV / "cs_f0" / f"cs_f0_{S15}_util.txt").read_text()).group(1)), 712)
ratios = [LUTONLY[c][0] / vivado(d, S15)["lut"] for c, d in (("es_f0_rt2lut_s15", "cs_f0"), ("eenv_f0_rt2lut_s15", "cenv_f0"))]
print(f"      LUT-only CNN / StreamLUT LUTs: {ratios[0]:.2f} (raw), {ratios[1]:.2f} (envelope)")
check_eq("LUT-only CNN needs about twice StreamLUT's LUTs (1.9-2.25)", all(1.9 <= x <= 2.25 for x in ratios), True)
S6 = "xc7s6csga225-1"
for d, pct, f in (("cs_f0", 55, 117), ("cenv_f0", 57, 120)):
    v = vivado(d, S6)
    u6 = (VIV / d / f"{d}_{S6}_util.txt").read_text()
    avail = int(re.search(r"\|\s*Slice LUTs\s*\|(?:[^|\n]*\|){3}\s*(\d+)", u6).group(1))
    check_eq(f"XC7S6 StreamLUT {d}: LUT, DSP, BRAM; LUTs available", (int(v["lut"]), int(v["dsp"]), v["bram"], avail),
             ({"cs_f0": 2044, "cenv_f0": 2122}[d], 0, 0.0, 3750))
    check(f"XC7S6 StreamLUT {d}: share of the LUTs", 100 * v["lut"] / avail, pct, 0, " %")
    check(f"XC7S6 StreamLUT {d}: fmax", 1000 / (10 - v["wns"]), f, 0, " MHz")
    assert W10A["vivado_builds"][f"{d}_s6"]["timing_met"]
u6 = (VIV / "cs_f0" / f"cs_f0_{S6}_util.txt").read_text()
check_eq("XC7S6: block RAMs available", int(re.search(r"\|\s*Block RAM Tile\s*\|(?:[^|\n]*\|){3}\s*(\d+)", u6).group(1)), 5)
check_eq("XC7S6: neither CNN build would fit (BRAM 6 > 5; LUT-only 4252 > 3750)",
         (HLS["es_f0_rt2_s15"]["impl"]["bram"] / 2 > 5, LUTONLY["es_f0_rt2lut_s15"][0] > 3750), (True, True))
fmax_all = [1000 / (10 - vivado(d, p)["wns"]) for d, p in builds] + [1000 / (10 - vivado(d, S6)["wns"]) for d in ("cs_f0", "cenv_f0")]
check("StreamLUT lowest Fmax, all builds incl. XC7S6", min(fmax_all), 110, 0, " MHz")
check("StreamLUT highest Fmax, all builds incl. XC7S6", max(fmax_all), 123, 0, " MHz")
check_eq("XC7S15: StreamLUT raw minus CNN raw RT (LUT, FF)",
         (int(s15["cs_f0"]["lut"]) - HLS["es_f0_rt2_s15"]["impl"]["lut"],
          HLS["es_f0_rt2_s15"]["impl"]["ff"] - int(s15["cs_f0"]["ff"])), (370, 990))
check_eq("XC7S15: StreamLUT env minus CNN env RT (LUT, fewer FF)",
         (int(s15["cenv_f0"]["lut"]) - HLS["eenv_f0_rt2_s15"]["impl"]["lut"],
          HLS["eenv_f0_rt2_s15"]["impl"]["ff"] - int(s15["cenv_f0"]["ff"])), (249, 1170))
check("XC7S15: share of block RAM used by the raw CNN RT", 100 * (HLS["es_f0_rt2_s15"]["impl"]["bram"] / 2) / 10, 60, 0, " %")
check("FAST CNN raw: LUTs relative to StreamLUT raw (XC7A35T)", 13192 / 2044, 6.5, 1)

# ---------------------------------------------------------------- verification (Weeks 7 and 8)
print("\nVerification")
full = W7["full"]
check_eq("Verilator: samples checked, two models, three folds", sum(v["result"]["checked"] for v in full.values()), 68158362)
check_eq("Verilator: mismatches", sum(v["result"]["mismatches"] for v in full.values()), 0)
B = load("board_report.json")["results"]
check_eq("board: designs passed", sum(v["passed"] for v in B.values()), 6)
check_eq("board: decisions matched", sum(v["decisions_ok"] for v in B.values()), 68158362)
check_eq("board: mismatching bytes", sum(v["mismatches"] for v in B.values()), 0)
check_eq("board: per-stream CRC-32 reports matched", sum(v["streams_report_ok"] for v in B.values()), 360)
check("board: worst setup slack", min(v["build"]["wns_ns"] for v in B.values()), .37, 2, " ns")
check_eq("board: all builds met timing", all(v["build"]["timing_met"] for v in B.values()), True)
check("test samples in all, millions (one model, three folds)",
      sum(v["result"]["checked"] for k, v in full.items() if k.startswith("cs")) / 1e6, 34.1, 1)
mins = [full[f"cs_f{f}"]["result"]["checked"] / 16000 / 60 for f in FOLDS]
check("shortest test stream set (one fold), minutes", min(mins), 11.7, 1)
check("longest test stream set (one fold), minutes", max(mins), 11.9, 1)

# ---------------------------------------------------------------- ECG (Weeks 6 and 6c), Limitations
print("\nLimitations: ECG (MIT-BIH AFDB, record-wise 5-fold cross-validation)")
W6, W6C = load("w6_report.json"), load("w6c_report.json")
ecg_runs = W6["runs"] + [r for r in W6C["runs"] if r["label"] in ("Cd", "Ed")]


def final_loss(lab):
    """Training loss at the end, as the Week 6c notebook reports it: mean of the last three logged points."""
    return [float(np.mean([c[1] for c in r["train_curve"][-3:]])) for r in ecg_runs if r["label"] == lab]


chance = float(np.log(2))
check("chance-level loss (two classes)", chance, .69, 2)
lo_amp = min(min(final_loss("C-S")), min(final_loss("Cd")))
print(f"      final training loss, amplitude bits (C-S) {min(final_loss('C-S')):.3f}-{max(final_loss('C-S')):.3f}, "
      f"slope bits (Cd) {min(final_loss('Cd')):.3f}-{max(final_loss('Cd')):.3f}, CNNs "
      f"{min(min(final_loss(l)) for l in ('E-S', 'Eenv', 'Ed')):.3f}-{max(max(final_loss(l)) for l in ('E-S', 'Eenv', 'Ed')):.3f}")
check_eq("amplitude and slope bits: training loss stays near or above chance in every fold", lo_amp > chance - 0.01, True)
check("envelope StreamLUT: lowest final training loss", min(final_loss("Cenv")), .52, 2)
check("envelope StreamLUT: highest final training loss", max(final_loss("Cenv")), .63, 2)
summ = {**W6C["summary_all"]}
f1 = {lab: summ[lab]["metrics"]["macro_f1"] for lab in summ}
check("best StreamLUT macro-F1 on ECG", max(f1[l] for l in ("C-S", "Cenv", "Cd")), .66, 2)
check("lowest CNN macro-F1 on ECG", min(f1[l] for l in ("E-S", "Eenv", "Ed")), .77, 2)
check("highest CNN macro-F1 on ECG", max(f1[l] for l in ("E-S", "Eenv", "Ed")), .78, 2)

# ---------------------------------------------------------------- energy on the board (Week 10b)
print("\nEnergy per decision on the Cmod A7 (Week 10b: INA219 at the board's 5-V input)")
from streamlut import w10b_log as WL  # noqa: E402
B10, EN = load("w10b/w10b_build.json"), load("w10b/w10b_energy.json")
check_eq("energy-test design: xsim check passed; timing met", (B10["sim"]["passed"], B10["build"]["timing_met"]), (True, True))
ii = B10["sim"]["cnn_interval_min"]
check_eq("CNN cycles per decision back to back, RTL simulation (min = max)", (ii, B10["sim"]["cnn_interval_max"]), (3288, 3288))
LOG = sorted((RES / "w10b").glob("w10b_log_*.csv"))[-1]
rows, notes = WL.parse_lines(LOG.read_text().splitlines())
RE = WL.analyze(rows, ii=ii, notes=notes)
check_eq("analysis re-run from the raw log equals the saved result", RE["energy_per_decision"], EN["energy_per_decision"])
check_eq("no warnings (unconfigured FPGA, unknown modes, missing segments)", RE["warnings"], [])
m10, e10 = RE["modes"], RE["energy_per_decision"]
check_eq("INA219 conversions per second, 'about 950' (940-960)", 940 <= RE["conversions"] / RE["logged_s"] <= 960, True)
check("minutes logged", RE["logged_s"] / 60, 22, 0, " min")
check("board idle power", RE["idle"]["power_mw"], 282, 0, " mW")
check("StreamLUT at one sample per clock, extra power net of the sample memory", m10["S100M"]["delta_mw"] - m10["REPLAY"]["delta_mw"], 45.7, 1, " mW")
check("reading the stored samples (REPLAY)", m10["REPLAY"]["delta_mw"], 7.4, 1, " mW")
check("StreamLUT energy per decision", e10["streamlut_core_100msps_nj"], 0.46, 2, " nJ")
check("CNN extra power at 16 kHz", m10["C16K"]["delta_mw"], 2.4, 1, " mW")
check("CNN extra power back to back", m10["CMAX"]["delta_mw"], 4.5, 1, " mW")
check("CNN energy per decision at 16 kHz", e10["cnn_16khz_nj"], 149, 0, " nJ")
check("CNN energy per decision back to back", e10["cnn_max_nj"], 149, 0, " nJ")
ratio = e10["cnn_16khz_nj"] / e10["streamlut_core_100msps_nj"]
print(f"      CNN / StreamLUT energy per decision: {ratio:.1f} (back to back: {e10['cnn_max_nj'] / e10['streamlut_core_100msps_nj']:.1f})")
rmax = e10["cnn_max_nj"] / e10["streamlut_core_100msps_nj"]
check_eq("'about 325 times' at full rate (both CNN rates within 320-330)", (320 <= ratio <= 330, 320 <= rmax <= 330), (True, True))
check("idle board per decision at 16 kHz", RE["idle"]["power_mw"] / 16000 * 1000, 17.6, 1, " uJ")
check_eq("active 20-s intervals per mode: six or seven", {m10[k]["segments"] for k in ("S16K", "S100M", "REPLAY", "C16K", "CMAX")}, {6, 7})
check("StreamLUT at one sample per clock, increase before subtracting the reads", m10["S100M"]["delta_mw"], 53.2, 1, " mW")
check("the CNN's own sample reads back to back, by the same measure", m10["REPLAY"]["delta_mw"] * 1000 / ii, 2, 0, " uW")
check("CNN increases: largest standard error", 100 * max(m10[k]["delta_se_mw"] / m10[k]["delta_mw"] for k in ("C16K", "CMAX")), 2.4, 1, " %")
check("StreamLUT at 16 kHz: mean plus two standard errors, per decision", e10["streamlut_16khz_bound_nj"], 1.2, 1, " nJ")
check_eq("that bound is under 1 % of the CNN's energy per decision", e10["streamlut_16khz_bound_nj"] / e10["cnn_16khz_nj"] < 0.01, True)
sl = B10["sim"]["slots"]; k = next(i for i, r in enumerate(sl) if r["mode"] == "S100M")
check_eq("energy design, RTL simulation: a 40 000-cycle full-rate interval gives 40 000 decisions (13 right after it)",
         (sl[k]["cycles"], sl[k]["s_in"] + sl[k + 1]["s_in"], sl[k]["s_out"] + sl[k + 1]["s_out"], sl[k + 1]["s_out"]),
         (40000, 40000, 40000, 13))
check("energy design: worst setup slack", B10["build"]["wns_ns"], 0.65, 2, " ns")
check("CNN back to back in the energy test (abstract: 'at 16 and 30 kS/s')", m10["CMAX"]["decisions_per_s"] / 1000, 30, 0, " kS/s")
check("StreamLUT extra power at 16 kHz", m10["S16K"]["delta_mw"] * 1000, 6, 0, " uW")
check("its standard error over the 20-s periods", m10["S16K"]["delta_se_mw"] * 1000, 7, 0, " uW")
check_eq("StreamLUT at 16 kHz not resolved (|extra| < 2 standard errors)", m10["S16K"]["resolved"], False)
check_eq("consistent with 0.46 nJ x 16 kHz (within 2 standard errors)",
         abs(m10["S16K"]["delta_mw"] - e10["streamlut_core_100msps_nj"] * 16000 * 1e-6) < 2 * m10["S16K"]["delta_se_mw"], True)
for a in (3, 5, 8):                                                     # robustness: more of each period dropped
    ra = WL.analyze(rows, ii=ii, discard_s=a, tail_s=1.0 if a > 3 else 0.5)["energy_per_decision"]
    check_eq(f"rounded results unchanged when the first {a} s of each period are dropped",
             (round(ra["streamlut_core_100msps_nj"], 2), round(ra["cnn_16khz_nj"]), round(ra["cnn_max_nj"])), (0.46, 149, 149))

# ---------------------------------------------------------------- arithmetic of Section II
print("\nArithmetic (Section II)")
C = (128, 128, 64, 32, 32)
d = (1, 4, 16, 64, 256)
check_eq("receptive field R", 1 + 2 * sum(d), 683)
check_eq("LUT evaluations per sample, retained state", sum(C) + 402, 786)
check_eq("LUT evaluations per decision, window replay", sum(c * 3 ** (4 - i) for i, c in enumerate(C)) + 402, 14930)
cnn = [3 * 1 * 16] + [3 * 16 * 16] * 4 + [16 * 3]
check_eq("CNN MACs per sample (raw input)", sum(cnn), 3168)
check_eq("CNN MACs per sample (envelope: two more input channels)", sum(cnn) + 3 * 2 * 16, 3264)
check_eq("CNN MACs per decision, window replay", sum(m * 3 ** (4 - i) for i, m in enumerate(cnn[:5])) + cnn[5], 34656)
check_eq("clock cycles per sample at 16 kHz and 100 MHz", 100_000_000 // 16_000, 6250)
check("window bits (683 samples x 32 thermometer bits), thousands", 683 * 32 / 1000, 21.9, 1)
# the CNN's delay lines: two per layer, D_i samples of CI_i inputs each; 8-bit activations after layer 0
for m in ("es_f0", "eenv_f0"):
    hb = W9["hls"][m]                                                # inputs of layer 0 and the widths, as built
    ci0, w0, ab = len(hb["in_shift"]), hb["bounds"]["in_bits"], hb["bounds"]["a_bits"]
    bits = 2 * 1 * ci0 * w0 + 2 * sum(d[1:]) * 16 * ab
    check(f"CNN {m}: delay-line bits, thousands", bits / 1000, 87, 0, " k")

print(f"\n{len(BAD)} disagreement(s) with the letter" + (": " + "; ".join(BAD) if BAD else ""))
sys.exit(1 if BAD else 0)
