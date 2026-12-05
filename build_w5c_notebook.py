"""Builds paper2_w5c_v14.ipynb (Week 5c: every Week 4 and Week 5b model re-scored under evaluation
v1.4 - one fixed decision stage for all models, no per-run tuning - with no training) from
streamlut/.

Each cell is (kind, source, tag). Tags: 'colab' = needs Colab (replaced by a stand-in in the
local glue test), 'write:<file>' = %%writefile of a package file, '' = plain code.
"""
import json
import sys
from pathlib import Path

from build_notebook import to_ipynb

HERE = Path(__file__).resolve().parent
PACKAGE = ("__init__.py", "cwru.py", "streams.py", "protocol.py", "sanity.py", "pilot_np.py",
           "models.py", "pu.py")

MD_INTRO = """# StreamLUT — Week 5c: every model under one fixed decision rule (no training)

**Before you start:** Week 5b must have finished. This notebook reads `w3/`, `w4/models/` and `w5b/models/` in `MyDrive/streamlut/`.
- Choose Runtime → Change runtime type → **T4 GPU** → Save. Then Runtime → **Run all**.
- **Time:** about 1 hour, for 57 model scorings. Every finished one is saved in Drive (`w5c/`); **Run all** skips it after a disconnect.
- The last cell disconnects the runtime.

**Why:** in Week 5a, the decision settings chosen separately for each fold flickered on the unseen test bearings. The cause: on the one validation bearing per class, many settings looked perfect. Fold 2's healthy validation bearing even looks damaged to every model.

**Evaluation v1.4:** one decision rule for every model and fold, with nothing tuned per run.
- The class at each sample is the highest score after a 256-ms running average of the class scores.
- It was chosen once, from all 24 Week 4 models' validation results (median validation F1 1.000, median 0 false alarms per hour). No test result was used.
- Also reported: the F1 with no decision stage at all (plain per-sample argmax).

**Models (each of the 3 folds):**
- **Week 4:** A′-S/M; A-S/M, once per window (as in Week 4) and per sample (Fd0-S/M); C-S/M; E-S/M.
- **Week 5b:** F36, F96, F192, Fd0.01 to Fd0.64, C′ (Cr) and D.

**Read from the results:** Week 5b's decision rule (learned vs tuned fixed delays), the main comparisons and the per-bearing table.

**At the end, send back `w5c/w5c_report.json`.**"""

C_PIP = """# 1. Install torch-dwn (it compiles its CUDA kernel, so this takes a few minutes)
!pip -q install torch-dwn
import importlib.metadata as md
print('torch-dwn', md.version('torch-dwn'))"""

C_SETUP = """# 2. Google Drive, folders and GPU
import os, sys, json, time, platform
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
ROOT = Path('/content/drive/MyDrive/streamlut')
CODE = str(ROOT / 'code/streamlut')
for d in ('code/streamlut', 'w5c/runs'):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
import torch
if not torch.cuda.is_available():
    raise RuntimeError('No GPU in this session. Runtime -> Change runtime type -> T4 GPU -> Save, then Run all again.')
DEVICE = 'cuda'
REPORT = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'python': platform.python_version(),
          'torch': torch.__version__, 'torch_dwn': md.version('torch-dwn'), 'gpu': torch.cuda.get_device_name(0)}
print('GPU:', REPORT['gpu'], '| folder:', ROOT)"""

MD_CODE = """## Project code
The next cells write the package to `MyDrive/streamlut/code/streamlut/`. `pilot_np.py` gains evaluation v1.4."""

C_IMPORT = """# 4. Import the code and run every self-test (the GPU checks take about a minute)
sys.path.insert(0, str(ROOT / 'code'))
import importlib
import numpy as np
import streamlut
from streamlut import cwru, streams, protocol, sanity, pilot_np, models, pu
for m in (streamlut, cwru, streams, protocol, sanity, pilot_np, models, pu):
    importlib.reload(m)
protocol.self_test()
pilot_np.self_test()
pu.self_test()
MSB = models.self_check(DEVICE)
P = pu.PROTOCOL
V14_HASH = protocol.protocol_hash(dict(P, v14=pilot_np.V14))
REPORT.update(protocol_pu=P, protocol_pu_hash=protocol.protocol_hash(P), v14=pilot_np.V14, v14_hash=V14_HASH,
              code_version=streamlut.__version__, lut_address_msb_first=MSB)
print('code', streamlut.__version__, '| evaluation v1.4', pilot_np.V14, '| hash', V14_HASH)"""

MD_DATA = """## Data and models
The Week 3 streams and every saved Week 4 and Week 5b model must be present."""

C_LOAD = """# 5. Load the Week 3 streams, and list every model to score
W3, W4, W5B = ROOT / 'w3', ROOT / 'w4', ROOT / 'w5b'
w3rep = json.loads((W3 / 'w3_report.json').read_text())
assert w3rep['data_version'] == pu.DATA_VERSION, f"data {w3rep['data_version']} != {pu.DATA_VERSION}"
assert w3rep['protocol_pu_hash'] == protocol.protocol_hash(P), 'the Paderborn protocol changed since Week 3'
folds = {int(k): v for k, v in json.loads((W3 / 'pu_folds.json').read_text()).items()}
HOP = int(json.loads((W4 / 'w4_report.json').read_text())['cfg']['hop'])
TAG = {"A'": 'Ap', 'A': 'A', 'C': 'C', 'E': 'E'}
# (label, source file stem, how it is scored); A is scored twice: once per window and per sample
MODELS = ([(f'{k}-{s}', f"w4:{TAG[k]}-{s}", 'stream') for k in ("A'", 'C') for s in 'SM']
          + [(f'A-{s}', f'w4:A-{s}', 'window') for s in 'SM'] + [(f'Fd0-{s}', f'w4:A-{s}', 'stream') for s in 'SM']
          + [(f'E-{s}', f'w4:E-{s}', 'cnn') for s in 'SM']
          + [(lab, f'w5b:{lab}', 'stream') for lab in [f'F{K}' for K in pilot_np.W5B_K]
             + [f'Fd{lam:g}' for lam in pilot_np.W5B_LAMBDA] + ['Cr', 'D']])
DATA = {}
for f in sorted(folds):
    z = np.load(W3 / f'pu_fold{f}_codes.npz')
    train = {}
    for s in sorted(z.files):                  # as in Week 4: only for the CNN's input scale
        b = pu.parse_stem(s)[1]
        if b in folds[f]['train']:
            train.setdefault(pu.CLS_IDX[pu.class_of(b)], []).append(z[s])
    allc = np.concatenate([c for cs in train.values() for c in cs])
    val = pu.load_streams(W3 / f'pu_streams_fold{f}_val.npz')
    test = pu.load_streams(W3 / f'pu_streams_fold{f}_test.npz')
    assert len(val) == P['episodes_val'] and len(test) == P['episodes_test']
    DATA[f] = dict(val=val, test=test, scale=float(allc.astype(np.float64).std()),
                   val_bin=[pilot_np.binary_episode(e) for e in val], test_bin=[pilot_np.binary_episode(e) for e in test])
    del allc, train
    missing = []
    for lab, src, how in MODELS:
        where, stem = src.split(':')
        fname = f"fold{f}_{stem}{'.pt' if how == 'cnn' else '_int.npz'}"
        if not ((W4 if where == 'w4' else W5B) / 'models' / fname).exists():
            missing.append(f'{where}/models/{fname}')
    assert not missing, f'missing models (has Week 5b finished?): {missing}'
    print(f'fold {f}: {len(val)} validation and {len(test)} test episodes; all {len(MODELS)} models found')
REPORT['data_version'] = pu.DATA_VERSION"""

C_SCORE = """# 6. One model: load -> scores -> evaluation v1.4 (healthy vs damaged, then 3 classes)
GROUP = lambda rid: pu.parse_rid(rid)[0]


def load(f, src, how):
    where, stem = src.split(':')
    folder = (W4 if where == 'w4' else W5B) / 'models'
    if how == 'cnn':
        size = stem.split('-')[1]
        m = models.build('E', size, None, scale=DATA[f]['scale'], n_classes=3, sizes=pilot_np.SIZES_PU)
        m.load_state_dict(torch.load(folder / f'fold{f}_{stem}.pt', map_location=DEVICE, weights_only=True))
        return m, None
    ex = pilot_np.load_export(folder / f'fold{f}_{stem}_int.npz')
    layers = [dict(mapping=L['mapping'], delays=tuple(L['delays']), n_src=L['n_src'],
                   width=np.asarray(L['mapping']).shape[0]) for L in ex['layers']]
    return models.IntDWN(ex), pilot_np.dwn_cost(layers)


def score_one(f, lab, src, how, n_val=None, n_test=None, save=True):
    t0 = time.time()
    d = DATA[f]
    m, cost = load(f, src, how)
    if how == 'cnn':
        cost = models.model_cost(m)
        sc = lambda e: models.stream_scores(m, e['x'], device=DEVICE)
    elif how == 'window':
        sc = lambda e: models.int_window_scores(m, e['x'], HOP, device=DEVICE)
    else:
        sc = lambda e: models.stream_scores(m, e['x'], device=DEVICE)
    vs, ts = [sc(e) for e in d['val'][:n_val]], [sc(e) for e in d['test'][:n_test]]
    t_score = time.time() - t0
    out = dict(fold=f, label=lab, source=src, scoring=how, cost=cost, score_s=round(t_score, 1),
               binary=pilot_np.evaluate_run_v14([pilot_np.binary_scores(s) for s in vs], d['val_bin'][:n_val],
                                                [pilot_np.binary_scores(s) for s in ts], d['test_bin'][:n_test],
                                                P=P, n_classes=2, group_of=GROUP),
               three=pilot_np.evaluate_run_v14(vs, d['val'][:n_val], ts, d['test'][:n_test], P=P, n_classes=3, group_of=GROUP),
               v14_hash=V14_HASH, code_version=streamlut.__version__)
    out['total_s'] = round(time.time() - t0, 1)
    if save:
        (ROOT / f"w5c/runs/fold{f}_{lab}.json").write_text(json.dumps(pilot_np.jsonable(out)))
    del m
    torch.cuda.empty_cache()
    return out


def line(r):
    b, c = r['binary'], r['cost']
    hw = f"LUT+SRL {c['lut_eq']:,}" if c.get('kind') == 'dwn' else f"{c.get('macs_per_sample', 0):,} MAC/sample"
    return (f"fold {r['fold']} | {r['label']:7s} | healthy-vs-damaged F1 {b['test']['macro_f1']:.3f} "
            f"(no decision stage {b['test_raw']['macro_f1']:.3f}) | delay {1000 * b['test']['any_median_delay_s']:.0f} ms | "
            f"missed {b['test']['any_miss_rate']:.2f} | FA/h {b['test']['fa_per_h']:.0f} | 3-class F1 {r['three']['test']['macro_f1']:.3f} | "
            f"{hw} | {r['total_s']:.0f} s")"""

MD_RUNS = """## Scoring
One line per model. If Colab disconnects, choose Run all again: finished models are skipped."""

C_MAIN = """# 7. All models x 3 folds (finished ones are loaded from Drive and skipped)
RUNS, t_first = [], None
total = len(MODELS) * len(DATA)
for f in sorted(DATA):
    for lab, src, how in MODELS:
        path = ROOT / f'w5c/runs/fold{f}_{lab}.json'
        if path.exists():
            r = json.loads(path.read_text())
            if r.get('v14_hash') == V14_HASH and r.get('code_version') == streamlut.__version__:
                RUNS.append(r)
                print('saved:', line(r))
                continue
        t0 = time.time()
        r = score_one(f, lab, src, how)
        RUNS.append(r)
        print(line(r), flush=True)
        if t_first is None:
            t_first = time.time() - t0
            print(f'   (about {t_first * (total - len(RUNS)) / 60:.0f} min left)', flush=True)
print(f'{len(RUNS)} model scorings done')"""

C_SUMMARY = """# 8. Summary, Week 5b's decision rule, the main comparisons and the per-bearing table
import pandas as pd
LABELS = [lab for lab, _, _ in MODELS]
by = {(r['fold'], r['label']): r for r in RUNS}
FOLDS = sorted(DATA)
def fmean(lab, get):
    v = [get(by[(f, lab)]) for f in FOLDS]
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else float('nan')
cols = {'F1': lambda r: r['binary']['test']['macro_f1'], 'bal. acc': lambda r: r['binary']['balanced_acc'],
        'F1 no stage': lambda r: r['binary']['test_raw']['macro_f1'], 'val F1': lambda r: r['binary']['val']['macro_f1'],
        'fault delay ms': lambda r: 1000 * r['binary']['test']['any_median_delay_s'],
        'fault missed': lambda r: r['binary']['test']['any_miss_rate'], 'FA/h': lambda r: r['binary']['test']['fa_per_h'],
        '3-class F1': lambda r: r['three']['test']['macro_f1'], '3-class no stage': lambda r: r['three']['test_raw']['macro_f1'],
        'LUT+SRL': lambda r: r['cost'].get('lut_eq', float('nan')), 'MAC/sample': lambda r: r['cost'].get('macs_per_sample', float('nan'))}
SUMMARY = pd.DataFrame([{'model': lab, **{c: fmean(lab, g) for c, g in cols.items()}} for lab in LABELS]).set_index('model')
print('Healthy vs damaged (main task), test, mean of 3 folds; decision stage = argmax of the 256-ms running average')
display(SUMMARY.round(3))
display(pd.DataFrame([{'model': r['label'], 'fold': r['fold'], 'F1': r['binary']['test']['macro_f1']} for r in RUNS])
        .pivot(index='model', columns='fold', values='F1').loc[LABELS].round(3))

def as_run(r, name, raw=False, task='binary'):
    t = r[task]
    out = dict(fold=r['fold'], model=name, size='S', test=t['test_raw' if raw else 'test'],
               episode_stats=t['episode_stats_raw' if raw else 'episode_stats'], clusters=t['clusters'])
    return out
def compare(a_of_f, b_of_f, name_a, name_b, task='binary'):
    out = {}
    for raw in (False, True):
        runs = []
        for f in FOLDS:
            runs += [as_run(by[(f, a_of_f(f))], name_a, raw, task), as_run(by[(f, b_of_f(f))], name_b, raw, task)]
        out['no_stage' if raw else 'v14'] = pilot_np.paired_compare(runs, (name_a, 'S'), (name_b, 'S'), n_boot=P['n_boot'])
    return out
def show(c, title):
    for key in ('v14', 'no_stage'):
        pl = c[key]['pooled']
        print(f"  {title:28s} [{'v1.4' if key == 'v14' else 'no stage'}]: {pl['point']['macro_f1']:+.3f} "
              f"[{pl['ci']['macro_f1'][0]:+.3f}, {pl['ci']['macro_f1'][1]:+.3f}]{' *' if c[key]['pooled_ci_excludes_0'] else ''} | "
              + '; '.join(f"f{x['fold']} {x['diff']['macro_f1']:+.3f}" for x in c[key]['per_fold']))

# Week 5b's pre-registered rule, read under v1.4: tuned fixed (best validation F1 among F36/F96/F192)
# vs the learned-with-cost model nearest in LUT+SRL
KS, LAMS = [f'F{K}' for K in pilot_np.W5B_K], [f'Fd{lam:g}' for lam in pilot_np.W5B_LAMBDA]
choice = {}
for f in FOLDS:
    kbest = max(KS, key=lambda lab: by[(f, lab)]['binary']['val']['macro_f1'])
    ck = by[(f, kbest)]['cost']['lut_eq']
    lbest = min(LAMS, key=lambda lab: abs(np.log(by[(f, lab)]['cost']['lut_eq'] / ck)))
    choice[f] = (kbest, lbest)
    print(f"fold {f}: tuned fixed = {kbest} (LUT+SRL {ck:,}) vs learned with cost {lbest} (LUT+SRL {by[(f, lbest)]['cost']['lut_eq']:,})")
DECISION = compare(lambda f: choice[f][1], lambda f: choice[f][0], 'learned', 'fixed')
lo, hi = DECISION['v14']['pooled']['ci']['macro_f1']
verdict = 'learned delays win' if lo > 0 else ('fixed delays win' if hi < 0 else 'no difference shown')
print('W5b DECISION (learned with cost minus tuned fixed, healthy-vs-damaged F1):')
show(DECISION, 'learned vs tuned fixed')
print('  ->', verdict)

print('\\nOther comparisons (a minus b; pooled 95 % CI over the 3 folds; * = excludes 0):')
PAIRS = [('C-S', 'E-S'), ('C-M', 'E-M'), ('C-S', "A'-S"), ('C-M', "A'-M"), ('C-S', 'A-S'), ("A'-S", 'E-S'), ("A'-S", 'A-S'),
         ('Fd0-S', 'A-S'), ('D', 'C-S'), ('Cr', 'C-S'), ('Fd0-S', 'C-S')]
COMP = {}
for a, b_ in PAIRS:
    COMP[f'{a} vs {b_}'] = compare(lambda f, a=a: a, lambda f, b_=b_: b_, a, b_)
    show(COMP[f'{a} vs {b_}'], f'{a} vs {b_}')

print('\\nPer test bearing, healthy vs damaged: share of scored samples with the right decision (v1.4)')
rows = [{'fold': r['fold'], 'bearing': g, 'class': ('healthy' if v['true'] == 0 else 'damaged'), 'model': r['label'],
         'recall': v['recall']} for r in RUNS for g, v in r['binary']['test_diag']['groups'].items()]
BEARINGS = pd.DataFrame(rows).pivot_table(index=['fold', 'class', 'bearing'], columns='model', values='recall')
display(BEARINGS[LABELS].round(2))"""

C_PLOT = """# 9. Figures: F1 vs hardware, and the effect of the running average
import matplotlib.pyplot as plt
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelcolor=INK)
fig, ax = plt.subplots(figsize=(8.6, 4.6))
groups = [("flat, learned delays (lambda 0 ... 0.64)", ['Fd0-S'] + LAMS, BLUE, '-o', True),
          ('flat, fixed delays (K 36 / 96 / 192)', KS, BLUE, ':s', False),
          ("A' (36 delays, Week 4)", ["A'-S", "A'-M"], BLUE, '--^', True),
          ('C (fixed dilated taps)', ['C-S', 'C-M'], ORANGE, '-D', True)]
for name, labs, col, style_, filled in groups:
    xs = [SUMMARY.loc[l, 'LUT+SRL'] for l in labs]
    ys = [SUMMARY.loc[l, 'F1'] for l in labs]
    ax.plot(xs, ys, style_, color=col, lw=2, ms=8, mfc=col if filled else 'white', mec='white' if filled else col, mew=1.5, label=name, zorder=3)
    for x, y, l in zip(xs, ys, labs):
        ax.annotate(l, (x, y), xytext=(6, 5), textcoords='offset points', color=INK, fontsize=8)
for lab, mk in (('Cr', 'v'), ('D', 'P')):
    x, y = SUMMARY.loc[lab, 'LUT+SRL'], SUMMARY.loc[lab, 'F1']
    ax.plot(x, y, mk, color=ORANGE, ms=9, mfc='white', mew=2, zorder=3, label={'Cr': "C' (random taps)", 'D': 'D (learned taps per layer)'}[lab])
    ax.annotate(lab, (x, y), xytext=(6, 5), textcoords='offset points', color=INK, fontsize=8)
for s, ls in (('S', '--'), ('M', '-')):
    ax.axhline(SUMMARY.loc[f'E-{s}', 'F1'], color=AQUA, lw=2, ls=ls, zorder=1,
               label=f"E-{s}: CNN, {SUMMARY.loc[f'E-{s}', 'MAC/sample']:,.0f} MAC/sample")
ax.set_xscale('log')
ax.set_xlabel('LUT + SRL (corrected pilot estimate; streamed)', color=INK)
ax.set_ylabel('healthy-vs-damaged F1 on test (mean of 3 folds)', color=INK)
ax.set_title('Paderborn, bearing-wise, one fixed decision rule (v1.4)', color=INK, loc='left')
style(ax)
ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc='upper left', bbox_to_anchor=(1.01, 1.0))
plt.tight_layout()
plt.savefig(ROOT / 'w5c/pu_f1_vs_cost_v14.png', dpi=150)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, key, ylab in ((axes[0], 'macro_f1', 'healthy-vs-damaged F1'), (axes[1], 'fa_per_h', 'false alarms per hour')):
    for lab, col, ls in (('C-S', ORANGE, '-'), ("A'-S", BLUE, '--'), ('Fd0-S', BLUE, '-'), ('E-M', AQUA, '-')):
        bits = [c['ema_bits'] for c in by[(FOLDS[0], lab)]['binary']['curve_bits']]
        vals = [np.mean([by[(f, lab)]['binary']['curve_bits'][i][key] for f in FOLDS]) for i in range(len(bits))]
        ax.plot([1000 * (2 ** b) / P['fs'] if b else 0.0625 for b in bits], [max(v, 1.0) if key == 'fa_per_h' else v for v in vals],
                ls, marker='o', color=col, lw=2, label=lab)
    ax.set_xscale('log')
    if key == 'fa_per_h':
        ax.set_yscale('log')
    ax.set_xlabel('running-average length (ms; leftmost = none)', color=INK)
    ax.set_ylabel(ylab, color=INK)
    style(ax)
axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
fig.suptitle('Effect of the running average (test, mean of 3 folds, argmax at every sample)', color=INK2, fontsize=9, x=0.01, ha='left')
plt.tight_layout()
plt.savefig(ROOT / 'w5c/pu_running_average.png', dpi=150)
plt.show()"""

C_REPORT = """# 10. Save the report and send it back
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), runs=RUNS, summary=SUMMARY.reset_index().to_dict('records'),
              w5b_decision=dict(choice={str(f): v for f, v in choice.items()}, verdict=verdict, result=DECISION),
              comparisons=COMP)
(ROOT / 'w5c/w5c_report.json').write_text(json.dumps(pilot_np.jsonable(REPORT)))
short = {'gpu': REPORT['gpu'], 'w5b_verdict': verdict,
         'summary': SUMMARY[['F1', 'F1 no stage', 'fault delay ms', 'FA/h', '3-class F1', 'LUT+SRL', 'MAC/sample']]
                    .round(3).reset_index().to_dict('records')}
print(json.dumps(pilot_np.jsonable(short), indent=1))
print('\\nSaved', ROOT / 'w5c/w5c_report.json', '- send this file back.')"""

C_DISCONNECT = """# 11. Disconnect this runtime so it stops using compute units (everything is saved in Drive)
from google.colab import runtime
runtime.unassign()"""

MD_NEXT = """## Next
Send `w5c/w5c_report.json`. It fixes:
- the method's form for the paper;
- the main table on Paderborn;
- the decision rule that Week 6 (ECG, AFDB) uses unchanged."""


def cells():
    out = [("markdown", MD_INTRO, ""), ("code", C_PIP, "colab"), ("code", C_SETUP, "colab"),
           ("markdown", MD_CODE, "")]
    for name in PACKAGE:
        body = (HERE / "streamlut" / name).read_text()
        out.append(("code", "%%writefile {CODE}/" + name + "\n" + body, f"write:{name}"))
    out += [("code", C_IMPORT, ""), ("markdown", MD_DATA, ""), ("code", C_LOAD, ""),
            ("code", C_SCORE, ""), ("markdown", MD_RUNS, ""), ("code", C_MAIN, ""),
            ("code", C_SUMMARY, ""), ("code", C_PLOT, ""), ("code", C_REPORT, ""),
            ("code", C_DISCONNECT, "colab"), ("markdown", MD_NEXT, "")]
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_w5c_v14.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
