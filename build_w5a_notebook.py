"""Builds paper2_w5a_rescore.ipynb (Week 5a: re-score the 24 Week 4 models under evaluation
v1.3 - a running average before the decision, healthy-vs-damaged as Paderborn's main task, and
a stability-aware operating point - with no training) from streamlut/.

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

MD_INTRO = """# StreamLUT — Week 5a: re-score the Week 4 models (no training)

**Before you start:** Week 4 must have finished. This notebook reads `MyDrive/streamlut/w3/` and `MyDrive/streamlut/w4/` (the models and run files).
- Choose Runtime → Change runtime type → **T4 GPU** → Save. Then Runtime → **Run all**.
- **Time:** about 1½ hours. Cell 7 prints an estimate after the first model.
- Every finished model is saved in Drive (`MyDrive/streamlut/w5a/`). If Colab disconnects, choose **Run all** again: finished models are skipped.
- The last cell disconnects the runtime.

**Why:** Week 4 showed three things.
1. Telling healthy from damaged bearings works on unseen bearings, but naming the fault type does not, for any model.
2. The decisions flicker, because the settings chosen on validation allow a decision to change at every sample.
3. Validation ties were broken in favour of flickering settings.

**What this notebook does,** for the same 24 trained models, with the same rules for every model (evaluation v1.3):
1. **Running average** of each class score before the decision, over the last 2^b samples: b = 0 (none), 8, 10 or 12, that is up to 256 ms. b is chosen on validation, together with the threshold θ and the hold k. On the FPGA it costs a few adders per class.
2. **Healthy vs damaged** is now Paderborn's main task (fault score = the higher of the two fault scores). The 3-class result is kept as the secondary result.
3. **Stable settings win near-ties:** among settings within 0.01 of the best validation F1, the one with the fewest false alarms per hour is chosen.

Each model is re-scored from its saved integer form. First, every Week 4 result is reproduced exactly as a check.

**At the end, send back `w5a/w5a_report.json`.**"""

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
for d in ('code/streamlut', 'w5a/runs'):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
import torch
if not torch.cuda.is_available():
    raise RuntimeError('No GPU in this session. Runtime -> Change runtime type -> T4 GPU -> Save, then Run all again.')
DEVICE = 'cuda'
REPORT = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'python': platform.python_version(),
          'torch': torch.__version__, 'torch_dwn': md.version('torch-dwn'), 'gpu': torch.cuda.get_device_name(0)}
print('GPU:', REPORT['gpu'], '| folder:', ROOT)"""

MD_CODE = """## Project code
The next cells write the package to `MyDrive/streamlut/code/streamlut/`.
- `models.py` gains `IntDWN`, which re-scores a saved integer model on the GPU.
- `pilot_np.py` gains evaluation v1.3 and the corrected shift-register cost: a tap at the end of a 32-step segment is free."""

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
V13 = dict(version='v1.3, 5 Dec 2026 (after the W4 results): running average before the commit rule; '
                   'healthy vs damaged as the main Paderborn task; near-ties go to the fewest false alarms',
           ema_bits=list(pilot_np.V13_EMA_BITS), tol=pilot_np.V13_TOL)
V13_HASH = protocol.protocol_hash(dict(P, v13_ema_bits=V13['ema_bits'], v13_tol=V13['tol']))
REPORT.update(protocol_pu=P, protocol_pu_hash=protocol.protocol_hash(P), v13=V13, v13_hash=V13_HASH,
              code_version=streamlut.__version__, lut_address_msb_first=MSB)
print('evaluation', V13['version'].split(',')[0], '| hash', V13_HASH)"""

MD_DATA = """## Week 3 data and Week 4 models
The streams are unchanged from Week 3. Every Week 4 run file and saved model must be present."""

C_LOAD = """# 5. Load the Week 3 streams and the Week 4 runs and models
W3, W4 = ROOT / 'w3', ROOT / 'w4'
w3rep = json.loads((W3 / 'w3_report.json').read_text())
assert w3rep['data_version'] == pu.DATA_VERSION, f"data {w3rep['data_version']} != {pu.DATA_VERSION}"
assert w3rep['protocol_pu_hash'] == protocol.protocol_hash(P), 'the Paderborn protocol changed since Week 3'
folds = {int(k): v for k, v in json.loads((W3 / 'pu_folds.json').read_text()).items()}
TAG = {"A'": 'Ap', 'A': 'A', 'C': 'C', 'E': 'E'}
RUN_ORDER = [("A'", 'S'), ("A'", 'M'), ('A', 'S'), ('A', 'M'), ('C', 'S'), ('C', 'M'), ('E', 'S'), ('E', 'M')]
w4rep = json.loads((W4 / 'w4_report.json').read_text())
HOP = int(w4rep['cfg']['hop'])
DATA, W4RUN = {}, {}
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
    for kind, size in RUN_ORDER:
        name = f'fold{f}_{TAG[kind]}-{size}'
        W4RUN[(f, kind, size)] = json.loads((W4 / f'runs/{name}.json').read_text())
        model_file = W4 / f"models/{name}{'.pt' if kind == 'E' else '_int.npz'}"
        assert model_file.exists(), f'missing {model_file}'
    print(f'fold {f}: {len(val)} validation and {len(test)} test episodes; 8 Week 4 models found')
REPORT['data_version'] = pu.DATA_VERSION"""

C_RESCORE = """# 6. One model: load -> scores -> reproduce Week 4 -> evaluation v1.3 (healthy vs damaged, then 3 classes)
GROUP = lambda rid: pu.parse_rid(rid)[0]


def load_model(f, kind, size):
    name = f'fold{f}_{TAG[kind]}-{size}'
    if kind == 'E':
        m = models.build('E', size, None, scale=DATA[f]['scale'], n_classes=3, sizes=pilot_np.SIZES_PU)
        m.load_state_dict(torch.load(W4 / f'models/{name}.pt', map_location=DEVICE, weights_only=True))
        return m, None, W4RUN[(f, kind, size)]['cost']
    ex = pilot_np.load_export(W4 / f'models/{name}_int.npz')
    layers = [dict(mapping=L['mapping'], delays=tuple(L['delays']), n_src=L['n_src'],
                   width=np.asarray(L['mapping']).shape[0]) for L in ex['layers']]
    return models.IntDWN(ex), (HOP if kind == 'A' else None), pilot_np.dwn_cost(layers)


def rescore_one(f, kind, size, n_val=None, n_test=None, save=True):
    t0 = time.time()
    d, w4 = DATA[f], W4RUN[(f, kind, size)]
    model, hop, cost = load_model(f, kind, size)
    sc = lambda e: (models.export_scores(model, e['x'], hop=hop, device=DEVICE) if kind != 'E'
                    else models.stream_scores(model, e['x'], device=DEVICE))
    vs, ts = [sc(e) for e in d['val'][:n_val]], [sc(e) for e in d['test'][:n_test]]
    t_score = time.time() - t0
    # check: Week 4's test result at Week 4's operating point, from the re-scored model
    op4 = w4['val_op']
    f1 = protocol.aggregate(protocol.evaluate(ts, d['test'][:n_test], op4['theta'], op4['k'], 3, P))['macro_f1']
    check = dict(w4_f1=w4['test']['macro_f1'], f1=f1, theta=op4['theta'], k=op4['k'],
                 same=bool(abs(f1 - w4['test']['macro_f1']) < (1e-3 if kind == 'E' else 1e-9)))
    binary = pilot_np.evaluate_run_v13([pilot_np.binary_scores(s) for s in vs], d['val_bin'][:n_val],
                                       [pilot_np.binary_scores(s) for s in ts], d['test_bin'][:n_test],
                                       P=P, n_classes=2, group_of=GROUP)
    three = pilot_np.evaluate_run_v13(vs, d['val'][:n_val], ts, d['test'][:n_test], P=P, n_classes=3, group_of=GROUP)
    out = dict(fold=f, model=kind, size=size, label=f'{kind}-{size}', cost=cost, w4_check=check,
               binary=binary, three=three, score_s=round(t_score, 1), total_s=round(time.time() - t0, 1),
               v13_hash=V13_HASH, code_version=streamlut.__version__)
    if save:
        (ROOT / f'w5a/runs/fold{f}_{TAG[kind]}-{size}.json').write_text(json.dumps(pilot_np.jsonable(out)))
    torch.cuda.empty_cache()
    return out


def line(r):
    b, t = r['binary'], r['three']
    c = r['cost']
    hw = f"LUT+SRL {c['lut_eq']:,}" if c.get('kind') == 'dwn' else f"{c.get('macs_per_sample', 0):,} MAC/sample"
    return (f"fold {r['fold']} | {r['label']:5s} | W4 check {'OK' if r['w4_check']['same'] else 'DIFFERENT'} | "
            f"healthy-vs-damaged F1 {b['test']['macro_f1']:.3f} (bal. acc {b['balanced_acc']:.3f}), "
            f"delay {1000 * b['test']['any_median_delay_s']:.0f} ms, missed {b['test']['any_miss_rate']:.2f}, "
            f"FA/h {b['test']['fa_per_h']:.0f}, b={b['val_op']['ema_bits']} | 3-class F1 {t['test']['macro_f1']:.3f} "
            f"(b={t['val_op']['ema_bits']}) | {hw} | {r['total_s']:.0f} s")"""

MD_RUNS = """## Re-scoring
One line per model. "W4 check OK" means the re-scored model gives exactly the Week 4 test result at Week 4's operating point. For the CNN, a tiny GPU rounding difference is allowed. If Colab disconnects, choose Run all again."""

C_MAIN = """# 7. All 24 models (finished ones are loaded from Drive and skipped)
RUNS, t_first = [], None
for f in sorted(DATA):
    for kind, size in RUN_ORDER:
        path = ROOT / f'w5a/runs/fold{f}_{TAG[kind]}-{size}.json'
        if path.exists():
            r = json.loads(path.read_text())
            if r.get('v13_hash') == V13_HASH and r.get('code_version') == streamlut.__version__:
                RUNS.append(r)
                print('saved:', line(r))
                continue
        t0 = time.time()
        r = rescore_one(f, kind, size)
        RUNS.append(r)
        print(line(r), flush=True)
        if t_first is None:
            t_first = time.time() - t0
            left = 24 - len(RUNS)
            print(f'   (about {t_first * left / 60:.0f} min left for the other {left} models)', flush=True)
assert all(r['w4_check']['same'] for r in RUNS), 'a re-scored model differs from Week 4: send the report'
print(f'{len(RUNS)} models done; every Week 4 result reproduced')"""

C_SUMMARY = """# 8. Summary: healthy vs damaged (main), 3 classes (secondary), per bearing, comparisons
import pandas as pd
LABELS = [f'{k}-{s}' for k, s in RUN_ORDER]
def task_runs(task):
    return [dict(fold=r['fold'], model=r['model'], size=r['size'], **r[task]) for r in RUNS]
def fmean(task, lab, get):
    v = [get(r[task], r) for r in RUNS if r['label'] == lab]
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else float('nan')
cols = {'F1': lambda t, r: t['test']['macro_f1'], 'bal. acc': lambda t, r: t['balanced_acc'],
        'F1 no avg/commit': lambda t, r: t['test_argmax']['macro_f1'], 'val F1': lambda t, r: t['val_op']['macro_f1'],
        'fault delay ms': lambda t, r: 1000 * t['test']['any_median_delay_s'],
        'fault missed': lambda t, r: t['test']['any_miss_rate'], 'FA/h': lambda t, r: t['test']['fa_per_h'],
        'avg b': lambda t, r: t['val_op']['ema_bits'], 'k': lambda t, r: t['val_op']['k'],
        'LUT+SRL': lambda t, r: r['cost'].get('lut_eq', float('nan')),
        'MAC/sample': lambda t, r: r['cost'].get('macs_per_sample', float('nan'))}
for task, title in (('binary', 'HEALTHY vs DAMAGED (main task), test, mean of 3 folds'),
                    ('three', '3 CLASSES (secondary), test, mean of 3 folds')):
    print(title)
    display(pd.DataFrame([{'model': lab, **{c: fmean(task, lab, g) for c, g in cols.items()}} for lab in LABELS])
            .set_index('model').round(3))
display(pd.DataFrame([{'model': r['label'], 'fold': r['fold'], 'F1': r['binary']['test']['macro_f1']} for r in RUNS])
        .pivot(index='model', columns='fold', values='F1').loc[LABELS].round(3))
CIS = {task: pilot_np.model_cis(task_runs(task), n_boot=P['n_boot']) for task in ('binary', 'three')}
print('Healthy vs damaged F1, mean of 3 folds, with a 95 % CI (fold-stratified bootstrap over the test fault bearings):')
for lab in LABELS:
    c = CIS['binary'][lab]
    print(f"  {lab}: {c['point']['macro_f1']:.3f} [{c['ci']['macro_f1'][0]:.3f}, {c['ci']['macro_f1'][1]:.3f}] | "
          f"fault delay {1000 * c['point']['any_median_delay_s']:.0f} ms")

print('\\nPer test bearing, healthy vs damaged: share of scored samples with the right decision')
rows = [{'fold': r['fold'], 'bearing': g, 'class': ('healthy' if v['true'] == 0 else 'damaged'), 'model': r['label'],
         'recall': v['recall']} for r in RUNS for g, v in r['binary']['test_diag']['groups'].items()]
BEARINGS = pd.DataFrame(rows).pivot_table(index=['fold', 'class', 'bearing'], columns='model', values='recall')
display(BEARINGS[LABELS].round(2))

PAIRS = [(("A'", 'S'), ('E', 'S')), (("A'", 'M'), ('E', 'M')), (("A'", 'S'), ('A', 'S')), (("A'", 'M'), ('A', 'M')),
         (('C', 'S'), ("A'", 'S')), (('C', 'M'), ("A'", 'M'))]
COMP = {task: [pilot_np.paired_compare(task_runs(task), a, b_, n_boot=P['n_boot']) for a, b_ in PAIRS]
        for task in ('binary', 'three')}
for task in ('binary', 'three'):
    print(f"\\nPaired comparisons, {'healthy vs damaged' if task == 'binary' else '3 classes'} test F1 (a minus b); "
          'pooled CI over the 3 folds; * = excludes 0')
    for c in COMP[task]:
        pl = c['pooled']
        print(f"  {c['a']} vs {c['b']}: {pl['point']['macro_f1']:+.3f} [{pl['ci']['macro_f1'][0]:+.3f}, "
              f"{pl['ci']['macro_f1'][1]:+.3f}]{' *' if c['pooled_ci_excludes_0'] else ''} | fault delay "
              f"{1000 * pl['point']['any_median_delay_s']:+.0f} ms | a higher in {c['folds_a_higher']}/3 folds")"""

C_PLOT = """# 9. Figures: detection delay vs false alarms (healthy vs damaged), and F1 vs hardware
import matplotlib.pyplot as plt
COL = {"A'": '#257de0', 'A': '#257de0', 'C': '#f47230', 'E': '#00b894'}   # A: A''s hue, hollow + dotted
MK, LS = {'S': 'o', 'M': 's'}, {'S': '--', 'M': '-'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
for ax, f in zip(axes, sorted(DATA)):
    for r in [r for r in RUNS if r['fold'] == f]:
        b = r['binary']
        cv = sorted((max(c['fa_per_h'], 1.0), max(1000 * c['any_median_delay_s'], 0.1)) for c in b['test_curve']
                    if c['any_median_delay_s'] == c['any_median_delay_s'])
        if not cv:
            continue
        hollow = r['model'] == 'A'
        ax.plot([c[0] for c in cv], [c[1] for c in cv], ':' if hollow else LS[r['size']], marker=MK[r['size']],
                ms=6 if hollow else 5, lw=1.5, color=COL[r['model']], mfc='white' if hollow else COL[r['model']],
                label=r['label'])
        t = b['test']
        if t['any_median_delay_s'] == t['any_median_delay_s']:
            ax.plot(max(t['fa_per_h'], 1.0), max(1000 * t['any_median_delay_s'], 0.1), MK[r['size']], ms=11,
                    mfc='none', mec=INK, mew=1.5)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_title(f'fold {f}', color=INK, loc='left', fontsize=10)
    ax.set_xlabel('false alarms per hour (test)', color=INK)
    style(ax)
axes[0].set_ylabel('median fault-detection delay (ms)', color=INK)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False, fontsize=8, labelcolor=INK)
fig.suptitle('Healthy vs damaged. Each line sweeps theta at the averaging length and k chosen on validation; '
             'the large black marker is the chosen operating point', color=INK2, fontsize=9, x=0.01, ha='left')
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig(ROOT / 'w5a/pu_delay_vs_fa_binary.png', dpi=150)
plt.show()

S = {lab: {c: fmean('binary', lab, g) for c, g in cols.items()} for lab in LABELS}
fig, ax = plt.subplots(figsize=(8.2, 4.3))
for kind in ("A'", 'A', 'C'):
    pts = [(S[f'{kind}-{s}']['LUT+SRL'], S[f'{kind}-{s}']['F1'], s) for s in ('S', 'M')]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COL[kind], lw=2, ls=':' if kind == 'A' else '-', zorder=2)
    for x, y, s in pts:
        ax.plot(x, y, MK[s], ms=9, color=COL[kind], mfc='white' if kind == 'A' else COL[kind],
                mec=COL[kind] if kind == 'A' else 'white', mew=2, zorder=3, label=f'{kind}-{s}')
        ax.annotate(f'{kind}-{s}', (x, y), xytext=(8, 6), textcoords='offset points', color=INK, fontsize=9)
for s in ('S', 'M'):
    ax.axhline(S[f'E-{s}']['F1'], color=COL['E'], lw=2, ls=LS[s], zorder=1,
               label=f"E-{s}: CNN, {S[f'E-{s}']['MAC/sample']:,.0f} MAC/sample")
ax.set_xlabel('LUT + SRL (corrected pilot estimate; A as if streamed)', color=INK)
ax.set_ylabel('healthy-vs-damaged F1 on test (mean of 3 folds)', color=INK)
ax.set_title('Paderborn, bearing-wise: detection accuracy vs hardware', color=INK, loc='left')
style(ax)
ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc='upper left', bbox_to_anchor=(1.01, 1.0))
plt.tight_layout()
plt.savefig(ROOT / 'w5a/pu_f1_vs_cost_binary.png', dpi=150)
plt.show()"""

C_REPORT = """# 10. Save the report and send it back
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), runs=RUNS, model_cis=CIS, comparisons=COMP,
              summary={task: [{'model': lab, **{c: fmean(task, lab, g) for c, g in cols.items()}} for lab in LABELS]
                       for task in ('binary', 'three')})
(ROOT / 'w5a/w5a_report.json').write_text(json.dumps(pilot_np.jsonable(REPORT)))
short = {'gpu': REPORT['gpu'], 'week4_reproduced': all(r['w4_check']['same'] for r in RUNS),
         'binary_f1': {lab: round(S[lab]['F1'], 3) for lab in LABELS},
         'binary_comparisons': [{'pair': f"{c['a']} vs {c['b']}", 'f1_diff': round(c['pooled']['point']['macro_f1'], 3),
                                 'pooled_ci': [round(v, 3) for v in c['pooled']['ci']['macro_f1']]} for c in COMP['binary']]}
print(json.dumps(pilot_np.jsonable(short), indent=1))
print('\\nSaved', ROOT / 'w5a/w5a_report.json', '- send this file back.')"""

C_DISCONNECT = """# 11. Disconnect this runtime so it stops using compute units (everything is saved in Drive)
from google.colab import runtime
runtime.unassign()"""

MD_NEXT = """## Next
Send `w5a/w5a_report.json`. Week 5b then trains the reviewer's three-way comparison under evaluation v1.3:
- tuned fixed delays;
- learned delays without a penalty;
- learned delays with the corrected memory penalty, with A′ choosing from all 683 past samples."""


def cells():
    out = [("markdown", MD_INTRO, ""), ("code", C_PIP, "colab"), ("code", C_SETUP, "colab"),
           ("markdown", MD_CODE, "")]
    for name in PACKAGE:
        body = (HERE / "streamlut" / name).read_text()
        out.append(("code", "%%writefile {CODE}/" + name + "\n" + body, f"write:{name}"))
    out += [("code", C_IMPORT, ""), ("markdown", MD_DATA, ""), ("code", C_LOAD, ""),
            ("code", C_RESCORE, ""), ("markdown", MD_RUNS, ""), ("code", C_MAIN, ""),
            ("code", C_SUMMARY, ""), ("code", C_PLOT, ""), ("code", C_REPORT, ""),
            ("code", C_DISCONNECT, "colab"), ("markdown", MD_NEXT, "")]
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_w5a_rescore.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
