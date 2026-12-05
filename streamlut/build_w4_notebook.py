"""Builds paper2_w4_paderborn_train.ipynb (Week 4: Paderborn training of A' (the method),
A (windowed DWN), C (deeper taps, ablation) and E (causal CNN); gate G0b) from streamlut/.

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

MD_INTRO = """# StreamLUT — Week 4: Paderborn training → gate G0b

**Before you start:**
- Week 3 must have finished: this notebook reads `MyDrive/streamlut/w3/`.
- Choose Runtime → Change runtime type → **T4 GPU** → Save. Then Runtime → **Run all**.

**Time:** about 3–4 hours on a T4 for the 24 runs (about 5–6 compute units). Cell 7b prints an estimate after a short smoke test.
- Keep the laptop awake, plugged in and with this tab open.
- Every finished run is saved in Drive (`MyDrive/streamlut/w4/`). If Colab disconnects, choose **Run all** again: finished runs are skipped.
- The last cell disconnects the runtime, so no compute units are wasted if you are asleep.

**Models** (decided after gate G0; see `paper2-g0-decision.md`). Each has a receptive field of 683 samples (43 ms at 16 kHz), sizes S and M, 3 bearing-wise folds:
- **A′ (the method):** the streamed weightless network with learned input taps. One decision per sample.
- **A (windowed DWN, standard practice):** every sample of a buffered 683-sample window is a candidate input. One decision every 341 samples (21 ms), held in between.
- **C (ablation):** taps at every layer (fixed dilations).
- **E:** a causal dilated CNN.

**Equal budget:** the same class-balanced crops, **4,000 steps** for every model, 1 seed. θ and k are chosen on the validation streams; the test streams are scored once.

**At the end:**
- Gate G0b checks two things:
  1. the best model is clearly below 99 % macro-F1, so the test is not saturated;
  2. control splices cause no artefacts: no extra short-lived false alarms right after a splice.
- Paired comparisons (with 95 % CIs pooled over the 3 folds): A′ vs E, A′ vs A, and C vs A′.
- A table of how each test bearing is classified, for every model.
- **Send back `w4/w4_report.json`.**"""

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
for d in ('code/streamlut', 'w4/runs', 'w4/models'):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
import torch
if not torch.cuda.is_available():
    raise RuntimeError('No GPU in this session. Runtime -> Change runtime type -> T4 GPU -> Save, then Run all again.')
import torch_dwn as dwn
DEVICE = 'cuda'
REPORT = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'python': platform.python_version(),
          'torch': torch.__version__, 'torch_dwn': md.version('torch-dwn'),
          'gpu': torch.cuda.get_device_name(0)}
print('GPU:', REPORT['gpu'], '| folder:', ROOT)"""

MD_CODE = """## Project code
The next cells write the package to `MyDrive/streamlut/code/streamlut/`. `models.py` gains the windowed baseline A and 3-class models; `pilot_np.py` gains the Paderborn sizes, the paired comparisons and the G0b check."""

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
REPORT.update(protocol_pu=P, protocol_pu_hash=protocol.protocol_hash(P), code_version=streamlut.__version__,
              lut_address_msb_first=MSB)"""

MD_DATA = """## Week 3 data
Bearing-wise folds, 12-bit codes and evaluation streams, unchanged from Week 3. The next cell stops if the data version or protocol differs."""

C_LOAD = """# 5. Load the Week 3 data and check it is the frozen version
W3 = ROOT / 'w3'
w3rep = json.loads((W3 / 'w3_report.json').read_text())
assert w3rep['data_version'] == pu.DATA_VERSION, f"data {w3rep['data_version']} != {pu.DATA_VERSION}"
assert w3rep['protocol_pu_hash'] == protocol.protocol_hash(P), 'the Paderborn protocol changed since Week 3'
folds = {int(k): v for k, v in json.loads((W3 / 'pu_folds.json').read_text()).items()}
DATA = {}
for f in sorted(folds):
    z = np.load(W3 / f'pu_fold{f}_codes.npz')
    train = {}
    for s in sorted(z.files):                  # stems like N15_M07_F10_K003_1
        b = pu.parse_stem(s)[1]
        if b in folds[f]['train']:
            train.setdefault(pu.CLS_IDX[pu.class_of(b)], []).append(z[s])
    val = pu.load_streams(W3 / f'pu_streams_fold{f}_val.npz')
    test = pu.load_streams(W3 / f'pu_streams_fold{f}_test.npz')
    assert len(val) == P['episodes_val'] and len(test) == P['episodes_test']
    assert sorted(train) == [0, 1, 2], f'fold {f}: a class has no training data'
    DATA[f] = dict(train=train, val=val, test=test)
    mins = lambda eps: sum(len(e['x']) for e in eps) / P['fs'] / 60
    print(f"fold {f}: training measurements per class (H, IR, OR) {[len(train[c]) for c in (0, 1, 2)]} | "
          f"validation {len(val)} episodes ({mins(val):.1f} min) | test {len(test)} episodes ({mins(test):.1f} min)")
REPORT['data_version'] = pu.DATA_VERSION"""

C_CONFIG = """# 6. Settings: the same for every model (equal budget), fixed before the first run
TR = pilot_np.TRAIN_PU
R = pilot_np.receptive_field()
CFG = dict(steps=TR['steps'], per_class=TR['per_class'], out_len=TR['out_len'], n_bits=TR['n_bits'],
           seed=TR['seed'], chunk=16384, milestones=list(TR['milestones']), hop=TR['hop'],
           n_classes=TR['n_classes'], win_per_crop=4,
           lr={"A'": TR['lr_dwn'], 'A': TR['lr_dwn'], 'C': TR['lr_dwn'], 'E': TR['lr_cnn']},
           runs=[("A'", 'S'), ("A'", 'M'), ('A', 'S'), ('A', 'M'), ('C', 'S'), ('C', 'M'), ('E', 'S'), ('E', 'M')],
           folds=sorted(DATA))
TAG = {"A'": 'Ap', 'A': 'A', 'C': 'C', 'E': 'E'}
for f in CFG['folds']:                 # front ends fitted on the training bearings only
    allc = np.concatenate([c for cs in DATA[f]['train'].values() for c in cs])
    DATA[f]['thr'] = pilot_np.thermometer_thresholds([allc], CFG['n_bits'])
    DATA[f]['scale'] = float(allc.astype(np.float64).std())
    del allc
print(f"receptive field {R} samples = {1000 * R / P['fs']:.1f} ms | A decides every {CFG['hop']} samples "
      f"({1000 * CFG['hop'] / P['fs']:.1f} ms) | {CFG['steps']} steps x {3 * CFG['per_class']} crops | 1 seed")
for kind, size in CFG['runs']:
    print(f'  {kind}-{size}: {pilot_np.SIZES_PU[kind][size]}')
REPORT['cfg'] = CFG"""

C_RUNONE = """# 7a. One run: train -> score validation and test streams -> operating point on validation -> test once
def crop_len(kind):
    return R + (CFG['win_per_crop'] - 1) * CFG['hop'] if kind == 'A' else R - 1 + CFG['out_len']


def run_one(f, kind, size, steps=None, n_val=None, n_test=None, P_eval=None, save=True):
    d = DATA[f]
    steps = steps or CFG['steps']
    val_eps, test_eps = d['val'][:n_val], d['test'][:n_test]
    sampler = pilot_np.CropSampler(d['train'], crop_len(kind), CFG['per_class'], seed=1000 + f)
    model = models.build(kind, size, d['thr'], scale=d['scale'], seed=CFG['seed'], n_classes=CFG['n_classes'],
                         sizes=pilot_np.SIZES_PU, hop=CFG['hop'])
    torch.cuda.reset_peak_memory_stats()
    curve, t_train = models.train_model(model, sampler, steps, CFG['lr'][kind], CFG['milestones'],
                                        device=DEVICE, seed=CFG['seed'], verbose=save)
    t0 = time.time()
    vs = [models.stream_scores(model, e['x'], CFG['chunk'], DEVICE) for e in val_eps]
    ts = [models.stream_scores(model, e['x'], CFG['chunk'], DEVICE) for e in test_eps]
    t_score = time.time() - t0
    n_samples = sum(len(e['x']) for e in val_eps + test_eps)
    res = pilot_np.evaluate_run(vs, val_eps, ts, test_eps, P=P_eval or P, n_classes=CFG['n_classes'],
                                group_of=lambda rid: pu.parse_rid(rid)[0])
    out = dict(fold=f, model=kind, size=size, label=f'{kind}-{size}', seed=CFG['seed'], steps=steps,
               config=pilot_np.SIZES_PU[kind][size], params=models.n_params(model),
               cost=models.model_cost(model), train_curve=curve, train_s=round(t_train, 1),
               score_s=round(t_score, 1), score_us_per_sample=1e6 * t_score / max(n_samples, 1),
               gpu_peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
               protocol_hash=protocol.protocol_hash(P), data_version=pu.DATA_VERSION,
               code_version=streamlut.__version__, **res)
    if kind == 'A':
        out['hop'] = CFG['hop']
    if save:
        name = f'fold{f}_{TAG[kind]}-{size}'
        if kind == 'E':
            torch.save(model.state_dict(), ROOT / f'w4/models/{name}.pt')
        else:
            pilot_np.save_export(ROOT / f'w4/models/{name}_int.npz', models.export_dwn(model, MSB))
        (ROOT / f'w4/runs/{name}.json').write_text(json.dumps(pilot_np.jsonable(out)))
    del model
    torch.cuda.empty_cache()
    return out


def line(r):
    t, c = r['test'], r['cost']
    hw = f"LUT+SRL {c['lut_eq']:,}" if c['kind'] == 'dwn' else f"{c['macs_per_sample']:,} MAC/sample"
    return (f"fold {r['fold']} | {r['label']:5s} | F1 {t['macro_f1']:.3f} (argmax {r['test_argmax']['macro_f1']:.3f}) | "
            f"fault delay {1000 * t['any_median_delay_s']:.0f} ms | class delay {1000 * t['median_delay_s']:.0f} ms | "
            f"class missed {t['miss_rate']:.2f} | ctrl FA {t['ctrl_false_alarms']} | {hw} | "
            f"loss {r['train_curve'][-1][1]:.3f} | train {r['train_s']:.0f} s")"""

C_SMOKE = """# 7b. Smoke test: every model for 20 steps on fold 0 with 2 + 2 episodes (nothing is saved), then a time estimate
t_all, est = time.time(), 0.0
n_fold = {f: sum(len(e['x']) for e in DATA[f]['val'] + DATA[f]['test']) for f in CFG['folds']}
for kind, size in CFG['runs']:
    r = run_one(CFG['folds'][0], kind, size, steps=20, n_val=2, n_test=2, P_eval=dict(P, n_boot=50), save=False)
    per_step = r['train_s'] / 20
    est += sum(per_step * CFG['steps'] + 1e-6 * r['score_us_per_sample'] * n_fold[f] + 30 for f in CFG['folds'])
    print(f"smoke {r['label']:5s}: {1000 * per_step:5.0f} ms/step | scoring {r['score_us_per_sample']:.2f} us/sample | "
          f"GPU peak {r['gpu_peak_mb']:,.0f} MB")
print(f'smoke test PASS ({time.time() - t_all:.0f} s). All runs need about {est / 60:.0f} min '
      '(runs already saved are skipped).')
REPORT['estimate_min'] = round(est / 60)"""

MD_PILOT = """## The runs
Each line is one finished run. "Fault delay" is how long after the onset a model first commits to *any* fault class and keeps a fault class for 0.5 s. "Class delay" is the same for the *correct* fault class. "ctrl FA" counts false alarms at the control splices. If Colab disconnects, choose Run all again."""

C_MAIN = """# 8. All folds x models x sizes. Finished runs are saved and skipped on a re-run.
RUNS = []
for f in CFG['folds']:
    for kind, size in CFG['runs']:
        path = ROOT / f'w4/runs/fold{f}_{TAG[kind]}-{size}.json'
        if path.exists():
            r = json.loads(path.read_text())
            if (r.get('protocol_hash') == protocol.protocol_hash(P) and r.get('steps') == CFG['steps']
                    and 'test_diag' in r):
                RUNS.append(r)
                print('saved:', line(r))
                continue
            print(f'{path.name} was made with other settings: running it again')
        print(f'fold {f} | {kind}-{size}: training ...', flush=True)
        r = run_one(f, kind, size)
        RUNS.append(r)
        print(line(r), flush=True)
print(f'{len(RUNS)} runs done')"""

C_SUMMARY = """# 9. Summary (means over the 3 folds), per-bearing decisions, gate G0b and the paired comparisons
import pandas as pd
def fold_mean(kind, size, get):
    v = [get(r) for r in RUNS if r['model'] == kind and r['size'] == size]
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else float('nan')
cols = {'macro-F1': lambda r: r['test']['macro_f1'],
        'F1 argmax': lambda r: r['test_argmax']['macro_f1'],
        'val F1': lambda r: r['val_op']['macro_f1'],
        'fault delay ms': lambda r: 1000 * r['test']['any_median_delay_s'],
        'class delay ms': lambda r: 1000 * r['test']['median_delay_s'],
        'fault missed': lambda r: r['test']['any_miss_rate'],
        'class missed': lambda r: r['test']['miss_rate'],
        'FA/h': lambda r: r['test']['fa_per_h'],
        'ctrl FA': lambda r: r['test']['ctrl_false_alarms'],
        'LUT+SRL': lambda r: r['cost'].get('lut_eq', float('nan')),
        'MAC/sample': lambda r: r['cost'].get('macs_per_sample', float('nan')),
        'final loss': lambda r: r['train_curve'][-1][1],
        'train s': lambda r: r['train_s']}
SUMMARY = pd.DataFrame([{'model': f'{k}-{s}', **{c: fold_mean(k, s, g) for c, g in cols.items()}}
                        for k, s in CFG['runs']]).set_index('model')
display(SUMMARY.round(3))
display(pd.DataFrame([{'model': r['label'], 'fold': r['fold'], 'macro-F1': r['test']['macro_f1']} for r in RUNS])
        .pivot(index='model', columns='fold', values='macro-F1').round(3))
CIS = pilot_np.model_cis(RUNS, n_boot=P['n_boot'])
print('Test macro-F1, mean of 3 folds, with a 95 % CI (fold-stratified bootstrap over the test fault bearings):')
for k, s in CFG['runs']:
    c = CIS[f'{k}-{s}']
    print(f"  {k}-{s}: {c['point']['macro_f1']:.3f} [{c['ci']['macro_f1'][0]:.3f}, {c['ci']['macro_f1'][1]:.3f}]")
print('Recall per class on test (mean over folds): H, IR, OR')
for k, s in CFG['runs']:
    rec = np.mean([r['test_recall_per_class'] for r in RUNS if r['model'] == k and r['size'] == s], axis=0)
    print(f'  {k}-{s}: {np.round(rec, 3).tolist()}')

print('\\nPer test bearing: share of its scored samples committed to its true class (operating point)')
rows = [{'fold': r['fold'], 'bearing': g, 'class': pu.CLASSES[v['true']], 'model': r['label'], 'recall': v['recall']}
        for r in RUNS for g, v in r['test_diag']['groups'].items()]
BEARINGS = pd.DataFrame(rows).pivot_table(index=['fold', 'class', 'bearing'], columns='model', values='recall')
display(BEARINGS[[f'{k}-{s}' for k, s in CFG['runs']]].round(2))

G0B = pilot_np.g0b_evidence(RUNS, P=P)
b = G0B['best']
print(f"\\nG0b (1) saturation: best model {b['model']}-{b['size']}, test macro-F1 {b['f1']:.3f} -> "
      f"{'not saturated' if G0B['not_saturated'] else 'SATURATED (>= 0.99)'}")
print(f"G0b (2) splice artefacts: transient wrong decisions (left within 0.5 s) in the 2 s after a control splice, "
      f"beyond the model's own rate elsewhere; limit {G0B['excess_limit']:.2f} per splice for {', '.join(G0B['checked'])}")
for row in G0B['per_model']:
    print(f"  {row['model']}-{row['size']}: transient {row['transient_per_splice']:.3f} per splice "
          f"(expected {row['transient_expected_per_splice']:.3f}, excess {row['excess_transient_per_splice']:+.3f}) | "
          f"persistent after a splice joining 2 bearings {row['persistent_per_across_splice']:.3f}, "
          f"joining 2 measurements of 1 bearing {row['persistent_per_within_splice']:.3f} | "
          f"validation (1 bearing) {row['val_alarms_per_splice']:.3f} | protocol ctrl FA {row['ctrl_fa_per_splice']:.3f}")
print('G0b automatic summary:', 'PASS' if G0B['auto_pass'] else 'CHECK (send the report; the decision is taken on the numbers)')

PAIRS = [(("A'", 'S'), ('E', 'S')), (("A'", 'M'), ('E', 'M')), (("A'", 'S'), ('A', 'S')), (("A'", 'M'), ('A', 'M')),
         (('C', 'S'), ("A'", 'S')), (('C', 'M'), ("A'", 'M'))]
COMP = [pilot_np.paired_compare(RUNS, a, b_, n_boot=P['n_boot']) for a, b_ in PAIRS]
print('\\nPaired comparisons, test macro-F1 (a minus b). Pooled = mean of the 3 folds with a fold-stratified paired '
      'bootstrap CI (primary); per fold: paired CI over that fold\\'s 3-4 fault bearings')
for c in COMP:
    pl = c['pooled']
    folds_txt = '; '.join(f"f{r['fold']} {r['diff']['macro_f1']:+.3f} [{r['ci']['macro_f1'][0]:+.3f}, {r['ci']['macro_f1'][1]:+.3f}]"
                          for r in c['per_fold'])
    print(f"  {c['a']} vs {c['b']}: {pl['point']['macro_f1']:+.3f} [{pl['ci']['macro_f1'][0]:+.3f}, {pl['ci']['macro_f1'][1]:+.3f}]"
          f"{' *' if c['pooled_ci_excludes_0'] else ''} | fault delay {1000 * pl['point']['any_median_delay_s']:+.0f} ms | "
          f"a higher in {c['folds_a_higher']}/3 folds | {folds_txt}")
print('  * = the pooled CI excludes 0')"""

C_PLOT = """# 10. Figures: macro-F1 vs hardware, and macro-F1 vs fault-detection delay on test
import matplotlib.pyplot as plt
# 3 validated hues (blue, orange, aqua). A (windowed) is the same network family as A' (streamed): it keeps
# A''s hue and is told apart by hollow markers, a dotted line and a direct label
COL = {"A'": '#257de0', 'A': '#257de0', 'C': '#f47230', 'E': '#00b894'}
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

fig, ax = plt.subplots(figsize=(8.2, 4.3))
for kind in ("A'", 'A', 'C'):
    pts = [(SUMMARY.loc[f'{kind}-{s}', 'LUT+SRL'], SUMMARY.loc[f'{kind}-{s}', 'macro-F1'], s) for s in ('S', 'M')]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COL[kind], lw=2, ls=':' if kind == 'A' else '-', zorder=2)
    for x, y, s in pts:
        ax.plot(x, y, MK[s], ms=9, color=COL[kind], mfc='white' if kind == 'A' else COL[kind], mec=COL[kind] if kind == 'A' else 'white',
                mew=2, zorder=3, label=f'{kind}-{s}')
        ax.annotate(f'{kind}-{s}', (x, y), xytext=(8, 6), textcoords='offset points', color=INK, fontsize=9)
for s in ('S', 'M'):
    lab = f'E-{s}'
    ax.axhline(SUMMARY.loc[lab, 'macro-F1'], color=COL['E'], lw=2, ls=LS[s], zorder=1,
               label=f"{lab}: CNN, {SUMMARY.loc[lab, 'MAC/sample']:,.0f} MAC/sample")
ax.set_xlabel('LUT + SRL (pilot cost estimate; A as if streamed)', color=INK)
ax.set_ylabel('macro-F1 on test (mean of 3 folds)', color=INK)
ax.set_title('Paderborn, bearing-wise: accuracy vs hardware', color=INK, loc='left')
style(ax)
ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc='upper left', bbox_to_anchor=(1.01, 1.0))
plt.tight_layout()
plt.savefig(ROOT / 'w4/pu_f1_vs_cost.png', dpi=150)
plt.show()

fig, axes = plt.subplots(1, len(CFG['folds']), figsize=(13, 3.9), sharey=True)
axes = np.atleast_1d(axes)
for ax, f in zip(axes, CFG['folds']):
    for r in [r for r in RUNS if r['fold'] == f]:
        cv = sorted((1000 * c['any_median_delay_s'], c['macro_f1']) for c in r['test_curve']
                    if c['any_median_delay_s'] == c['any_median_delay_s'])
        if not cv:
            continue
        hollow = r['model'] == 'A'
        ax.plot([c[0] for c in cv], [c[1] for c in cv], ':' if hollow else LS[r['size']], marker=MK[r['size']],
                ms=6 if hollow else 5, lw=1.5, color=COL[r['model']], mfc='white' if hollow else COL[r['model']],
                label=r['label'])
        t = r['test']
        if t['any_median_delay_s'] == t['any_median_delay_s']:
            ax.plot(1000 * t['any_median_delay_s'], t['macro_f1'], MK[r['size']], ms=11, mfc='none', mec=INK, mew=1.5)
    ax.set_title(f'fold {f}', color=INK, loc='left', fontsize=10)
    ax.set_xlabel('median fault-detection delay (ms)', color=INK)
    style(ax)
axes[0].set_ylabel('macro-F1 on test', color=INK)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False, fontsize=8, labelcolor=INK)
fig.suptitle('Each line sweeps theta at the k chosen on validation; the large black marker is the operating point '
             'chosen on validation', color=INK2, fontsize=9, x=0.01, ha='left')
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig(ROOT / 'w4/pu_f1_vs_delay.png', dpi=150)
plt.show()"""

C_REPORT = """# 11. Save the report and send it back
keep = ('fold', 'model', 'size', 'label', 'steps', 'config', 'params', 'cost', 'train_s', 'score_s',
        'score_us_per_sample', 'gpu_peak_mb', 'val_op', 'test', 'test_ci', 'test_argmax', 'test_recall_per_class',
        'test_confusion', 'test_curve', 'episode_stats', 'clusters', 'test_diag', 'val_diag')
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'),
              runs=[{**{k: r.get(k) for k in keep}, 'loss_curve': r['train_curve']} for r in RUNS],
              summary=SUMMARY.reset_index().to_dict('records'), model_cis=CIS, g0b=G0B, comparisons=COMP)
(ROOT / 'w4/w4_report.json').write_text(json.dumps(pilot_np.jsonable(REPORT), indent=1))
short = {'gpu': REPORT['gpu'], 'g0b_auto_pass': G0B['auto_pass'],
         'summary': SUMMARY[['macro-F1', 'val F1', 'fault delay ms', 'class missed', 'ctrl FA', 'LUT+SRL', 'MAC/sample']]
                    .round(3).reset_index().to_dict('records'),
         'comparisons': [{'pair': f"{c['a']} vs {c['b']}", 'f1_diff': round(c['pooled']['point']['macro_f1'], 3),
                          'pooled_ci': [round(v, 3) for v in c['pooled']['ci']['macro_f1']]} for c in COMP]}
print(json.dumps(pilot_np.jsonable(short), indent=1))
print('\\nSaved', ROOT / 'w4/w4_report.json', '- send this file back.')"""

C_DISCONNECT = """# 12. Disconnect this runtime so it stops using compute units (everything is saved in Drive)
from google.colab import runtime
runtime.unassign()"""

MD_NEXT = """## Next
Send `w4/w4_report.json`. Week 5 adds the learned taps at every layer (D) with the SRL-aware distinct-tap penalty, the fixed random taps (C′) and the λ sweep: the ablation that decides whether deeper taps are a secondary finding."""


def cells():
    out = [("markdown", MD_INTRO, ""), ("code", C_PIP, "colab"), ("code", C_SETUP, "colab"),
           ("markdown", MD_CODE, "")]
    for name in PACKAGE:
        body = (HERE / "streamlut" / name).read_text()
        out.append(("code", "%%writefile {CODE}/" + name + "\n" + body, f"write:{name}"))
    out += [("code", C_IMPORT, ""), ("markdown", MD_DATA, ""), ("code", C_LOAD, ""),
            ("code", C_CONFIG, ""), ("code", C_RUNONE, ""), ("code", C_SMOKE, ""),
            ("markdown", MD_PILOT, ""), ("code", C_MAIN, ""), ("code", C_SUMMARY, ""),
            ("code", C_PLOT, ""), ("code", C_REPORT, ""), ("code", C_DISCONNECT, "colab"),
            ("markdown", MD_NEXT, "")]
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_w4_paderborn_train.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
