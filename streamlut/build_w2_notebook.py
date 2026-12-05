"""Builds paper2_w2_pilot_g0.ipynb (Week 2: CWRU pilot -> gate G0) from the tested streamlut/ files.

Each cell is (kind, source, tag). Tags: 'colab' = needs Colab or Kaggle (replaced by a stand-in
in the local glue test), 'write:<file>' = %%writefile of a package file, '' = plain code.
"""
import json
import sys
from pathlib import Path

from build_notebook import to_ipynb

HERE = Path(__file__).resolve().parent
PACKAGE = ("__init__.py", "cwru.py", "streams.py", "protocol.py", "sanity.py", "pilot_np.py",
           "models.py")

MD_INTRO = """# StreamLUT — Week 2: CWRU pilot → gate G0

**Before you start:** Runtime → Change runtime type → **T4 GPU** → Save. Then Runtime → **Run all**.
This week needs a GPU (torch-dwn has no CPU kernel). Without one, cell 2 stops with a message.

**Time:** about 1–1.5 h on a T4. Cell 7b prints an estimate after a short smoke test. Keep this tab open.
Every finished run is saved in Drive (`MyDrive/streamlut/w2/`). If Colab disconnects, choose **Run all** again: finished runs are skipped.

What it does:
1. Installs torch-dwn, mounts Drive and checks the GPU.
2. Writes the project code to Drive: protocol **v1.2**, the pilot helpers and the three models.
3. Runs every self-test. The GPU checks cover pooling, causality, chunked streaming, the exported integer model (it must equal the torch model exactly) and the LUT address order.
4. Loads the Week 1 folds and streams and checks they are the frozen version.
5. Smoke test of every model for 20 steps, and a time estimate.
6. The pilot: 3 folds × {A′, C, E} × {S, M}.
   - Every model gets the same crops, the same number of steps and the same receptive field (683 samples = 57 ms).
   - θ and k are chosen on the validation streams with the frozen rule, and the test streams are scored once.
7. Summary table, G0 evidence, two figures and `w2/w2_report.json`. **Send that file back.**

**Protocol v1.2** (set before any model was scored) adds a secondary fault-vs-normal detection delay. It also fixes the operating-point fallback: v1.1 could pick a setting that never decides."""

C_PIP = """# 1. Install torch-dwn (it compiles its CUDA kernel, so this takes a few minutes)
!pip -q install torch-dwn
import importlib.metadata as md
print('torch-dwn', md.version('torch-dwn'))"""

C_SETUP = """# 2. Platform, folders and GPU
import os, sys, json, time, platform, shutil, glob
from pathlib import Path
if os.path.exists('/content'):                       # Google Colab: files in Google Drive
    from google.colab import drive
    drive.mount('/content/drive')
    ROOT, PLATFORM = Path('/content/drive/MyDrive/streamlut'), 'colab'
elif os.path.exists('/kaggle/input'):                # Kaggle: Week 1 files added as a dataset
    ROOT, PLATFORM = Path('/kaggle/working/streamlut'), 'kaggle'
    hits = glob.glob('/kaggle/input/**/folds.json', recursive=True)
    if not hits:
        raise FileNotFoundError('Add your Week 1 folder (w1) to this notebook as a Kaggle dataset.')
    if not (ROOT / 'w1').exists():
        shutil.copytree(Path(hits[0]).parent, ROOT / 'w1')
else:
    raise RuntimeError('Run this notebook on Google Colab (or Kaggle).')
CODE = str(ROOT / 'code/streamlut')
for d in ('code/streamlut', 'w2/runs', 'w2/models'):
    (ROOT / d).mkdir(parents=True, exist_ok=True)

import torch
GPU = torch.cuda.is_available()
if not GPU:
    raise RuntimeError('No GPU in this session. Runtime -> Change runtime type -> T4 GPU -> Save, '
                       'then Run all again. If Colab has no GPU free, try again later or use Kaggle.')
import torch_dwn as dwn
DEVICE = 'cuda'
REPORT = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'platform': PLATFORM,
          'python': platform.python_version(), 'torch': torch.__version__,
          'torch_dwn': md.version('torch-dwn'), 'gpu': torch.cuda.get_device_name(0)}
print('GPU:', REPORT['gpu'], '| folder:', ROOT)"""

MD_CODE = """## Project code
The next seven cells write the package to `MyDrive/streamlut/code/streamlut/`:
- protocol v1.2;
- `pilot_np.py`: everything that runs without a GPU (thermometer, wiring, crops, the integer reference model, the cost model, G0 evidence);
- `models.py`: A′, C and E in PyTorch."""

C_IMPORT = """# 4. Import the code and run every self-test (the GPU checks take about a minute)
sys.path.insert(0, str(ROOT / 'code'))
import importlib
import numpy as np
import streamlut
from streamlut import cwru, streams, protocol, sanity, pilot_np, models
for m in (streamlut, cwru, streams, protocol, sanity, pilot_np, models):
    importlib.reload(m)
protocol.self_test()
pilot_np.self_test()
MSB = models.self_check(DEVICE)
P = protocol.PROTOCOL
REPORT.update(protocol=P, protocol_hash=protocol.protocol_hash(), code_version=streamlut.__version__,
              lut_address_msb_first=MSB)
(ROOT / 'w2/protocol_v1_2.json').write_text(json.dumps(P, indent=1))"""

MD_DATA = """## Week 1 data
The folds, 12-bit codes and evaluation streams come from Week 1 unchanged. The next cell stops if the data version or any stream setting differs."""

C_LOAD = """# 5. Load the Week 1 data and check it is the frozen version
W1 = ROOT / 'w1'
w1rep = json.loads((W1 / 'w1_report.json').read_text())
assert w1rep['data_version'] == cwru.DATA_VERSION, f"data {w1rep['data_version']} != {cwru.DATA_VERSION}"
p_w1 = json.loads((W1 / 'protocol_v1.json').read_text())
changed = sorted(k for k in set(P) | set(p_w1) if k != 'version' and P.get(k) != p_w1.get(k))
assert not changed, f'settings differ from Week 1: {changed}'
folds = {int(k): v for k, v in json.loads((W1 / 'folds.json').read_text()).items()}
meta = {r['fid']: r for r in cwru.records()}
cls_idx = {c: i for i, c in enumerate(cwru.CLASSES)}
DATA = {}
for f in sorted(folds):
    z = np.load(W1 / f'fold{f}_codes.npz')
    codes = {int(k): z[k] for k in z.files}
    train = {}
    for i in folds[f]['train']:
        train.setdefault(cls_idx[meta[i]['cls']], []).append(codes[i])
    val = streams.load_streams(W1 / f'streams_fold{f}_val.npz')
    test = streams.load_streams(W1 / f'streams_fold{f}_test.npz')
    assert len(val) == P['episodes_val'] and len(test) == P['episodes_test']
    assert sorted(train) == list(range(len(cwru.CLASSES))), f'fold {f}: a class has no training file'
    DATA[f] = dict(train=train, val=val, test=test)
    mins = lambda eps: sum(len(e['x']) for e in eps) / P['fs'] / 60
    print(f'fold {f}: train files per class {[len(train[c]) for c in sorted(train)]} | '
          f'validation {len(val)} episodes ({mins(val):.1f} min) | test {len(test)} episodes ({mins(test):.1f} min)')
REPORT['w1_protocol_hash'] = w1rep.get('protocol_hash')
REPORT['data_version'] = cwru.DATA_VERSION"""

C_CONFIG = """# 6. Pilot settings: the same for every model (equal budget), fixed before the first run
TR = pilot_np.TRAIN
R = pilot_np.receptive_field()
CFG = dict(steps=TR['steps'], per_class=TR['per_class'], out_len=TR['out_len'], n_bits=TR['n_bits'],
           seed=TR['seed'], chunk=16384, milestones=list(TR['milestones']),
           lr={"A'": TR['lr_dwn'], 'C': TR['lr_dwn'], 'E': TR['lr_cnn']},
           runs=[("A'", 'S'), ("A'", 'M'), ('C', 'S'), ('C', 'M'), ('E', 'S'), ('E', 'M')],
           folds=sorted(DATA))
TAG = {"A'": 'Ap', 'C': 'C', 'E': 'E'}
for f in CFG['folds']:                 # front ends fitted on the training files only
    allc = np.concatenate([c for cs in DATA[f]['train'].values() for c in cs])
    DATA[f]['thr'] = pilot_np.thermometer_thresholds([allc], CFG['n_bits'])
    DATA[f]['scale'] = float(allc.astype(np.float64).std())
print(f'receptive field {R} samples = {1000 * R / P["fs"]:.1f} ms | crops of {R - 1 + CFG["out_len"]} samples | '
      f'{CFG["steps"]} steps x {4 * CFG["per_class"]} crops | 1 seed (pilot)')
for kind, size in CFG['runs']:
    print(f'  {kind}-{size}: {pilot_np.SIZES[kind][size]}')
REPORT['cfg'] = CFG"""

C_RUNONE = """# 7a. One run: train -> score validation and test streams -> operating point on validation -> test once
def run_one(f, kind, size, steps=None, n_val=None, n_test=None, P_eval=None, save=True):
    d = DATA[f]
    steps = steps or CFG['steps']
    val_eps, test_eps = d['val'][:n_val], d['test'][:n_test]
    sampler = pilot_np.CropSampler(d['train'], R - 1 + CFG['out_len'], CFG['per_class'], seed=1000 + f)
    model = models.build(kind, size, d['thr'], scale=d['scale'], seed=CFG['seed'])
    torch.cuda.reset_peak_memory_stats()
    curve, t_train = models.train_model(model, sampler, steps, CFG['lr'][kind], CFG['milestones'],
                                        device=DEVICE, seed=CFG['seed'], verbose=save)
    t0 = time.time()
    vs = [models.stream_scores(model, e['x'], CFG['chunk'], DEVICE) for e in val_eps]
    ts = [models.stream_scores(model, e['x'], CFG['chunk'], DEVICE) for e in test_eps]
    t_score = time.time() - t0
    n_samples = sum(len(e['x']) for e in val_eps + test_eps)
    res = pilot_np.evaluate_run(vs, val_eps, ts, test_eps, P=P_eval)
    out = dict(fold=f, model=kind, size=size, label=f'{kind}-{size}', seed=CFG['seed'], steps=steps,
               config=pilot_np.SIZES[kind][size], params=models.n_params(model),
               cost=models.model_cost(model), train_curve=curve, train_s=round(t_train, 1),
               score_s=round(t_score, 1), score_us_per_sample=1e6 * t_score / max(n_samples, 1),
               gpu_peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
               protocol_hash=protocol.protocol_hash(), data_version=cwru.DATA_VERSION,
               code_version=streamlut.__version__, **res)
    if save:
        name = f'fold{f}_{TAG[kind]}-{size}'
        if kind == 'E':
            torch.save(model.state_dict(), ROOT / f'w2/models/{name}.pt')
        else:
            pilot_np.save_export(ROOT / f'w2/models/{name}_int.npz', models.export_dwn(model, MSB))
        (ROOT / f'w2/runs/{name}.json').write_text(json.dumps(pilot_np.jsonable(out)))
    del model
    torch.cuda.empty_cache()
    return out


def line(r):
    t, c = r['test'], r['cost']
    hw = f"LUT+SRL {c['lut_eq']:,}" if c['kind'] == 'dwn' else f"{c['macs_per_sample']:,} MAC/sample"
    return (f"fold {r['fold']} | {r['label']:5s} | F1 {t['macro_f1']:.3f} (argmax {r['test_argmax']['macro_f1']:.3f}) | "
            f"fault delay {1000 * t['any_median_delay_s']:.0f} ms | class delay {1000 * t['median_delay_s']:.0f} ms | "
            f"class missed {t['miss_rate']:.2f} | FA/h {t['fa_per_h']:.1f} | {hw} | train {r['train_s']:.0f} s")"""

C_SMOKE = """# 7b. Smoke test: every model for 20 steps on fold 0 with 2 + 2 episodes (nothing is saved), then a time estimate
t_all, est = time.time(), 0.0
n_fold = {f: sum(len(e['x']) for e in DATA[f]['val'] + DATA[f]['test']) for f in CFG['folds']}
for kind, size in CFG['runs']:
    r = run_one(CFG['folds'][0], kind, size, steps=20, n_val=2, n_test=2, P_eval=dict(P, n_boot=50), save=False)
    per_step = r['train_s'] / 20
    est += sum(per_step * CFG['steps'] + 1e-6 * r['score_us_per_sample'] * n_fold[f] + 30 for f in CFG['folds'])
    print(f"smoke {r['label']:5s}: {1000 * per_step:5.0f} ms/step | scoring {r['score_us_per_sample']:.2f} us/sample | "
          f"GPU peak {r['gpu_peak_mb']:,.0f} MB")
print(f'smoke test PASS ({time.time() - t_all:.0f} s). The full pilot needs about {est / 60:.0f} min '
      '(runs already saved are skipped).')
REPORT['estimate_min'] = round(est / 60)"""

MD_PILOT = """## The pilot
Each line below is one finished run. "Fault delay" is how long after the onset the model first commits to *any* fault class and keeps a fault class for 0.5 s. "Class delay" is the same for the *correct* fault class. Both are medians over the test episodes. If Colab disconnects, choose Run all again."""

C_MAIN = """# 8. The pilot: every fold x model x size. Finished runs are saved and skipped on a re-run.
RUNS = []
for f in CFG['folds']:
    for kind, size in CFG['runs']:
        path = ROOT / f'w2/runs/fold{f}_{TAG[kind]}-{size}.json'
        if path.exists():
            r = json.loads(path.read_text())
            if r.get('protocol_hash') == protocol.protocol_hash() and r.get('steps') == CFG['steps']:
                RUNS.append(r)
                print('saved:', line(r))
                continue
            print(f'{path.name} was made with other settings: running it again')
        print(f'fold {f} | {kind}-{size}: training ...', flush=True)
        r = run_one(f, kind, size)
        RUNS.append(r)
        print(line(r), flush=True)
print(f'{len(RUNS)} runs done')"""

C_SUMMARY = """# 9. Summary (means over the 3 folds) and the evidence for gate G0
import pandas as pd
def fold_mean(kind, size, get):
    v = [get(r) for r in RUNS if r['model'] == kind and r['size'] == size]
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else float('nan')
cols = {'macro-F1': lambda r: r['test']['macro_f1'],
        'F1 argmax': lambda r: r['test_argmax']['macro_f1'],
        'fault delay ms': lambda r: 1000 * r['test']['any_median_delay_s'],
        'class delay ms': lambda r: 1000 * r['test']['median_delay_s'],
        'fault missed': lambda r: r['test']['any_miss_rate'],
        'class missed': lambda r: r['test']['miss_rate'],
        'FA/h': lambda r: r['test']['fa_per_h'],
        'ctrl FA': lambda r: r['test']['ctrl_false_alarms'],
        'LUT+SRL': lambda r: r['cost'].get('lut_eq', float('nan')),
        'SRL': lambda r: r['cost'].get('srl', float('nan')),
        'MAC/sample': lambda r: r['cost'].get('macs_per_sample', float('nan')),
        'train s': lambda r: r['train_s']}
SUMMARY = pd.DataFrame([{'model': f'{k}-{s}', **{c: fold_mean(k, s, g) for c, g in cols.items()}}
                        for k, s in CFG['runs']]).set_index('model')
display(SUMMARY.round(3))
display(pd.DataFrame([{'model': r['label'], 'fold': r['fold'], 'macro-F1': r['test']['macro_f1']} for r in RUNS])
        .pivot(index='model', columns='fold', values='macro-F1').round(3))

G0 = pilot_np.g0_evidence(RUNS, n_boot=P['n_boot'])
print("G0 criterion 1: C >= A' in macro-F1 at equal LUT+SRL")
for size, v in G0['criterion_1'].items():
    for r in v['per_fold']:
        ci = r['ci_C_minus_A_same_size'] or (float('nan'), float('nan'))
        print(f"  fold {r['fold']}: C-{size} F1 {r['f1_C']:.3f} at LUT+SRL {r['cost_C']:,.0f} | A' at that cost "
              f"{r['f1_A_at_cost_C']:.3f} ({r['how']}) | paired 95 % CI, C-{size} minus A'-{size}: [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    print(f"  C-{size}: mean difference {v['mean_diff']:+.3f} -> {'PASS' if v['auto_pass'] else 'FAIL'}")
c2 = G0['criterion_2']
if c2:
    print("G0 criterion 2: C reaches E's macro-F1 at an equal or shorter delay (or with clearly less hardware)")
    print(f"  C-{c2['best_C']}: F1 {c2['f1_C']:.3f}, fault delay {1000 * c2['any_delay_C']:.0f} ms, LUT+SRL {c2['lut_eq_C']:,.0f}")
    print(f"  E-{c2['best_E']}: F1 {c2['f1_E']:.3f}, fault delay {1000 * c2['any_delay_E']:.0f} ms, "
          f"{c2['macs_per_sample_E']:,.0f} MAC/sample")
    print(f"  F1 reached: {c2['f1_reached']} | delay not longer: {c2['delay_not_longer']} -> "
          f"{'PASS' if c2['auto_pass'] else 'CHECK'}")
print('Automatic summary:', 'G0 PASS' if G0['auto_pass'] else
      'G0 not passed automatically. Send the report: the decision is made by reading these numbers.')"""

C_PLOT = """# 10. Figures: macro-F1 vs hardware, and macro-F1 vs fault-detection delay on test
import matplotlib.pyplot as plt
COL = {"A'": '#257de0', 'C': '#f47230', 'E': '#00b894'}   # checked as colour-blind safe as a set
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

fig, ax = plt.subplots(figsize=(6.4, 4.2))
for kind in ("A'", 'C'):
    pts = [(SUMMARY.loc[f'{kind}-{s}', 'LUT+SRL'], SUMMARY.loc[f'{kind}-{s}', 'macro-F1'], s) for s in ('S', 'M')]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COL[kind], lw=2, zorder=2)
    for x, y, s in pts:
        ax.plot(x, y, MK[s], ms=9, color=COL[kind], mec='white', mew=2, zorder=3, label=f'{kind}-{s}')
        ax.annotate(f'{kind}-{s}', (x, y), xytext=(7, 5), textcoords='offset points', color=INK, fontsize=9)
for s in ('S', 'M'):
    lab = f'E-{s}'
    ax.axhline(SUMMARY.loc[lab, 'macro-F1'], color=COL['E'], lw=2, ls=LS[s], zorder=1,
               label=f"{lab}: CNN, {SUMMARY.loc[lab, 'MAC/sample']:,.0f} MAC/sample")
ax.set_xlabel('LUT + SRL (pilot cost estimate)', color=INK)
ax.set_ylabel('macro-F1 on test (mean of 3 folds)', color=INK)
ax.set_title('CWRU pilot: accuracy vs hardware', color=INK, loc='left')
style(ax)
ax.legend(frameon=False, fontsize=8, labelcolor=INK)
plt.tight_layout()
plt.savefig(ROOT / 'w2/pilot_f1_vs_cost.png', dpi=150)
plt.show()

fig, axes = plt.subplots(1, len(CFG['folds']), figsize=(13, 3.9), sharey=True)
axes = np.atleast_1d(axes)
for ax, f in zip(axes, CFG['folds']):
    for r in [r for r in RUNS if r['fold'] == f]:
        cv = sorted((1000 * c['any_median_delay_s'], c['macro_f1']) for c in r['test_curve']
                    if c['any_median_delay_s'] == c['any_median_delay_s'])
        if not cv:
            continue
        ax.plot([c[0] for c in cv], [c[1] for c in cv], LS[r['size']], marker=MK[r['size']], ms=5, lw=1.5,
                color=COL[r['model']], label=r['label'])
        t = r['test']
        if t['any_median_delay_s'] == t['any_median_delay_s']:
            ax.plot(1000 * t['any_median_delay_s'], t['macro_f1'], MK[r['size']], ms=11, mfc='none', mec=INK, mew=1.5)
    ax.set_title(f'fold {f}: test faults 0.{cwru.SIZES[f]:03d}"', color=INK, loc='left', fontsize=10)
    ax.set_xlabel('median fault-detection delay (ms)', color=INK)
    style(ax)
axes[0].set_ylabel('macro-F1 on test', color=INK)
axes[-1].legend(frameon=False, fontsize=8, labelcolor=INK)
fig.suptitle('Each line sweeps theta at the k chosen on validation; the open marker is the operating point chosen on validation',
             color=INK2, fontsize=9, x=0.01, ha='left')
plt.tight_layout()
plt.savefig(ROOT / 'w2/pilot_f1_vs_delay.png', dpi=150)
plt.show()"""

C_REPORT = """# 11. Save the report and send it back
keep = ('fold', 'model', 'size', 'label', 'params', 'cost', 'train_s', 'score_s', 'gpu_peak_mb', 'val_op', 'test',
        'test_ci', 'test_argmax', 'test_recall_per_class', 'test_confusion', 'test_curve')
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'),
              runs=[{**{k: r[k] for k in keep}, 'loss_first_last': [r['train_curve'][0], r['train_curve'][-1]]}
                    for r in RUNS],
              summary=SUMMARY.reset_index().to_dict('records'), g0=G0)
(ROOT / 'w2/w2_report.json').write_text(json.dumps(pilot_np.jsonable(REPORT), indent=1))
short = {'gpu': REPORT['gpu'], 'protocol_hash': REPORT['protocol_hash'], 'g0_auto_pass': G0['auto_pass'],
         'summary': SUMMARY[['macro-F1', 'fault delay ms', 'class missed', 'FA/h', 'LUT+SRL', 'MAC/sample']]
                    .round(3).reset_index().to_dict('records')}
print(json.dumps(pilot_np.jsonable(short), indent=1))
print('\\nSaved', ROOT / 'w2/w2_report.json', '- send this file back.')"""

MD_NEXT = """## Next
Send `w2/w2_report.json`. Week 3 makes the G0 decision from it.
- **If G0 passes:** the paper keeps hierarchical taps (C, then learned taps D) as the method.
- **If it fails:** the plan's fallback applies. The paper becomes "streamed weightless networks", with A′ as the method and deeper taps as an ablation.

Either way, Week 3 also starts the Paderborn data (bearing-wise folds and streams)."""


def cells():
    out = [("markdown", MD_INTRO, ""), ("code", C_PIP, "colab"), ("code", C_SETUP, "colab"),
           ("markdown", MD_CODE, "")]
    for name in PACKAGE:
        body = (HERE / "streamlut" / name).read_text()
        out.append(("code", "%%writefile {CODE}/" + name + "\n" + body, f"write:{name}"))
    out += [("code", C_IMPORT, ""), ("markdown", MD_DATA, ""), ("code", C_LOAD, ""),
            ("code", C_CONFIG, ""), ("code", C_RUNONE, ""), ("code", C_SMOKE, ""),
            ("markdown", MD_PILOT, ""), ("code", C_MAIN, ""), ("code", C_SUMMARY, ""),
            ("code", C_PLOT, ""), ("code", C_REPORT, ""), ("markdown", MD_NEXT, "")]
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_w2_pilot_g0.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
