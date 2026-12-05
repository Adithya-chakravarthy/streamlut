"""Builds paper2_w5b_taps.ipynb (Week 5b: the three-way tap comparison on Paderborn under
evaluation v1.3 - tuned fixed delays vs learned delays without a penalty vs learned delays with
the corrected SRL-cost penalty - plus the deeper-tap ablation D and C') from streamlut/.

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

MD_INTRO = """# StreamLUT — Week 5b: which past samples should a streamed LUT network read?

**Before you start:** Weeks 3 and 4 must have finished. This notebook reads `MyDrive/streamlut/w3/` and two Week 4 models per fold from `w4/models/`. Week 5a can run before or after; they don't depend on each other.
- Choose Runtime → Change runtime type → **T4 GPU** → Save. Then Runtime → **Run all**.
- **Time:** about 4 hours. Cell 7b prints an estimate after a smoke test. You can stop and continue another day: every finished run is saved in Drive (`MyDrive/streamlut/w5b/`), and **Run all** skips it.
- The last cell disconnects the runtime.

**The question (from the outside review):** with the same flat network as A′, do learned input delays beat tuned fixed delays at the same hardware cost? Every model is size S, 3 bearing-wise folds, 4,000 steps, scored per sample and evaluated with v1.3 (healthy vs damaged is the main task).

1. **Fixed delays, tuned:** the network may only read 36, 96 or 192 fixed delays (36 is the Week 4 A′ set). For each fold, the best K on validation is the tuned choice.
2. **Learned delays, no penalty:** every one of the last 683 samples is a candidate. This is exactly the Week 4 A model, re-scored here per sample instead of once per window.
3. **Learned delays with the corrected memory cost:** the same candidates, plus a push away from taps that cost shift registers. Shared taps, shared chains and taps at the end of a 32-step register cost nothing. Four strengths, λ = 0.01, 0.04, 0.16 and 0.64.

**Deeper-tap ablation:** C (fixed dilated taps; Week 4 model, re-scored), C′ (fixed random taps) and D (9 learnable candidate delays at every layer).

**Decision rule, fixed now:** per fold, the learned-with-cost model nearest in LUT+SRL to the tuned fixed model is compared with it. Learned delays win only if the pooled 95 % CI of the F1 difference is above 0.

**At the end, send back `w5b/w5b_report.json`.**"""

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
for d in ('code/streamlut', 'w5b/runs', 'w5b/models'):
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
- `models.py` gains the flat model over a delay subset (F), D, C′ and `TapDecay` (the memory-cost push).
- `pilot_np.py` gains the candidate-delay sets and the per-tap marginal SRL costs."""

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
V13_HASH = protocol.protocol_hash(dict(P, v13_ema_bits=list(pilot_np.V13_EMA_BITS), v13_tol=pilot_np.V13_TOL))
REPORT.update(protocol_pu=P, protocol_pu_hash=protocol.protocol_hash(P), v13_hash=V13_HASH,
              code_version=streamlut.__version__, lut_address_msb_first=MSB)
print('code', streamlut.__version__, '| evaluation v1.3 hash', V13_HASH)"""

MD_DATA = """## Week 3 data
The folds, 12-bit codes and streams are unchanged. Training uses each fold's training bearings only."""

C_LOAD = """# 5. Load the Week 3 data (as in Week 4) and check the Week 4 reference models
W3, W4 = ROOT / 'w3', ROOT / 'w4'
w3rep = json.loads((W3 / 'w3_report.json').read_text())
assert w3rep['data_version'] == pu.DATA_VERSION, f"data {w3rep['data_version']} != {pu.DATA_VERSION}"
assert w3rep['protocol_pu_hash'] == protocol.protocol_hash(P), 'the Paderborn protocol changed since Week 3'
folds = {int(k): v for k, v in json.loads((W3 / 'pu_folds.json').read_text()).items()}
DATA = {}
for f in sorted(folds):
    z = np.load(W3 / f'pu_fold{f}_codes.npz')
    train = {}
    for s in sorted(z.files):
        b = pu.parse_stem(s)[1]
        if b in folds[f]['train']:
            train.setdefault(pu.CLS_IDX[pu.class_of(b)], []).append(z[s])
    val = pu.load_streams(W3 / f'pu_streams_fold{f}_val.npz')
    test = pu.load_streams(W3 / f'pu_streams_fold{f}_test.npz')
    assert len(val) == P['episodes_val'] and len(test) == P['episodes_test']
    allc = np.concatenate([c for cs in train.values() for c in cs])
    DATA[f] = dict(train=train, val=val, test=test, thr=pilot_np.thermometer_thresholds([allc], 32),
                   val_bin=[pilot_np.binary_episode(e) for e in val], test_bin=[pilot_np.binary_episode(e) for e in test])
    del allc
    for name in ('A-S', 'C-S'):
        assert (W4 / f'models/fold{f}_{name}_int.npz').exists(), f'missing Week 4 model fold{f}_{name}'
    print(f"fold {f}: training measurements (H, IR, OR) {[len(train[c]) for c in (0, 1, 2)]} | "
          f"{len(val)} validation and {len(test)} test episodes")
REPORT['data_version'] = pu.DATA_VERSION"""

C_CONFIG = """# 6. The runs, fixed before the first one (size S, 4,000 steps, the same crops for every model)
TR = pilot_np.TRAIN_PU
R = pilot_np.receptive_field()
CFG = dict(steps=TR['steps'], per_class=TR['per_class'], out_len=TR['out_len'], seed=TR['seed'], hop=TR['hop'],
           win_per_crop=4, lr=TR['lr_dwn'], milestones=list(TR['milestones']), decay_every=50,
           decay_start=0.1, chunk=16384, folds=sorted(DATA))
DELAYS = {36: pilot_np.delays_a(R), 96: pilot_np.log_delays(96, R), 192: pilot_np.log_delays(192, R),
          683: tuple(range(R))}
RUNS_CFG = ([dict(label=f'F{K}', kind='F', K=K, lam=0.0) for K in pilot_np.W5B_K]
            + [dict(label='Fd0', kind='W4', w4='A-S', K=683, lam=0.0)]
            + [dict(label=f'Fd{lam:g}', kind='F', K=683, lam=lam) for lam in pilot_np.W5B_LAMBDA]
            + [dict(label='C', kind='W4', w4='C-S'), dict(label='Cr', kind='Cr'), dict(label='D', kind='D')])
for rc in RUNS_CFG:
    what = {'F': f"flat, {rc.get('K')} candidate delays, lambda {rc.get('lam')}", 'W4': f"Week 4 model {rc.get('w4')}, re-scored per sample",
            'Cr': "C' (fixed random taps)", 'D': 'D (9 learnable delays per layer)'}[rc['kind']]
    print(f"  {rc['label']:7s} {what}")
print(f'{len(RUNS_CFG)} runs x {len(CFG["folds"])} folds; the dense candidate set has {len(DELAYS[683]) * 32:,} inputs per LUT input')
REPORT['cfg'] = dict(CFG, runs=RUNS_CFG, delays={str(k): list(v) for k, v in DELAYS.items()})"""

C_RUNONE = """# 7a. One run: train (or load a Week 4 model) -> integer model -> scores per sample -> v1.3 (healthy vs damaged)
GROUP = lambda rid: pu.parse_rid(rid)[0]


def crop_len(kind, model_R):
    return R + (CFG['win_per_crop'] - 1) * CFG['hop'] if kind == 'F' else model_R - 1 + CFG['out_len']


def run_one(f, rc, steps=None, n_val=None, n_test=None, save=True):
    d = DATA[f]
    t0 = time.time()
    curve, decay_log, t_train = [], [], 0.0
    if rc['kind'] == 'W4':
        ex = pilot_np.load_export(W4 / f"models/fold{f}_{rc['w4']}_int.npz")
    else:
        steps = steps or CFG['steps']
        kw = dict(delays=DELAYS[rc['K']]) if rc['kind'] == 'F' else {}
        model = models.build(rc['kind'], 'S', d['thr'], seed=CFG['seed'], n_classes=3, sizes=pilot_np.SIZES_PU,
                             hop=CFG['hop'], **kw)
        dec = models.TapDecay(model, rc.get('lam', 0.0), every=CFG['decay_every'], start=int(CFG['decay_start'] * steps))
        sampler = pilot_np.CropSampler(d['train'], crop_len(rc['kind'], model.R), CFG['per_class'], seed=1000 + f)
        curve, t_train = models.train_model(model, sampler, steps, CFG['lr'], CFG['milestones'], device=DEVICE,
                                            seed=CFG['seed'], verbose=save, after_step=dec)
        decay_log = dec.log
        ex = models.export_dwn(model, MSB)
        del model
    layers = [dict(mapping=L['mapping'], delays=tuple(L['delays']), n_src=L['n_src'],
                   width=np.asarray(L['mapping']).shape[0]) for L in ex['layers']]
    cost = pilot_np.dwn_cost(layers)
    im = models.IntDWN(ex)
    t1 = time.time()
    vs = [models.stream_scores(im, e['x'], chunk=CFG['chunk'], device=DEVICE) for e in d['val'][:n_val]]
    ts = [models.stream_scores(im, e['x'], chunk=CFG['chunk'], device=DEVICE) for e in d['test'][:n_test]]
    t_score = time.time() - t1
    binary = pilot_np.evaluate_run_v13([pilot_np.binary_scores(s) for s in vs], d['val_bin'][:n_val],
                                       [pilot_np.binary_scores(s) for s in ts], d['test_bin'][:n_test],
                                       P=P, n_classes=2, group_of=GROUP)
    out = dict(fold=f, label=rc['label'], kind=rc['kind'], K=rc.get('K'), lam=rc.get('lam'), steps=steps,
               cost=cost, R=int(ex['R']), train_curve=curve, decay_log=decay_log, train_s=round(t_train, 1),
               score_s=round(t_score, 1), total_s=round(time.time() - t0, 1), binary=binary,
               v13_hash=V13_HASH, code_version=streamlut.__version__)
    if save:
        if rc['kind'] != 'W4':
            pilot_np.save_export(ROOT / f"w5b/models/fold{f}_{rc['label']}_int.npz", ex)
        (ROOT / f"w5b/runs/fold{f}_{rc['label']}.json").write_text(json.dumps(pilot_np.jsonable(out)))
    torch.cuda.empty_cache()
    return out


def line(r):
    b, c = r['binary'], r['cost']
    loss = f" | loss {r['train_curve'][-1][1]:.3f}" if r['train_curve'] else ''
    return (f"fold {r['fold']} | {r['label']:6s} | healthy-vs-damaged F1 {b['test']['macro_f1']:.3f} "
            f"(val {b['val_op']['macro_f1']:.3f}) | delay {1000 * b['test']['any_median_delay_s']:.0f} ms | "
            f"FA/h {b['test']['fa_per_h']:.0f} | LUT+SRL {c['lut_eq']:,} ({c['n_taps']:,} taps){loss} | {r['total_s']:.0f} s")"""

C_SMOKE = """# 7b. Smoke test: each new kind for 20 steps on fold 0 with 2 + 2 episodes (nothing saved), then a time estimate
t_all, est = time.time(), 0.0
n_fold = {f: sum(len(e['x']) for e in DATA[f]['val'] + DATA[f]['test']) for f in CFG['folds']}
seen = {}
for rc in RUNS_CFG:
    key = (rc['kind'], rc.get('K'), rc.get('lam', 0) > 0)
    if key not in seen:
        r = run_one(CFG['folds'][0], rc, steps=20, n_val=2, n_test=2, save=False)
        n_smoke = sum(len(e['x']) for e in DATA[CFG['folds'][0]]['val'][:2] + DATA[CFG['folds'][0]]['test'][:2])
        seen[key] = (r['train_s'] / 20, r['score_s'] / max(n_smoke, 1))
        print(f"smoke {rc['label']:6s}: {1000 * seen[key][0]:5.0f} ms/step | scoring {1e6 * seen[key][1]:.2f} us/sample")
    per_step, per_sample = seen[key]
    steps = 0 if rc['kind'] == 'W4' else CFG['steps']
    est += sum(per_step * steps + per_sample * n_fold[f] + 90 for f in CFG['folds'])
print(f'smoke test PASS ({time.time() - t_all:.0f} s). All runs need about {est / 60:.0f} min (finished runs are skipped).')
REPORT['estimate_min'] = round(est / 60)"""

MD_RUNS = """## The runs
One line per finished run. Every model is scored per sample and evaluated with v1.3 (healthy vs damaged). If Colab disconnects, or if you stop it, choose Run all again: finished runs are skipped."""

C_MAIN = """# 8. All runs (fold by fold); finished runs are loaded from Drive and skipped
RUNS = []
for f in CFG['folds']:
    for rc in RUNS_CFG:
        path = ROOT / f"w5b/runs/fold{f}_{rc['label']}.json"
        if path.exists():
            r = json.loads(path.read_text())
            if r.get('v13_hash') == V13_HASH and r.get('code_version') == streamlut.__version__:
                RUNS.append(r)
                print('saved:', line(r))
                continue
        print(f"fold {f} | {rc['label']}: {'training' if rc['kind'] != 'W4' else 'loading'} ...", flush=True)
        r = run_one(f, rc)
        RUNS.append(r)
        print(line(r), flush=True)
print(f'{len(RUNS)} runs done')"""

C_SUMMARY = """# 9. Summary, the decision rule, the other comparisons and the figure
import pandas as pd
LABELS = [rc['label'] for rc in RUNS_CFG]
by = {(r['fold'], r['label']): r for r in RUNS}
def fmean(lab, get):
    v = [get(by[(f, lab)]) for f in CFG['folds']]
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else float('nan')
cols = {'F1': lambda r: r['binary']['test']['macro_f1'], 'bal. acc': lambda r: r['binary']['balanced_acc'],
        'val F1': lambda r: r['binary']['val_op']['macro_f1'],
        'fault delay ms': lambda r: 1000 * r['binary']['test']['any_median_delay_s'],
        'fault missed': lambda r: r['binary']['test']['any_miss_rate'], 'FA/h': lambda r: r['binary']['test']['fa_per_h'],
        'LUT+SRL': lambda r: r['cost']['lut_eq'], 'SRL': lambda r: r['cost']['srl'], 'taps': lambda r: r['cost']['n_taps'],
        'final loss': lambda r: r['train_curve'][-1][1] if r['train_curve'] else float('nan'),
        'train min': lambda r: r['train_s'] / 60}
SUMMARY = pd.DataFrame([{'run': lab, **{c: fmean(lab, g) for c, g in cols.items()}} for lab in LABELS]).set_index('run')
print('Healthy vs damaged, test, mean of 3 folds')
display(SUMMARY.round(3))
display(pd.DataFrame([{'run': r['label'], 'fold': r['fold'], 'F1': r['binary']['test']['macro_f1']} for r in RUNS])
        .pivot(index='run', columns='fold', values='F1').loc[LABELS].round(3))

def as_run(r, name):
    return dict(fold=r['fold'], model=name, size='S', **r['binary'])
# the decision rule: tuned fixed delays vs learned delays with the memory cost, at matched LUT+SRL
KS, LAMS = [f'F{K}' for K in pilot_np.W5B_K], [f'Fd{lam:g}' for lam in pilot_np.W5B_LAMBDA]
pairs, choice = [], {}
for f in CFG['folds']:
    kbest = max(KS, key=lambda lab: by[(f, lab)]['binary']['val_op']['macro_f1'])
    cost_k = by[(f, kbest)]['cost']['lut_eq']
    lbest = min(LAMS, key=lambda lab: abs(np.log(by[(f, lab)]['cost']['lut_eq'] / cost_k)))
    choice[f] = (kbest, lbest)
    pairs += [as_run(by[(f, kbest)], 'fixed'), as_run(by[(f, lbest)], 'learned')]
    print(f"fold {f}: tuned fixed = {kbest} (LUT+SRL {cost_k:,}) | learned with cost at matched cost = {lbest} "
          f"(LUT+SRL {by[(f, lbest)]['cost']['lut_eq']:,})")
DECISION = pilot_np.paired_compare(pairs, ('learned', 'S'), ('fixed', 'S'), n_boot=P['n_boot'])
pl = DECISION['pooled']
lo, hi = pl['ci']['macro_f1']
verdict = 'learned delays win' if lo > 0 else ('fixed delays win' if hi < 0 else 'no difference shown')
print(f"\\nDECISION (learned minus tuned fixed, healthy-vs-damaged F1): {pl['point']['macro_f1']:+.3f} [{lo:+.3f}, {hi:+.3f}] "
      f"-> {verdict} | fault delay {1000 * pl['point']['any_median_delay_s']:+.0f} ms")

OTHER = [('Fd0', 'tuned fixed'), ('D', 'C'), ('Cr', 'C'), ('Fd0', 'C')]
COMP = []
for a, b_ in OTHER:
    runs = []
    for f in CFG['folds']:
        rb = by[(f, choice[f][0])] if b_ == 'tuned fixed' else by[(f, b_)]
        runs += [as_run(by[(f, a)], a), as_run(rb, b_)]
    c = pilot_np.paired_compare(runs, (a, 'S'), (b_, 'S'), n_boot=P['n_boot'])
    COMP.append(c)
    pl = c['pooled']
    print(f"  {a} vs {b_}: {pl['point']['macro_f1']:+.3f} [{pl['ci']['macro_f1'][0]:+.3f}, {pl['ci']['macro_f1'][1]:+.3f}]"
          f"{' *' if c['pooled_ci_excludes_0'] else ''} | fault delay {1000 * pl['point']['any_median_delay_s']:+.0f} ms")
print('  * = the pooled CI excludes 0')"""

C_PLOT = """# 10. Figure: healthy-vs-damaged F1 vs LUT+SRL (mean of 3 folds)
import matplotlib.pyplot as plt
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
fig, ax = plt.subplots(figsize=(8.2, 4.4))
def pt(lab):
    return SUMMARY.loc[lab, 'LUT+SRL'], SUMMARY.loc[lab, 'F1']
xs, ys = zip(*[pt(l) for l in ['Fd0'] + LAMS])
ax.plot(xs, ys, '-o', color=BLUE, lw=2, ms=8, mec='white', mew=1.5, label='learned delays (lambda = 0 ... 0.64)', zorder=3)
xs, ys = zip(*[pt(l) for l in KS])
ax.plot(xs, ys, ':s', color=BLUE, lw=2, ms=8, mfc='white', mew=2, label='fixed delays, K = 36 / 96 / 192', zorder=3)
for lab, mk in (('C', 'D'), ('Cr', 'v'), ('D', '^')):
    x, y = pt(lab)
    ax.plot(x, y, mk, color=ORANGE, ms=9, mfc=ORANGE if lab == 'D' else 'white', mew=2, zorder=3, label=lab)
for lab in ['Fd0'] + LAMS + KS + ['C', 'Cr', 'D']:
    x, y = pt(lab)
    ax.annotate(lab, (x, y), xytext=(7, 5), textcoords='offset points', color=INK, fontsize=8)
ax.set_xscale('log')
ax.set_xlabel('LUT + SRL (corrected pilot estimate)', color=INK)
ax.set_ylabel('healthy-vs-damaged F1 on test', color=INK)
ax.set_title('Paderborn: which past samples to read, and at what cost', color=INK, loc='left')
ax.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc='upper left', bbox_to_anchor=(1.01, 1.0))
plt.tight_layout()
plt.savefig(ROOT / 'w5b/pu_taps_pareto.png', dpi=150)
plt.show()"""

C_REPORT = """# 11. Save the report and send it back
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), runs=RUNS, summary=SUMMARY.reset_index().to_dict('records'),
              decision=dict(choice={str(f): v for f, v in choice.items()}, verdict=verdict, result=DECISION),
              comparisons=COMP)
(ROOT / 'w5b/w5b_report.json').write_text(json.dumps(pilot_np.jsonable(REPORT)))
short = {'gpu': REPORT['gpu'], 'verdict': verdict,
         'summary': SUMMARY[['F1', 'fault delay ms', 'FA/h', 'LUT+SRL', 'taps', 'final loss']].round(3).reset_index().to_dict('records')}
print(json.dumps(pilot_np.jsonable(short), indent=1))
print('\\nSaved', ROOT / 'w5b/w5b_report.json', '- send this file back.')"""

C_DISCONNECT = """# 12. Disconnect this runtime so it stops using compute units (everything is saved in Drive)
from google.colab import runtime
runtime.unassign()"""

MD_NEXT = """## Next
Send `w5b/w5b_report.json`, together with the Week 5a report. Together they decide:
- the method's form for the paper (which candidate delays, and which λ);
- whether deeper taps stay an ablation.
Week 6 then moves to the ECG data set (AFDB)."""


def cells():
    out = [("markdown", MD_INTRO, ""), ("code", C_PIP, "colab"), ("code", C_SETUP, "colab"),
           ("markdown", MD_CODE, "")]
    for name in PACKAGE:
        body = (HERE / "streamlut" / name).read_text()
        out.append(("code", "%%writefile {CODE}/" + name + "\n" + body, f"write:{name}"))
    out += [("code", C_IMPORT, ""), ("markdown", MD_DATA, ""), ("code", C_LOAD, ""),
            ("code", C_CONFIG, ""), ("code", C_RUNONE, ""), ("code", C_SMOKE, ""),
            ("markdown", MD_RUNS, ""), ("code", C_MAIN, ""), ("code", C_SUMMARY, ""),
            ("code", C_PLOT, ""), ("code", C_REPORT, ""), ("code", C_DISCONNECT, "colab"),
            ("markdown", MD_NEXT, "")]
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_w5b_taps.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
