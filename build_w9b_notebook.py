"""Builds paper2_w9b_cnn_int8_seeds_local.ipynb (Week 9b, laptop): the CNN at the width Week 9 chose
(8 bits, the version on the FPGA) for all five seeds, scored with the integer decision stage, and
Week 6b's comparisons redone with it. Then every accuracy in the paper's main table is what the
corresponding hardware computes: the LUT networks' integer pipeline and the CNN's fixed-point one.
No training; Week 9's code (code_w9) is used unchanged.

Each cell is (kind, source, tag). Tags: 'local' = needs the laptop setup (replaced by stand-ins
in the glue test), '' = plain code.
"""
import json
import sys
from pathlib import Path

import build_w9_notebook as w9
from build_notebook import to_ipynb

HERE = Path(__file__).resolve().parent

MD_INTRO = """# StreamLUT — Week 9b on the laptop: the 8-bit CNN for all five seeds

**Why:** Week 9 put the CNN on the FPGA at 8 bits (its width rule chose 8 on validation). Our comparisons so far (Week 6b) use the float CNN, on the assumption that float is the CNN's best case. Week 9 showed this isn't guaranteed: in fold 2 the 8-bit E-S is +0.09 above float on test, because rounding changes 5.9 % of its decisions on the healthy bearings it already misreads; validation doesn't move. So this notebook scores the 8-bit CNN, exactly what its hardware computes, for all five seeds.

**Before you start:**
- Weeks 6b and 9 have run on this laptop (`~/streamlut_drive/w6b`, `w9`, `code_w9`), with the Week 3/4/5d data and models.
- It can run while Vitis builds on Windows: it uses at most 4 processes.
- **Run:** Run → Run All Cells. **Time:** about 20–30 minutes.

**What it does (the rules are fixed before the run):**
1. Loads the CNNs of every seed (seed 0 from Weeks 4/5d, seeds 1–4 from Week 6b) and checks the NumPy copy against each one.
2. Puts each into fixed point exactly as Week 9 did: the same calibration measurements and Week 9's width. **Seed 0 must reproduce Week 9 exactly** (activation levels and 8-bit test F1).
3. Scores every validation and test episode with the integer decision stage: the same stage as the LUT networks and the FPGA.
4. **H1:** the 8-bit CNN against the float CNN, per model and task (5 seeds; reported, no threshold).
5. **H2:** Week 6b's LUT-vs-CNN comparisons again, with the 8-bit CNN. **Reading:** a difference counts as significant only if its CI excludes 0 with both the float CNN (Week 6b) and the 8-bit CNN, in the same direction. The paper's main table uses the 8-bit CNN.
6. **H3:** unseen healthy bearings read correctly (recall ≥ 0.9), as bearing × seed cases out of 30, for both CNN versions next to the LUT networks.

**At the end, send back `~/streamlut_drive/w9b/w9b_report.json`.**"""

C_SETUP = """# 2. Folders (this laptop): Week 9's code in ~/streamlut_drive/code_w9, results in ~/streamlut_drive/w9b
import os, sys, json, time, platform
from pathlib import Path
ROOT = Path(os.environ.get('STREAMLUT_DATA', str(Path.home() / 'streamlut_drive')))
CODE = str(ROOT / 'code_w9/streamlut')
W9B = ROOT / 'w9b'
for p in (Path(CODE) / 'cnnq.py', ROOT / 'w9/w9_report.json', ROOT / 'w6b/w6b_report.json'):
    assert p.exists(), f'{p} not found: Weeks 6b and 9 must have run on this laptop'
(W9B / 'runs').mkdir(parents=True, exist_ok=True)
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
REPORT = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'python': platform.python_version(), 'machine': 'laptop',
          'torch': torch.__version__, 'device': DEVICE, 'cpu_count': os.cpu_count()}
mem = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
REPORT['memory_gb'] = dict(total=round(mem['MemTotal'] / 2 ** 20, 1), available=round(mem['MemAvailable'] / 2 ** 20, 1))
print('results:', W9B, '| device:', DEVICE, f"| memory available: {REPORT['memory_gb']['available']} GB")"""

C_IMPORT = """# 3. Import Week 9's code (unchanged) and run its self-tests
sys.path.insert(0, str(Path(CODE).parent))
import importlib
import numpy as np
import streamlut
from streamlut import protocol, pilot_np, models, pu, cnnq
for m in (streamlut, protocol, pilot_np, models, pu, cnnq):
    importlib.reload(m)
assert Path(streamlut.__file__).parent == Path(CODE), streamlut.__file__
assert streamlut.__version__.startswith('w9'), f'expected the Week 9 code, found {streamlut.__version__}'
protocol.self_test()
pilot_np.self_test()
pu.self_test()
cnnq.self_test()
P = pu.PROTOCOL
REPORT.update(code_version=streamlut.__version__, protocol_pu_hash=protocol.protocol_hash(P), v14=pilot_np.V14)
print('code', streamlut.__version__)"""

assert w9.C_DATA.startswith("# 5. ")
C_DATA = "# 4. " + w9.C_DATA[len("# 5. "):]

C_MODELS = """# 5. The CNNs of every seed (0: Weeks 4/5d; 1-4: Week 6b) in fixed point, exactly as in Week 9
W6B_REP = json.loads((ROOT / 'w6b/w6b_report.json').read_text())
W9_REP = json.loads((ROOT / 'w9/w9_report.json').read_text())
WIDTH = int(W9_REP['width'])                      # Week 9's rule chose it on validation (8 bits on this laptop)
SEEDS = sorted({int(r['seed']) for r in W6B_REP['runs']})
FOLDS = sorted(folds)


def cnn_file(f, lab, s):
    return Path(FILES[(f, lab)]) if s == 0 else ROOT / f'w6b/models/fold{f}_{lab}_s{s}.pt'


miss = [str(cnn_file(f, lab, s)) for s in SEEDS for f in FOLDS for lab in LABELS if not cnn_file(f, lab, s).exists()]
if miss:
    raise FileNotFoundError('CNN models not found: ' + ', '.join(miss))
CAL = {}
for f in FOLDS:                                   # Week 9's calibration measurements: 6 per class, 40,000 samples each
    d, cal = DATA[f], []
    for c, xs in sorted(d['train'].items()):
        idx = np.linspace(0, len(xs) - 1, min(6, len(xs))).round().astype(int)
        cal += [(xs[i][:40000], d['side'][c][i]) for i in idx]
    CAL[f] = cal
QS, LEVELS, FCHECK = {}, {}, {}
for s in SEEDS:
    for f in FOLDS:
        d = DATA[f]
        for lab, fe in LABELS.items():
            m = models.build('E', 'S', None, scale=d['scale'], n_classes=3, sizes=pilot_np.SIZES_PU, fe=fe, scale_env=d['scale_env'])
            m.load_state_dict(torch.load(cnn_file(f, lab, s), map_location=DEVICE, weights_only=True))
            Pm = cnnq.params_from_state(m.state_dict(), fe, d['scale'], d['scale_env'])
            x = d['test'][0]['x'][:40000]
            ref = models.stream_scores(m, x, device=DEVICE, speed=d['test_speed'][0])
            got = cnnq.float_forward(Pm, x, d['test_speed'][0])
            FCHECK[f'{lab} fold {f} seed {s}'] = float(np.abs(ref - got).max() / max(np.abs(ref).max(), 1e-9))
            LEVELS[(s, f, lab)] = cnnq.calibrate(Pm, CAL[f])
            QS[(s, f, lab)] = cnnq.quantize(Pm, LEVELS[(s, f, lab)], WIDTH, WIDTH)
            del m
    print(f'seed {s}: {len(FOLDS) * len(LABELS)} CNNs in fixed point', flush=True)
assert max(FCHECK.values()) < 1e-4, 'a NumPy model differs from its trained CNN: send me this output'
LEV_DIFF = max(abs(a - b) / max(abs(b), 1e-12) for (s, f, lab), lv in LEVELS.items() if s == 0
               for a, b in zip(lv, W9_REP['levels'][f'{lab} fold {f}']))
assert LEV_DIFF < 1e-9, f'seed 0 does not reproduce Week 9 (activation levels differ by {LEV_DIFF:.1e}): send me this output'
print(f'{len(QS)} CNNs at {WIDTH} bits, seeds {SEEDS} | NumPy vs trained model: largest difference {max(FCHECK.values()):.1e} '
      f'| seed 0 = Week 9 (levels within {LEV_DIFF:.0e})')"""

C_SCORE = """# 6. Every validation and test episode at the FPGA's width, with the integer decision stage; resumable, 4 at a time
import concurrent.futures as cf, multiprocessing as mp, warnings
warnings.filterwarnings('ignore', message='.*multi-threaded.*fork.*')
RUNS_DIR = W9B / 'runs'


def run_name(s, f, lab):
    return f'fold{f}_{lab}_s{s}_int{WIDTH}'


def score_one(key):
    s, f, lab = key
    d, Q = DATA[f], QS[key]
    t0 = time.time()
    vs = [cnnq.int_forward(Q, e['x'], sp) for e, sp in zip(d['val'], d['val_speed'])]
    ts = [cnnq.int_forward(Q, e['x'], sp) for e, sp in zip(d['test'], d['test_speed'])]
    t1 = time.time()
    ev = lambda v, ve, t, te, C: pilot_np.evaluate_run_v14(v, ve, t, te, P=P, n_classes=C, group_of=GROUP, stage='int', light=True)
    bc = pilot_np.binary_counts
    r = dict(fold=f, label=lab, kind='E', fe=LABELS[lab], seed=s, bits=WIDTH, source=str(cnn_file(f, lab, s).relative_to(ROOT)),
             quant=dict(f=Q['f'], in_shift=Q['in_shift'], out_exp=Q['out_exp'], levels=LEVELS[key]),
             binary_int=ev([bc(x) for x in vs], d['val_bin'], [bc(x) for x in ts], d['test_bin'], 2),
             three_int=ev(vs, d['val'], ts, d['test'], 3),
             n_scored=int(sum(len(x) for x in vs + ts)), score_s=round(t1 - t0, 1), eval_s=round(time.time() - t1, 1),
             code_version=streamlut.__version__)
    r = json.loads(json.dumps(pilot_np.jsonable(r)))
    (RUNS_DIR / f'{run_name(*key)}.json').write_text(json.dumps(r))
    return key, r


def show(key, r):
    s, f, lab = key
    print(f"{lab:4s} fold {f} seed {s} ({r['score_s'] + r['eval_s']:.0f} s): healthy vs damaged "
          f"{r['binary_int']['test']['macro_f1']:.3f}, 3 classes {r['three_int']['test']['macro_f1']:.3f}", flush=True)


RUNS8 = {}
for key in sorted(QS):
    p = RUNS_DIR / f'{run_name(*key)}.json'
    if p.exists():
        RUNS8[key] = json.loads(p.read_text())
todo = [k for k in sorted(QS) if k not in RUNS8]
mem = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
WORKERS = max(1, min(len(todo) or 1, 4, (os.cpu_count() or 2) // 2, int(mem['MemAvailable'] / 2 ** 20 // 1.5)))
print(f'{len(RUNS8)} runs loaded, {len(todo)} to score, {WORKERS} at a time')
if todo:
    try:
        with cf.ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context('fork')) as pool:
            for fut in cf.as_completed([pool.submit(score_one, k) for k in todo]):
                key, r = fut.result()
                RUNS8[key] = r
                show(key, r)
    except Exception as e:
        print('parallel run failed (', repr(e), ') - continuing one at a time')
        for k in todo:
            if k not in RUNS8:
                key, r = score_one(k)
                RUNS8[key] = r
                show(key, r)
# seed 0 must give Week 9's test F1 at this width exactly (same models, same code, same episodes)
S0 = {}
for f in FOLDS:
    for lab in LABELS:
        w = W9_REP['accuracy'][f'{lab} fold {f}'][str(WIDTH)]
        for task in ('binary', 'three'):
            S0[f'{lab} fold {f} {task}'] = RUNS8[(0, f, lab)][f'{task}_int']['test']['macro_f1'] - w[task]['test']
S0_DIFF = max(abs(v) for v in S0.values())
assert S0_DIFF < 1e-9, f'seed 0 differs from Week 9 by {S0_DIFF:.1e}: send me this output'
print(f'{len(RUNS8)} runs | seed 0 reproduces Week 9 exactly (largest difference {S0_DIFF:.0e})')"""

C_SUMMARY = """# 7. H1-H3: the 8-bit CNN against the float CNN, and Week 6b's comparisons redone with it (a few minutes of bootstrap)
import pandas as pd
by6 = {(r['label'], int(r['seed']), int(r['fold'])): r for r in W6B_REP['runs']}


def view(r, stage):
    return dict(binary=r['binary' + stage], three=r['three' + stage])


RS = {}                                           # name -> [{fold: run} for each seed]
for lab in ('C-S', 'Cenv'):                       # LUT networks at the integer stage (Week 6b), as the FPGA computes
    RS[lab] = [{f: view(by6[(lab, s, f)], '_int') for f in FOLDS} for s in SEEDS]
for lab in LABELS:
    RS[lab + ' float'] = [{f: view(by6[(lab, s, f)], '') for f in FOLDS} for s in SEEDS]           # Week 6b
    RS[lab + ' 8-bit'] = [{f: view(RUNS8[(s, f, lab)], '_int') for f in FOLDS} for s in SEEDS]     # this notebook
NB = P['n_boot']
TASKS = (('binary', 'healthy vs damaged'), ('three', '3 classes'))
fmt = lambda c: f"{c['point']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]{' *' if c['excludes_0'] else '  '}"

# H1: the 8-bit CNN against the float CNN
H1, rows = {}, []
for lab in LABELS:
    H1[lab] = {}
    for task, name in TASKS:
        a = pilot_np.bearing_bootstrap(RS[lab + ' 8-bit'], task=task, n_boot=NB)
        b = pilot_np.bearing_bootstrap(RS[lab + ' float'], task=task, n_boot=NB)
        dl = pilot_np.bearing_bootstrap(RS[lab + ' 8-bit'], RS[lab + ' float'], task=task, n_boot=NB)
        vg = float(np.mean([[RS[lab + ' 8-bit'][i][f][task]['val']['macro_f1'] - RS[lab + ' float'][i][f][task]['val']['macro_f1']
                             for f in FOLDS] for i in range(len(SEEDS))]))
        H1[lab][task] = dict(int8=a, float=b, diff=dl, val_gap=vg)
        rows.append({'model': lab, 'task': name, 'float': b['point'], '8-bit': a['point'], '8-bit CI low': a['ci'][0],
                     '8-bit CI high': a['ci'][1], '8-bit - float': dl['point'], 'diff CI low': dl['ci'][0],
                     'diff CI high': dl['ci'][1], 'validation gap': vg,
                     **{f'diff fold {f}': v for f, v in zip(FOLDS, dl['per_fold'])}})
H1TAB = pd.DataFrame(rows).set_index(['model', 'task'])
print(f'H1: test F1, mean of {len(SEEDS)} seeds and {len(FOLDS)} folds; the 8-bit CNN against the float CNN (95 % CI over bearings and seeds):')
display(H1TAB.round(3))

# H2: Week 6b's comparisons with the float CNN and with the 8-bit CNN; significant only if both CIs agree
PAIRS = [('C-S', 'E-S'), ('Cenv', 'Eenv'), ('C-S', 'Eenv'), ('Cenv', 'E-S'), ('Eenv', 'E-S')]
H2, rows, SAME6B = {}, [], []
print('\\nH2 (a minus b; * = CI excludes 0; LUT networks at the integer stage):')
for a, b in PAIRS:
    H2[f'{a} - {b}'] = {}
    for task, name in TASKS:
        fa = RS[a] if a in RS else RS[a + ' float']
        ia = RS[a] if a in RS else RS[a + ' 8-bit']
        c_f = pilot_np.bearing_bootstrap(fa, RS[b + ' float'], task=task, n_boot=NB)
        c_i = pilot_np.bearing_bootstrap(ia, RS[b + ' 8-bit'], task=task, n_boot=NB)
        both = c_f['excludes_0'] and c_i['excludes_0'] and np.sign(c_f['point']) == np.sign(c_i['point'])
        verdict = ('better' if c_i['point'] > 0 else 'worse') if both else 'not significant'
        old = W6B_REP['questions']['S2'].get(f'{a} - {b}', {}).get(task)
        if old:
            SAME6B.append(abs(old['point'] - c_f['point']) < 1e-12 and max(abs(x - y) for x, y in zip(old['ci'], c_f['ci'])) < 1e-12)
        H2[f'{a} - {b}'][task] = dict(float=c_f, int8=c_i, verdict=verdict)
        rows.append(dict(a=a, b=b, task=name, verdict=verdict))
        print(f"  {a:4s} - {b:4s} {name:18s} float CNN {fmt(c_f)} | 8-bit CNN {fmt(c_i)} | per fold (8-bit) "
              f"{', '.join(f'{v:+.3f}' for v in c_i['per_fold'])} -> {verdict}")
LVC = [r for r in rows if r['a'] in ('C-S', 'Cenv')]
N_BETTER = sum(r['verdict'] == 'better' for r in LVC)
N_WORSE = sum(r['verdict'] == 'worse' for r in LVC)
print(f'\\nLUT network vs CNN ({len(LVC)} comparisons): {N_BETTER} significantly better with both CNN versions, '
      f'{N_WORSE} significantly worse, {len(LVC) - N_BETTER - N_WORSE} not significant')
print('The float-CNN comparisons reproduce Week 6b:', 'yes' if SAME6B and all(SAME6B) else 'NO (send me this output)')

# H3: unseen healthy test bearings read correctly (healthy-vs-damaged recall >= 0.9), bearing x seed cases
OK = W6B_REP['cfg']['healthy_recall_ok']
H3 = {}
for name in ('C-S', 'Cenv', 'E-S float', 'E-S 8-bit', 'Eenv float', 'Eenv 8-bit'):
    cases, total, per = 0, 0, {}
    for f in FOLDS:
        g3 = RS[name][0][f]['three']['test_diag']['groups']
        for g in sorted(g for g, v in g3.items() if v['true'] == 0):
            rec = [RS[name][i][f]['binary']['test_diag']['groups'][g]['recall'] for i in range(len(SEEDS))]
            per[g] = rec
            cases += sum(x >= OK for x in rec)
            total += len(rec)
    H3[name] = dict(cases=int(cases), of=int(total), recall=per)
print(f'\\nH3: unseen healthy test bearings read correctly (recall >= {OK}), bearing x seed cases:')
for name, v in H3.items():
    print(f"  {name:11s} {v['cases']:2d} of {v['of']} | mean recall " + ', '.join(f"{g} {np.mean(r):.2f}" for g, r in v['recall'].items()))
QUESTIONS = dict(H1=H1, H2=H2, H3=H3, lut_vs_cnn=dict(better=N_BETTER, worse=N_WORSE, n=len(LVC)),
                 float_reproduces_w6b=bool(SAME6B and all(SAME6B)))"""

C_REPORT = """# 8. Save the report
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), width=WIDTH, seeds=SEEDS, float_check=FCHECK,
              levels_vs_w9=LEV_DIFF, seed0_vs_w9=S0, h1_table=H1TAB.reset_index().to_dict('records'), questions=QUESTIONS,
              runs=[RUNS8[k] for k in sorted(RUNS8)])
(W9B / 'w9b_report.json').write_text(json.dumps(pilot_np.jsonable(REPORT)))
print('Saved', W9B / 'w9b_report.json', '- send this file back (JupyterLab: right-click it -> Download).')"""

MD_NEXT = """## Next
1. Send `~/streamlut_drive/w9b/w9b_report.json`.
2. When Vitis has finished on Windows, send `C:\\streamlut_cnn\\hls_summary.json` and `hls_reports.zip`.

With both, the paper's main table puts each model's accuracy (as its hardware computes it, 5 seeds) next to its FPGA resources."""


def cells():
    return [("markdown", MD_INTRO, ""), ("code", C_SETUP, "local"), ("code", C_IMPORT, ""), ("code", C_DATA, ""),
            ("code", C_MODELS, ""), ("code", C_SCORE, ""), ("code", C_SUMMARY, ""), ("code", C_REPORT, ""),
            ("markdown", MD_NEXT, "")]


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_w9b_cnn_int8_seeds_local.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
