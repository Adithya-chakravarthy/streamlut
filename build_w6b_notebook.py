"""Builds paper2_w6b_seeds_local.ipynb (Week 6b, laptop GPU): 4 more seeds of C-S, Cenv, E-S and
Eenv on Paderborn, the FPGA's integer decision stage, a no-learning baseline, and CIs that
resample whole test bearings (healthy ones included) and seeds.

Each cell is (kind, source, tag). Tags: 'local' = needs the laptop setup (replaced by stand-ins
in the glue test), 'write:<file>' = %%writefile of a package file, '' = plain code.
"""
import json
import sys
from pathlib import Path

from build_notebook import to_ipynb

HERE = Path(__file__).resolve().parent
PACKAGE = ("__init__.py", "cwru.py", "streams.py", "protocol.py", "sanity.py", "pilot_np.py",
           "models.py", "pu.py", "afdb.py")

# Seed-0 test macro-F1 (v1.4) of the existing models: Week 5c (C-S, E-S) and Week 5d (Cenv, Eenv).
EXPECTED_S0 = {
    "C-S": {"0": {"binary": 0.97388, "three": 0.459391}, "1": {"binary": 0.930278, "three": 0.702167},
            "2": {"binary": 1.0, "three": 0.799619}},
    "E-S": {"0": {"binary": 0.940086, "three": 0.456763}, "1": {"binary": 0.992989, "three": 0.67302},
            "2": {"binary": 0.50814, "three": 0.411001}},
    "Cenv": {"0": {"binary": 1.0, "three": 0.456575}, "1": {"binary": 0.999383, "three": 0.654189},
             "2": {"binary": 0.905415, "three": 0.915602}},
    "Eenv": {"0": {"binary": 1.0, "three": 0.535279}, "1": {"binary": 0.997364, "three": 0.66846},
             "2": {"binary": 0.776398, "three": 0.625545}},
}

MD_INTRO = """# StreamLUT — Week 6b on the laptop GPU: more seeds, the FPGA's integer decision stage, and a no-learning baseline

**Before you start:**
- **Week 6 must have finished.** This notebook rewrites the code folder that Week 6 uses.
- The Paderborn data and models must be in `~/streamlut_drive/`, copied from Drive: `w3/` (data and streams), `w4/models/` (C-S, E-S) and `w5d/models/` (Cenv, Eenv). Cell 5 lists anything missing.
- Charger in, Armoury Crate on **Performance**, sleep **Never**.
- **Run:** Run → Run All Cells. **Time:** about 2–3 hours; cell 7b prints an estimate. If it stops, choose Run All Cells again: finished runs are saved in `~/streamlut_drive/w6b/` and skipped.
- **At the end, send back `~/streamlut_drive/w6b/w6b_report.json`.**

**What it does (all fixed before the first run):**
1. **Seeds.** C-S, Cenv, E-S and Eenv, each trained with 4 more seeds (1–4) × 3 folds = 48 runs, with exactly the Week 4/5d recipe (size S, 4,000 steps). Seed s changes the initialisation, the training order and the crops (sampler seed 1000 + fold + 100·s; seed 0 is the original). **Seed 0** = the existing models, re-scored here: the LUT models must match Weeks 5c/5d exactly, and the CNNs to within 0.005 (another GPU).
2. **The FPGA's integer decision stage.** Every LUT model is also scored with the hardware's arithmetic: Z ← Z + s − (Z >> 12) per class on the integer popcounts, then the argmax, ties to the lower class. These are the numbers the board will produce.
3. **A no-learning baseline.** A threshold on one statistic of the last 4,096 codes (256 ms): RMS, the mean of the |Δx| envelope, or kurtosis. One threshold per fold, or one per speed; each set on the fold's training bearings for the best balanced accuracy; then the same v1.4 stage as every model. Healthy vs damaged only.
4. **Statistics.** CIs resample whole test bearings, healthy ones included, within each fold and class (the same draw for both models), and each model's seeds.

**Questions:**
- **S1 (the fold-2 question):** in how many of the 5 seeds does each model read every unseen healthy bearing (recall ≥ 0.9), fold by fold?
- **S2:** C-S − E-S, Cenv − Eenv and C-S − Eenv, both tasks, with bearing-and-seed CIs. The LUT models at the integer stage (as the board computes), the CNNs at the float stage (their best case).
- **S3:** how many decisions does the integer stage change, and does any test F1 move by more than 0.001? If any moves, the integer numbers are the ones reported.
- **S4:** C-S and Cenv vs the best of the six no-learning detectors. "Best" is chosen on the test data, which favours the baseline."""

C_PIP = """# 1. The environment (laptop): torch-dwn is already installed; scikit-learn and scipy are added if missing
import importlib, importlib.metadata as md, subprocess, sys
for pkg in ('scikit-learn', 'scipy'):
    try:
        md.version(pkg)
    except md.PackageNotFoundError:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])
importlib.invalidate_caches()
print('torch-dwn', md.version('torch-dwn'), '| scikit-learn', md.version('scikit-learn'), '| scipy', md.version('scipy'))"""

C_SETUP = """# 2. Folders and GPU (this laptop): data and results are in ~/streamlut_drive
import os, sys, json, time, platform
from pathlib import Path
ROOT = Path(os.environ.get('STREAMLUT_DATA', str(Path.home() / 'streamlut_drive')))
CODE = str(ROOT / 'code/streamlut')
for d in ('code/streamlut', 'w6b/runs', 'w6b/models'):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
import torch
if not torch.cuda.is_available():
    raise RuntimeError('PyTorch sees no GPU. In Ubuntu, `nvidia-smi` must show the RTX 5060 (setup guide, step 5).')
DEVICE = 'cuda'
REPORT = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'python': platform.python_version(), 'machine': 'laptop',
          'torch': torch.__version__, 'torch_dwn': md.version('torch-dwn'), 'gpu': torch.cuda.get_device_name(0)}
print('GPU:', REPORT['gpu'], '| folder:', ROOT)"""

MD_CODE = """## Project code
The next cells write the package to `~/streamlut_drive/code/streamlut/`. New this week, in `pilot_np.py`: the FPGA's integer running average (`ema_int`), the bearing-and-seed bootstrap (`bearing_bootstrap`) and the no-learning baseline (`window_features`, `baseline_thresholds`)."""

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
pilot_np.self_test_w6b()
pu.self_test()
MSB = models.self_check(DEVICE)
P = pu.PROTOCOL
V14_HASH = protocol.protocol_hash(dict(P, v14=pilot_np.V14))
REPORT.update(protocol_pu=P, protocol_pu_hash=protocol.protocol_hash(P), v14=pilot_np.V14, v14_hash=V14_HASH,
              code_version=streamlut.__version__, lut_address_msb_first=MSB)
print('code', streamlut.__version__, '| evaluation v1.4', pilot_np.V14, '| hash', V14_HASH)"""

MD_DATA = """## Data
The real bearings of Weeks 3–5 (no artificial-damage bearings), and the seed-0 models of Weeks 4 and 5d."""

C_DATA = """# 5. Load the Week 3 data and find the seed-0 models; front-end settings from the training bearings only
W3 = ROOT / 'w3'
need = ['w3_report.json', 'pu_folds.json'] + [f'pu_fold{f}_codes.npz' for f in range(3)] + \\
       [f'pu_streams_fold{f}_{s}.npz' for f in range(3) for s in ('val', 'test')]
miss = [n for n in need if not (W3 / n).exists()]
if miss:
    raise FileNotFoundError(f'not in {W3}: ' + ', '.join(miss) + '. Copy the w3 folder from Drive (see the steps).')
w3rep = json.loads((W3 / 'w3_report.json').read_text())
assert w3rep['data_version'] == pu.DATA_VERSION, f"data {w3rep['data_version']} != {pu.DATA_VERSION}"
assert w3rep['protocol_pu_hash'] == protocol.protocol_hash(P), 'the Paderborn protocol changed since Week 3'
folds = {int(k): v for k, v in json.loads((W3 / 'pu_folds.json').read_text()).items()}
MODEL_DIRS = [ROOT / 'w4/models', ROOT / 'w5d/models', ROOT / 'w4', ROOT / 'w5d']
def find_model(name):
    return next((d / name for d in MODEL_DIRS if (d / name).exists()), None)
S0_FILES = {(f, lab): find_model(f'fold{f}_{lab}' + ('.pt' if lab.startswith('E') else '_int.npz'))
            for f in sorted(folds) for lab in ('C-S', 'Cenv', 'E-S', 'Eenv')}
miss = [f'fold{f}_{lab}' for (f, lab), p in S0_FILES.items() if p is None]
if miss:
    raise FileNotFoundError('seed-0 models not found in w4/models or w5d/models: ' + ', '.join(miss))
DATA = {}
for f in sorted(folds):
    z = np.load(W3 / f'pu_fold{f}_codes.npz')
    train, side = {}, {}
    for s in sorted(z.files):
        cond, b, _ = pu.parse_stem(s)
        if b in folds[f]['train']:
            c = pu.CLS_IDX[pu.class_of(b)]
            train.setdefault(c, []).append(z[s])
            side.setdefault(c, []).append(pilot_np.speed_bit(cond))
    val = pu.load_streams(W3 / f'pu_streams_fold{f}_val.npz')
    test = pu.load_streams(W3 / f'pu_streams_fold{f}_test.npz')
    assert len(val) == P['episodes_val'] and len(test) == P['episodes_test']
    allc = np.concatenate([c for cs in train.values() for c in cs])
    env = np.concatenate([pilot_np.envelope_np(c) for cs in train.values() for c in cs])
    DATA[f] = dict(train=train, side=side, val=val, test=test,
                   thr=pilot_np.thermometer_thresholds([allc], 32), scale=float(allc.astype(np.float64).std()),
                   thr_env=pilot_np.thermometer_thresholds([env], 32), scale_env=float(env.astype(np.float64).std()),
                   val_bin=[pilot_np.binary_episode(e) for e in val], test_bin=[pilot_np.binary_episode(e) for e in test],
                   val_speed=[pilot_np.speed_bit(e['cond']) for e in val], test_speed=[pilot_np.speed_bit(e['cond']) for e in test])
    del allc, env
    print(f"fold {f}: training measurements (H, IR, OR) {[len(train.get(c, [])) for c in (0, 1, 2)]} | "
          f"{len(val)} validation and {len(test)} test episodes | test bearings {', '.join(folds[f]['test'])}")
print('seed-0 models:', ', '.join(sorted({str(p.parent.relative_to(ROOT)) for p in S0_FILES.values()})))
REPORT['data_version'] = pu.DATA_VERSION
REPORT['data'] = {str(f): dict(train=[len(d['train'].get(c, [])) for c in (0, 1, 2)], test_bearings=folds[f]['test'])
                  for f, d in DATA.items()}"""

C_CONFIG = """# 6. The runs, fixed before the first one
TR = pilot_np.TRAIN_PU
CFG = dict(steps=TR['steps'], per_class=TR['per_class'], out_len=TR['out_len'], hop=TR['hop'], lr_dwn=TR['lr_dwn'],
           lr_cnn=TR['lr_cnn'], milestones=list(TR['milestones']), chunk=16384, folds=sorted(DATA), seeds=[1, 2, 3, 4],
           sampler_seed='1000 + fold + 100 * seed', healthy_recall_ok=0.9)
MODELS = [dict(label='C-S', kind='C', fe='raw'), dict(label='Cenv', kind='C', fe='phys'),
          dict(label='E-S', kind='E', fe='raw'), dict(label='Eenv', kind='E', fe='phys')]
LUT = {'C-S', 'Cenv'}
EXPECTED_S0 = %s
for mc in MODELS:
    print(f"  {mc['label']:5s} {'C (streamed LUT network, fixed dilated taps)' if mc['kind'] == 'C' else 'E (causal CNN)'}, "
          f"front end {'raw + envelope + speed' if mc['fe'] == 'phys' else 'raw'}")
print(f"seed 0 re-scored ({len(MODELS) * len(CFG['folds'])} models) + seeds {CFG['seeds']} trained: "
      f"{len(MODELS) * len(CFG['folds']) * len(CFG['seeds'])} runs; then 6 no-learning detectors x {len(CFG['folds'])} folds")
REPORT['cfg'] = dict(CFG, models=MODELS, expected_s0=EXPECTED_S0, base_features=pilot_np.BASE_FEATURES,
                     base_variants=pilot_np.BASE_VARIANTS, base_window=pilot_np.BASE_W)""" % json.dumps(EXPECTED_S0)

C_RUNONE = """# 7a. One run: train (or load seed 0) -> scores per sample -> v1.4 at the float and, for LUT models, the integer stage
GROUP = lambda rid: pu.parse_rid(rid)[0]
FE = {'phys': pilot_np.FE_PHYS, 'raw': pilot_np.FE_RAW}


def layers_of(ex):
    return [dict(mapping=L['mapping'], delays=tuple(L['delays']), n_src=L['n_src'],
                 width=np.asarray(L['mapping']).shape[0]) for L in ex['layers']]


def scores_of(f, scorer, n_val=None, n_test=None):
    d = DATA[f]
    sc = lambda e, sp: models.stream_scores(scorer, e['x'], chunk=CFG['chunk'], device=DEVICE, speed=sp)
    return ([sc(e, sp) for e, sp in zip(d['val'][:n_val], d['val_speed'])],
            [sc(e, sp) for e, sp in zip(d['test'][:n_test], d['test_speed'])])


def evaluate(f, vs, ts, tau=None, n_val=None, n_test=None):
    \"\"\"Both tasks at the float v1.4 stage; for a LUT model (tau given) also at the FPGA's integer stage.\"\"\"
    d = DATA[f]
    ev = lambda v, ve, t, te, C, stage: pilot_np.evaluate_run_v14(v, ve, t, te, P=P, n_classes=C, group_of=GROUP,
                                                                  stage=stage, light=True)
    vb, tb = [pilot_np.binary_scores(s) for s in vs], [pilot_np.binary_scores(s) for s in ts]
    out = dict(binary=ev(vb, d['val_bin'][:n_val], tb, d['test_bin'][:n_test], 2, 'float'),
               three=ev(vs, d['val'][:n_val], ts, d['test'][:n_test], 3, 'float'))
    if tau is not None:
        vc, tc = [pilot_np.popcounts(s, tau) for s in vs], [pilot_np.popcounts(s, tau) for s in ts]
        tcb = [pilot_np.binary_counts(c) for c in tc]
        out['binary_int'] = ev([pilot_np.binary_counts(c) for c in vc], d['val_bin'][:n_val], tcb, d['test_bin'][:n_test], 2, 'int')
        out['three_int'] = ev(vc, d['val'][:n_val], tc, d['test'][:n_test], 3, 'int')
        out['int_vs_float'] = dict(binary=pilot_np.decisions_differ(tb, tcb), three=pilot_np.decisions_differ(ts, tc))
    return out


def run_one(f, mc, seed, steps=None, n_val=None, n_test=None, save=True):
    d = DATA[f]
    t0 = time.time()
    steps = steps or CFG['steps']
    fe = FE[mc['fe']]
    model = models.build(mc['kind'], 'S', d['thr'], scale=d['scale'], seed=seed, n_classes=3, sizes=pilot_np.SIZES_PU,
                         hop=CFG['hop'], fe=fe, thr_env=d['thr_env'] if fe['env'] else None, scale_env=d['scale_env'])
    sampler = pilot_np.CropSampler(d['train'], model.R - 1 + CFG['out_len'], CFG['per_class'], seed=1000 + f + 100 * seed,
                                   side_by_class=d['side'])
    torch.cuda.reset_peak_memory_stats()
    curve, t_train = models.train_model(model, sampler, steps, CFG['lr_cnn'] if mc['kind'] == 'E' else CFG['lr_dwn'],
                                        CFG['milestones'], device=DEVICE, seed=seed, verbose=save)
    gpu_mb = torch.cuda.max_memory_allocated() / 2 ** 20
    if mc['kind'] == 'E':
        ex, scorer, cost, tau = None, model, models.model_cost(model), None
    else:
        ex = models.export_dwn(model, MSB)
        scorer, cost, tau = models.IntDWN(ex), pilot_np.dwn_cost(layers_of(ex), fe=ex['fe']), ex['tau']
    t1 = time.time()
    vs, ts = scores_of(f, scorer, n_val, n_test)
    t2 = time.time()
    ev = evaluate(f, vs, ts, tau, n_val, n_test)
    out = dict(fold=f, label=mc['label'], kind=mc['kind'], fe=mc['fe'], seed=seed, steps=steps, source='trained here',
               cost=cost, R=int(model.R), train_curve=curve, train_s=round(t_train, 1), score_s=round(t2 - t1, 1),
               eval_s=round(time.time() - t2, 1), total_s=round(time.time() - t0, 1), gpu_peak_mb=round(gpu_mb),
               n_scored=sum(len(s) for s in vs + ts), v14_hash=V14_HASH, code_version=streamlut.__version__, **ev)
    if save:
        name = f"fold{f}_{mc['label']}_s{seed}"
        if ex is None:
            torch.save(model.state_dict(), ROOT / f'w6b/models/{name}.pt')
        else:
            pilot_np.save_export(ROOT / f'w6b/models/{name}_int.npz', ex)
        (ROOT / f'w6b/runs/{name}.json').write_text(json.dumps(pilot_np.jsonable(out)))
    del model, scorer
    torch.cuda.empty_cache()
    return out


def rescore0(f, mc):
    \"\"\"Seed 0: the Week 4 / 5d model, scored and evaluated here exactly like the new seeds.\"\"\"
    d = DATA[f]
    t0 = time.time()
    path, fe = S0_FILES[(f, mc['label'])], FE[mc['fe']]
    if mc['kind'] == 'E':
        m = models.build('E', 'S', None, scale=d['scale'], n_classes=3, sizes=pilot_np.SIZES_PU, fe=fe, scale_env=d['scale_env'])
        m.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        cost, tau = models.model_cost(m), None
    else:
        ex = pilot_np.load_export(path)
        assert pilot_np.fe_norm(ex['fe']) == pilot_np.fe_norm(fe), f'{path.name}: unexpected front end'
        m, cost, tau = models.IntDWN(ex), pilot_np.dwn_cost(layers_of(ex), fe=ex['fe']), ex['tau']
    t1 = time.time()
    vs, ts = scores_of(f, m)
    t2 = time.time()
    ev = evaluate(f, vs, ts, tau)
    exp = EXPECTED_S0[mc['label']][str(f)]
    diff = {task: ev[task]['test']['macro_f1'] - exp[task] for task in ('binary', 'three')}
    tol = 1e-6 if mc['label'] in LUT else 0.005
    out = dict(fold=f, label=mc['label'], kind=mc['kind'], fe=mc['fe'], seed=0, source=str(path.relative_to(ROOT)),
               cost=cost, R=int(m.R), score_s=round(t2 - t1, 1), eval_s=round(time.time() - t2, 1),
               total_s=round(time.time() - t0, 1), n_scored=sum(len(s) for s in vs + ts),
               s0_check=dict(expected=exp, diff=diff, tol=tol, ok=bool(max(abs(v) for v in diff.values()) <= tol)),
               v14_hash=V14_HASH, code_version=streamlut.__version__, **ev)
    del m
    torch.cuda.empty_cache()
    return out


def line(r):
    b, t = r['binary'], r['three']
    hb = r.get('binary_int', b)
    healthy = [f"{g} {v['recall']:.2f}" for g, v in sorted(hb['test_diag']['groups'].items())
               if r['three']['test_diag']['groups'][g]['true'] == 0]
    stage = f" | integer stage {r['binary_int']['test']['macro_f1']:.3f} / {r['three_int']['test']['macro_f1']:.3f}" if 'binary_int' in r else ''
    chk = ''
    if 's0_check' in r:
        chk = ' | seed-0 check ' + ('OK' if r['s0_check']['ok'] else 'DIFFERENT: ' + ', '.join(f'{k} {v:+.4f}' for k, v in r['s0_check']['diff'].items()))
    return (f"{r['label']:5s} seed {r['seed']} fold {r['fold']} | healthy-vs-damaged F1 {b['test']['macro_f1']:.3f} | "
            f"3-class F1 {t['test']['macro_f1']:.3f}{stage} | healthy bearings: {', '.join(healthy)}{chk} | {r.get('total_s', 0):.0f} s")"""

C_SMOKE = """# 7b. Smoke test: each model for 20 steps on fold 0 with 2 + 2 episodes (nothing saved), then a time estimate
t_all = time.time()
f0 = CFG['folds'][0]
n_fold = {f: sum(len(e['x']) for e in DATA[f]['val'] + DATA[f]['test']) for f in CFG['folds']}
n_eps = {f: len(DATA[f]['val']) + len(DATA[f]['test']) for f in CFG['folds']}
est = 0.0
for mc in MODELS:
    r = run_one(f0, mc, seed=1, steps=20, n_val=2, n_test=2, save=False)
    per_step, per_sample, per_ep = r['train_s'] / 20, r['score_s'] / max(r['n_scored'], 1), r['eval_s'] / 4
    print(f"smoke {mc['label']:5s}: {1000 * per_step:6.0f} ms/step | scoring {1e6 * per_sample:.2f} us/sample | "
          f"evaluation {per_ep:.2f} s/episode | GPU peak {r['gpu_peak_mb']:,} MB")
    for f in CFG['folds']:
        one = per_sample * n_fold[f] + per_ep * n_eps[f] + 5
        est += one + len(CFG['seeds']) * (per_step * CFG['steps'] + one + 5)
est += 60 * (2 + 3 * len(CFG['folds']))           # no-learning baseline and the summary's bootstraps
print(f'smoke test PASS ({time.time() - t_all:.0f} s). Everything needs about {est / 60:.0f} min (finished runs are skipped).')
REPORT['estimate_min'] = round(est / 60)"""

MD_RUNS = """## The runs
Seed 0 first (the existing models, re-scored: a quick check that the copied models and data are right), then seeds 1–4, seed by seed. One line per finished run. If it stops, Run All Cells again: finished runs are skipped."""

C_MAIN = """# 8. Seed 0 (re-scored) and seeds 1-4 (trained); finished runs are loaded and skipped
RUNS = []
def saved(path):
    if path.exists():
        r = json.loads(path.read_text())
        if r.get('v14_hash') == V14_HASH and r.get('code_version') == streamlut.__version__:
            return r
    return None
for mc in MODELS:
    for f in CFG['folds']:
        path = ROOT / f"w6b/runs/fold{f}_{mc['label']}_s0.json"
        r = saved(path)
        if r is None:
            print(f"{mc['label']} | fold {f} | seed 0: scoring the saved model ...", flush=True)
            r = rescore0(f, mc)
            path.write_text(json.dumps(pilot_np.jsonable(r)))
        RUNS.append(r)
        print(line(r), flush=True)
bad = [f"{r['label']} fold {r['fold']}" for r in RUNS if not r['s0_check']['ok']]
print('seed-0 check:', 'all as in Weeks 5c/5d' if not bad else 'DIFFERENT for ' + ', '.join(bad) + ' (see the lines above)')
for seed in CFG['seeds']:
    for mc in MODELS:
        for f in CFG['folds']:
            path = ROOT / f"w6b/runs/fold{f}_{mc['label']}_s{seed}.json"
            r = saved(path)
            if r is None:
                print(f"{mc['label']} | fold {f} | seed {seed}: training ...", flush=True)
                r = run_one(f, mc, seed)
            RUNS.append(r)
            print(line(r), flush=True)
print(f'{len(RUNS)} runs done')"""

C_INT = """# 9. S3: the FPGA's integer decision stage against the float one (LUT models, every seed and fold)
import pandas as pd
rows = []
for r in RUNS:
    if r['label'] not in LUT:
        continue
    row = dict(model=r['label'], seed=r['seed'], fold=r['fold'])
    for task in ('binary', 'three'):
        row[f'{task} float'] = r[task]['test']['macro_f1']
        row[f'{task} int'] = r[f'{task}_int']['test']['macro_f1']
        row[f'{task} decisions changed'] = r['int_vs_float'][task]['differ']
    rows.append(row)
INT = pd.DataFrame(rows)
dmax = float(max((INT['binary int'] - INT['binary float']).abs().max(), (INT['three int'] - INT['three float']).abs().max()))
changed = int(INT['binary decisions changed'].sum() + INT['three decisions changed'].sum())
total = int(sum(r['int_vs_float'][t]['samples'] for r in RUNS if r['label'] in LUT for t in ('binary', 'three')))
S3 = dict(max_abs_f1_change=dmax, decisions_changed=changed, samples=total, moved=bool(dmax > 1e-3),
          table=INT.round(6).to_dict('records'))
print(f'S3: the integer stage changes {changed:,} of {total:,} decisions ({100 * changed / max(total, 1):.4f} %); '
      f'largest test-F1 change {dmax:.5f} -> ' + ('some F1 moved by more than 0.001: the integer numbers are reported'
                                                  if S3['moved'] else 'no F1 moves by more than 0.001'))
display(INT.groupby('model')[['binary float', 'binary int', 'three float', 'three int']].mean().round(4))"""

C_BASE = """# 10. S4: the no-learning baseline (6 detectors: RMS, envelope mean or kurtosis x one threshold or one per speed)
BASE = []
for f in CFG['folds']:
    path = ROOT / f'w6b/runs/baseline_fold{f}.json'
    r = saved(path)
    if r is not None:
        BASE += r['detectors']
        continue
    t0 = time.time()
    d = DATA[f]
    thr = pilot_np.baseline_thresholds(d['train'], d['side'])
    ftv = [pilot_np.window_features(e['x']) for e in d['val']]
    ftt = [pilot_np.window_features(e['x']) for e in d['test']]
    dets = []
    for feat in pilot_np.BASE_FEATURES:
        for var in pilot_np.BASE_VARIANTS:
            vs = [pilot_np.baseline_scores(None, thr, feat, var, sp, ft=ft) for ft, sp in zip(ftv, d['val_speed'])]
            ts = [pilot_np.baseline_scores(None, thr, feat, var, sp, ft=ft) for ft, sp in zip(ftt, d['test_speed'])]
            ev = pilot_np.evaluate_run_v14(vs, d['val_bin'], ts, d['test_bin'], P=P, n_classes=2, group_of=GROUP, light=True)
            dets.append(dict(fold=f, label=f'{feat}/{var}', feature=feat, variant=var, thresholds=thr[feat], binary=ev))
            print(f"fold {f} | {feat:4s} / {var:5s}: healthy-vs-damaged F1 {ev['test']['macro_f1']:.3f} "
                  f"(training balanced accuracy {thr[feat]['one']['bal_acc']:.3f} with one threshold)", flush=True)
    del ftv, ftt
    path.write_text(json.dumps(pilot_np.jsonable(dict(detectors=dets, v14_hash=V14_HASH, code_version=streamlut.__version__,
                                                       seconds=round(time.time() - t0, 1)))))
    BASE += dets
BLAB = [f'{a}/{b}' for a in pilot_np.BASE_FEATURES for b in pilot_np.BASE_VARIANTS]
BTAB = pd.DataFrame([{'detector': x['label'], 'fold': x['fold'], 'F1': x['binary']['test']['macro_f1']} for x in BASE]) \\
    .pivot(index='detector', columns='fold', values='F1').loc[BLAB]
BTAB['mean'] = BTAB.mean(axis=1)
BEST = BTAB['mean'].idxmax()
print(f'\\nNo-learning detectors, healthy vs damaged F1 per fold (v1.4); the best on test is {BEST}:')
display(BTAB.round(3))"""

C_SUMMARY = """# 11. Summary and the questions S1-S4 (a few minutes of bootstrap)
SEEDS = [0] + CFG['seeds']
FOLDS = CFG['folds']
by = {(r['label'], r['seed'], r['fold']): r for r in RUNS}
def view(r):
    \"\"\"The numbers the hardware produces: the integer stage for LUT models, the float stage for the CNN.\"\"\"
    return dict(binary=r.get('binary_int', r['binary']), three=r.get('three_int', r['three']))
RS = {mc['label']: [{f: view(by[(mc['label'], s, f)]) for f in FOLDS} for s in SEEDS] for mc in MODELS}
LABS = [mc['label'] for mc in MODELS]

rows = []
for lab in LABS:
    for task, name in (('binary', 'healthy vs damaged'), ('three', '3 classes')):
        per = np.array([[RS[lab][i][f][task]['test']['macro_f1'] for f in FOLDS] for i in range(len(SEEDS))])
        ci = pilot_np.bearing_bootstrap(RS[lab], task=task, n_boot=P['n_boot'])
        rows.append({'model': lab, 'task': name, 'F1 (5 seeds)': per.mean(), 'CI low': ci['ci'][0], 'CI high': ci['ci'][1],
                     'sd over seeds': per.mean(axis=1).std(ddof=1), **{f'fold {f}': per[:, j].mean() for j, f in enumerate(FOLDS)},
                     **{f'seed {s}': per[i].mean() for i, s in enumerate(SEEDS)}})
TABLE = pd.DataFrame(rows).set_index(['model', 'task'])
print('Test F1, mean over 5 seeds and 3 folds (LUT models at the integer stage); 95 % CI over bearings and seeds:')
display(TABLE.round(3))

# S1: every unseen healthy bearing read correctly (recall >= 0.9), per model, fold and seed
ok = CFG['healthy_recall_ok']
S1, rows = {}, []
for lab in LABS:
    S1[lab] = {}
    for f in FOLDS:
        g3 = RS[lab][0][f]['three']['test_diag']['groups']
        hb = sorted(g for g, v in g3.items() if v['true'] == 0)
        rec = {g: [RS[lab][i][f]['binary']['test_diag']['groups'][g]['recall'] for i in range(len(SEEDS))] for g in hb}
        n_ok = int(sum(all(rec[g][i] >= ok for g in hb) for i in range(len(SEEDS))))
        S1[lab][str(f)] = dict(bearings=hb, recall=rec, seeds_all_ok=n_ok)
        rows += [{'model': lab, 'fold': f, 'bearing': g, **{f'seed {s}': rec[g][i] for i, s in enumerate(SEEDS)}} for g in hb]
print(f'\\nS1: unseen healthy bearings, healthy-vs-damaged recall per seed (>= {ok} = read correctly):')
display(pd.DataFrame(rows).set_index(['fold', 'bearing', 'model']).sort_index().round(2))
for lab in LABS:
    print(f"  {lab:5s} seeds (of {len(SEEDS)}) with every healthy test bearing read correctly: "
          + ', '.join(f"fold {f} {S1[lab][str(f)]['seeds_all_ok']}" for f in FOLDS))

# S2: the 2 x 2 comparisons and the envelope's effect, bearing-and-seed CIs
PAIRS = [('C-S', 'E-S'), ('Cenv', 'Eenv'), ('C-S', 'Eenv'), ('Cenv', 'E-S'), ('Cenv', 'C-S'), ('Eenv', 'E-S')]
S2 = {}
print('\\nS2 (a minus b; 95 % CI over bearings and seeds; * = excludes 0):')
for a, b in PAIRS:
    S2[f'{a} - {b}'] = {}
    for task, name in (('binary', 'healthy vs damaged'), ('three', '3 classes')):
        c = pilot_np.bearing_bootstrap(RS[a], RS[b], task=task, n_boot=P['n_boot'])
        S2[f'{a} - {b}'][task] = c
        print(f"  {a:5s} - {b:5s} {name:18s} {c['point']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]{' *' if c['excludes_0'] else '  '}"
              f" | per fold {', '.join(f'{v:+.3f}' for v in c['per_fold'])}")

# S4: the LUT models against the best no-learning detector (chosen on test, which favours the detector)
BR = [{f: next(x for x in BASE if x['label'] == BEST and x['fold'] == f) for f in FOLDS}]
S4 = dict(best=BEST, table=BTAB.round(6).reset_index().to_dict('records'))
print(f'\\nS4 (healthy vs damaged; a minus the best no-learning detector, {BEST}):')
for lab in ('C-S', 'Cenv'):
    c = pilot_np.bearing_bootstrap(RS[lab], BR, task='binary', n_boot=P['n_boot'])
    S4[lab] = c
    print(f"  {lab:5s} - {BEST}: {c['point']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]{' *' if c['excludes_0'] else ''}"
          f" | per fold {', '.join(f'{v:+.3f}' for v in c['per_fold'])}")
QUESTIONS = dict(S1=S1, S2=S2, S3={k: v for k, v in S3.items() if k != 'table'}, S4=S4)"""

C_PLOT = """# 12. Figure: healthy-vs-damaged F1 per seed (left) and the unseen healthy bearings (right)
import matplotlib.pyplot as plt
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
COL = {'C-S': '#f47230', 'Cenv': '#f47230', 'E-S': '#00b894', 'Eenv': '#00b894'}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
for i, lab in enumerate(LABS):
    per = np.array([[RS[lab][k][f]['binary']['test']['macro_f1'] for f in FOLDS] for k in range(len(SEEDS))])
    for j, f in enumerate(FOLDS):
        ax.plot(np.full(len(SEEDS), i - 0.2 + 0.2 * j), per[:, j], 'o', ms=4, alpha=0.6, mew=1, color=COL[lab],
                mfc=COL[lab] if 'env' not in lab else 'white')
    row = TABLE.loc[(lab, 'healthy vs damaged')]
    ax.errorbar([i + 0.35], [row['F1 (5 seeds)']], yerr=[[row['F1 (5 seeds)'] - row['CI low']], [row['CI high'] - row['F1 (5 seeds)']]],
                fmt='D', color=COL[lab], ms=7, capsize=3)
ax.set_xticks(range(len(LABS)))
ax.set_xticklabels(LABS, color=INK)
ax.set_ylabel('healthy-vs-damaged F1 (test)', color=INK)
ax.set_title('Per seed: folds 0, 1, 2 left to right; mean with 95 % CI (diamond)', color=INK, loc='left', fontsize=10)
ax = axes[1]
hb = [(f, g) for f in FOLDS for g in S1[LABS[0]][str(f)]['bearings']]
for i, lab in enumerate(LABS):
    for j, (f, g) in enumerate(hb):
        rec = S1[lab][str(f)]['recall'][g]
        x = j + (i - 1.5) * 0.18
        ax.plot([x] * len(rec), rec, 'o', ms=3.5, alpha=0.7, color=COL[lab], mfc=COL[lab] if 'env' not in lab else 'white')
ax.axhline(CFG['healthy_recall_ok'], color=INK2, lw=1, ls='--')
ax.set_xticks(range(len(hb)))
ax.set_xticklabels([f'{g}\\nfold {f}' for f, g in hb], color=INK, fontsize=8)
ax.set_ylabel('recall of the healthy bearing (per seed)', color=INK)
ax.set_title('Unseen healthy bearings: C-S, Cenv, E-S, Eenv left to right', color=INK, loc='left', fontsize=10)
for ax in axes:
    ax.grid(True, axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(ROOT / 'w6b/pu_w6b_seeds.png', dpi=150)
plt.show()"""

C_REPORT = """# 13. Save the report and send it back
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), runs=RUNS, baseline=BASE, questions=QUESTIONS,
              table=TABLE.round(6).reset_index().to_dict('records'), integer_stage=S3)
(ROOT / 'w6b/w6b_report.json').write_text(json.dumps(pilot_np.jsonable(REPORT)))
short = {k: {t: round(v[t]['point'], 3) for t in ('binary', 'three')} for k, v in S2.items()}
print(json.dumps(dict(gpu=REPORT['gpu'], s0_check_ok=not bad, S2=short, S3_moved=S3['moved'], S4_best=BEST,
                      S4={lab: round(S4[lab]['point'], 3) for lab in ('C-S', 'Cenv')}), indent=1))
print('\\nSaved', ROOT / 'w6b/w6b_report.json', '- send this file back.')"""

C_DONE = """# 14. Done
print('Week 6b finished. Send back', ROOT / 'w6b/w6b_report.json', '(JupyterLab: right-click it -> Download).')"""

MD_NEXT = """## Next
Send `w6b/w6b_report.json`. With it:
- the Paderborn comparison gets 5 seeds and CIs over bearings and seeds;
- the integer decision stage is confirmed (or its numbers replace the float ones);
- the paper can answer "do you need a network at all?"."""


def cells():
    out = [("markdown", MD_INTRO, ""), ("code", C_PIP, "local"), ("code", C_SETUP, "local"), ("markdown", MD_CODE, "")]
    for name in PACKAGE:
        body = (HERE / "streamlut" / name).read_text()
        out.append(("code", "%%writefile {CODE}/" + name + "\n" + body, f"write:{name}"))
    out += [("code", C_IMPORT, ""), ("markdown", MD_DATA, ""), ("code", C_DATA, ""), ("code", C_CONFIG, ""),
            ("code", C_RUNONE, ""), ("code", C_SMOKE, ""), ("markdown", MD_RUNS, ""), ("code", C_MAIN, ""),
            ("code", C_INT, ""), ("code", C_BASE, ""), ("code", C_SUMMARY, ""), ("code", C_PLOT, ""),
            ("code", C_REPORT, ""), ("code", C_DONE, ""), ("markdown", MD_NEXT, "")]
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_w6b_seeds_local.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
