"""Builds paper2_w5d_physics.ipynb (Week 5d: can a streamed LUT network name the fault type on
unseen real bearings? A multiplier-free envelope front end and the speed bit, training on the
artificial-damage bearings too, learned delays tested against the bearing's fault periods, and
learned per-layer delays with the memory cost) from streamlut/.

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

MD_INTRO = """# StreamLUT — Week 5d: naming the fault type, and learned delays that find the fault periods

**Before you start:** Weeks 3, 4 and 5b must have finished. This notebook reads `w3/`, `pu/b16k/` (the artificial-damage bearings that Week 3 prepared), `w4/models/` and `w5b/models/` in `MyDrive/streamlut/`. Week 5c can run before, during or after it: if Week 5c has not finished, cell 9 scores the three reference models itself (about 10 minutes more).
- Choose Runtime → Change runtime type → **T4 GPU** → Save. Then Runtime → **Run all**.
- **Time:** about 4 to 4½ hours for 27 training runs. Cell 7b prints an estimate after a smoke test. You can stop and continue another day: every finished run is saved in Drive (`w5d/`), and **Run all** skips it.
- The runs go config by config, most important first, so if you must stop early the main questions are already answered.
- The last cell disconnects the runtime.

**Why:** two weak points of the paper so far.
1. The models detect damage on unseen real bearings, but cannot say whether it is an inner-race (IR) or an outer-race (OR) fault (3-class F1 about 0.4–0.55).
2. If the best model is C (fixed taps), the method's novelty is thin.

**What changes (the same for every model; everything else as in Weeks 4–5):**
- **env** — a physics front end. The first layer may also read 32 thermometer bits of a multiplier-free envelope, e[t] = |x[t] − x[t−1]| summed over the last 16 samples (1 ms; it makes each impact stand out), and **one speed bit** (1 at 900 rpm). The speed comes from the drive in practice. On the FPGA the envelope is one subtractor, one absolute value, a 16-deep delay line and one running sum: no multiplier.
- **art** — training also uses Paderborn's 12 artificial-damage bearings (5 IR, 7 OR). Validation and test stay real bearings only. Front-end thresholds come from the real training bearings only.
- Evaluation **v1.4**, frozen (256-ms running average, then argmax), for both tasks: healthy vs damaged, and the 3 classes.

**Runs (size S, 3 folds, 4,000 steps each, in this order):** Cenv-art, Fenv-art, Cenv, Fenv, C-art, Eenv-art, D0.16, Eenv, E-art.
- C = fixed dilated taps (as Week 4's C-S). E = the CNN. F = flat network over all 683 delays with the memory cost (λ = 0.16, as Week 5b's Fd0.16). D0.16 = learned taps at every layer with the memory cost.
- References (no training): C-S and E-S (Week 4) and Fd0.16 (Week 5b).

**Questions, fixed before the first run:**
- **Q1 (fault type):** of the two LUT models with every advantage, Cenv-art and Fenv-art, the one with the higher 3-class F1 on **validation** is the selected model (no test data used; a tie goes to Cenv-art). The claim "names the fault type on unseen bearings" needs its test 3-class F1 ≥ 0.80 on average and ≥ 0.60 in every fold. Also: it vs C-S, paired.
- **Q2 (no loss on the main task):** the selected model vs C-S, healthy vs damaged: the pooled 95 % CI's lower end must be above −0.02.
- **Q3 (learned delays find the fault periods):** Fenv-art's learned envelope delays sit within ±3 % of a bearing fault period (or a multiple) more often than chance, p < 0.01 (local null; 3 folds pooled). Fenv is the replication; the raw-bit delays of the same models and Fd0.16 are the controls.
- **Q4 (learned per-layer delays):** D0.16 is not worse than C-S (lower CI end > −0.02) and cheaper in LUT+SRL.
- **Q5 (CNN with the same advantages):** Eenv-art vs the selected model, both tasks (reported, no threshold).

**At the end, send back `w5d/w5d_report.json`.**"""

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
for d in ('code/streamlut', 'w5d/runs', 'w5d/models'):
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
- `pilot_np.py` gains the front end (envelope, speed bit), its hardware cost, and the fault-period test.
- `models.py` gains the front end in every model, and re-scores saved models with it."""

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

MD_DATA = """## Data
Real bearings as in Weeks 3–5. The artificial-damage bearings are quantized with each fold's full scale, so they look like the real ones through the same ADC."""

C_LOAD = """# 5. Load the Week 3 data and the artificial-damage bearings; front-end settings from the real training bearings only
W3, W4, W5B = ROOT / 'w3', ROOT / 'w4', ROOT / 'w5b'
w3rep = json.loads((W3 / 'w3_report.json').read_text())
assert w3rep['data_version'] == pu.DATA_VERSION, f"data {w3rep['data_version']} != {pu.DATA_VERSION}"
assert w3rep['protocol_pu_hash'] == protocol.protocol_hash(P), 'the Paderborn protocol changed since Week 3'
folds = {int(k): v for k, v in json.loads((W3 / 'pu_folds.json').read_text()).items()}
ART = [b for c in pu.FAULTS for b in pu.ARTIFICIAL[c]]
missing = [b for b in ART if not (ROOT / 'pu/b16k' / f'{b}.npz').exists()]
assert not missing, f'artificial-damage bearings missing from pu/b16k (Week 3 prepares them): {missing}'
ART_SIG = {}
for b in ART:
    z = np.load(ROOT / 'pu/b16k' / f'{b}.npz')
    ART_SIG[b] = {s: z[s] for s in sorted(z.files)}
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
    art, art_side, clip = {}, {}, []
    for b in ART:
        c = pu.CLS_IDX[pu.class_of(b)]
        for s, sig in ART_SIG[b].items():
            code = cwru.quantize12(sig, folds[f]['full_scale'])
            clip.append(float(np.mean(np.abs(code) >= 2047)))
            art.setdefault(c, []).append(code)
            art_side.setdefault(c, []).append(pilot_np.speed_bit(pu.parse_stem(s)[0]))
    val = pu.load_streams(W3 / f'pu_streams_fold{f}_val.npz')
    test = pu.load_streams(W3 / f'pu_streams_fold{f}_test.npz')
    assert len(val) == P['episodes_val'] and len(test) == P['episodes_test']
    assert all('cond' in e for e in val + test), 'the streams need their operating condition (Week 3 saves it)'
    allc = np.concatenate([c for cs in train.values() for c in cs])
    env = np.concatenate([pilot_np.envelope_np(c) for cs in train.values() for c in cs])
    DATA[f] = dict(train=train, side=side, art=art, art_side=art_side, val=val, test=test,
                   thr=pilot_np.thermometer_thresholds([allc], 32), scale=float(allc.astype(np.float64).std()),
                   thr_env=pilot_np.thermometer_thresholds([env], 32), scale_env=float(env.astype(np.float64).std()),
                   val_bin=[pilot_np.binary_episode(e) for e in val], test_bin=[pilot_np.binary_episode(e) for e in test],
                   val_speed=[pilot_np.speed_bit(e['cond']) for e in val], test_speed=[pilot_np.speed_bit(e['cond']) for e in test],
                   art_clipped=float(np.mean(clip)))
    del allc, env
    n = lambda dd: [len(dd.get(c, [])) for c in (0, 1, 2)]
    print(f"fold {f}: training measurements (H, IR, OR) real {n(train)} + artificial {n(art)} | "
          f"{len(val)} validation and {len(test)} test episodes | artificial samples clipped "
          f"{100 * DATA[f]['art_clipped']:.3f} % | envelope thresholds {DATA[f]['thr_env'][0]:.0f} ... {DATA[f]['thr_env'][-1]:.0f}")
del ART_SIG
REPORT['data_version'] = pu.DATA_VERSION
REPORT['data'] = {str(f): dict(train_real=[len(d['train'].get(c, [])) for c in (0, 1, 2)],
                               train_art=[len(d['art'].get(c, [])) for c in (0, 1, 2)], art_clipped=d['art_clipped'],
                               thr_env=d['thr_env'].tolist(), scale_env=d['scale_env']) for f, d in DATA.items()}"""

C_CONFIG = """# 6. The runs, fixed before the first one (size S, 4,000 steps, most important first)
TR = pilot_np.TRAIN_PU
R = pilot_np.receptive_field()
CFG = dict(steps=TR['steps'], per_class=TR['per_class'], out_len=TR['out_len'], seed=TR['seed'], hop=TR['hop'],
           win_per_crop=4, lr_dwn=TR['lr_dwn'], lr_cnn=TR['lr_cnn'], milestones=list(TR['milestones']),
           decay_every=50, decay_start=0.1, chunk=16384, folds=sorted(DATA))
RUNS_CFG = [dict(label='Cenv-art', kind='C', fe='phys', art=True, lam=0.0),
            dict(label='Fenv-art', kind='F', fe='phys', art=True, lam=0.16),
            dict(label='Cenv', kind='C', fe='phys', art=False, lam=0.0),
            dict(label='Fenv', kind='F', fe='phys', art=False, lam=0.16),
            dict(label='C-art', kind='C', fe='raw', art=True, lam=0.0),
            dict(label='Eenv-art', kind='E', fe='phys', art=True, lam=0.0),
            dict(label='D0.16', kind='D', fe='raw', art=False, lam=0.16),
            dict(label='Eenv', kind='E', fe='phys', art=False, lam=0.0),
            dict(label='E-art', kind='E', fe='raw', art=True, lam=0.0)]
REFS = [dict(label='C-S', src='w4', stem='C-S', how='stream'), dict(label='E-S', src='w4', stem='E-S', how='cnn'),
        dict(label='Fd0.16', src='w5b', stem='Fd0.16', how='stream')]
WHAT = {'C': 'C (fixed dilated taps)', 'E': 'E (CNN)', 'F': 'F (flat, all 683 delays, memory cost)', 'D': 'D (learned taps per layer, memory cost)'}
for rc in RUNS_CFG:
    print(f"  {rc['label']:9s} {WHAT[rc['kind']]}, front end: {'raw + envelope + speed' if rc['fe'] == 'phys' else 'raw'}, "
          f"training: {'real + artificial' if rc['art'] else 'real'}" + (f", lambda {rc['lam']}" if rc['lam'] else ''))
print(f"{len(RUNS_CFG)} configs x {len(CFG['folds'])} folds; references: {', '.join(x['label'] for x in REFS)}")
REPORT['cfg'] = dict(CFG, runs=RUNS_CFG, refs=REFS, fe_phys=pilot_np.FE_PHYS, fe_cost=pilot_np.FE_COST)"""

C_RUNONE = """# 7a. One run: train -> integer model -> scores per sample (with the speed bit) -> v1.4 (healthy vs damaged, and 3 classes)
GROUP = lambda rid: pu.parse_rid(rid)[0]
FE = {'phys': pilot_np.FE_PHYS, 'raw': pilot_np.FE_RAW}


def crop_len(kind, model_R):
    return model_R + (CFG['win_per_crop'] - 1) * CFG['hop'] if kind == 'F' else model_R - 1 + CFG['out_len']


def layers_of(ex):
    return [dict(mapping=L['mapping'], delays=tuple(L['delays']), n_src=L['n_src'],
                 width=np.asarray(L['mapping']).shape[0]) for L in ex['layers']]


def evaluate(f, scorer, n_val=None, n_test=None):
    d = DATA[f]
    t0 = time.time()
    sc = lambda e, sp: models.stream_scores(scorer, e['x'], chunk=CFG['chunk'], device=DEVICE, speed=sp)
    vs = [sc(e, sp) for e, sp in zip(d['val'][:n_val], d['val_speed'])]
    ts = [sc(e, sp) for e, sp in zip(d['test'][:n_test], d['test_speed'])]
    t1 = time.time()
    binary = pilot_np.evaluate_run_v14([pilot_np.binary_scores(s) for s in vs], d['val_bin'][:n_val],
                                       [pilot_np.binary_scores(s) for s in ts], d['test_bin'][:n_test],
                                       P=P, n_classes=2, group_of=GROUP)
    three = pilot_np.evaluate_run_v14(vs, d['val'][:n_val], ts, d['test'][:n_test], P=P, n_classes=3, group_of=GROUP)
    return binary, three, t1 - t0, time.time() - t1


def run_one(f, rc, steps=None, n_val=None, n_test=None, save=True):
    d = DATA[f]
    t0 = time.time()
    steps = steps or CFG['steps']
    fe = FE[rc['fe']]
    kw = dict(delays=tuple(range(R))) if rc['kind'] == 'F' else {}
    model = models.build(rc['kind'], 'S', d['thr'], scale=d['scale'], seed=CFG['seed'], n_classes=3,
                         sizes=pilot_np.SIZES_PU, hop=CFG['hop'], fe=fe, thr_env=d['thr_env'] if fe['env'] else None,
                         scale_env=d['scale_env'], **kw)
    dec = None if rc['kind'] == 'E' else models.TapDecay(model, rc['lam'], every=CFG['decay_every'],
                                                          start=int(CFG['decay_start'] * steps))
    recs = {c: list(d['train'][c]) + (list(d['art'].get(c, [])) if rc['art'] else []) for c in sorted(d['train'])}
    side = {c: list(d['side'][c]) + (list(d['art_side'].get(c, [])) if rc['art'] else []) for c in sorted(d['train'])}
    sampler = pilot_np.CropSampler(recs, crop_len(rc['kind'], model.R), CFG['per_class'], seed=1000 + f, side_by_class=side)
    torch.cuda.reset_peak_memory_stats()
    curve, t_train = models.train_model(model, sampler, steps, CFG['lr_cnn'] if rc['kind'] == 'E' else CFG['lr_dwn'],
                                        CFG['milestones'], device=DEVICE, seed=CFG['seed'], verbose=save, after_step=dec)
    gpu_mb = torch.cuda.max_memory_allocated() / 2 ** 20
    if rc['kind'] == 'E':
        ex, scorer, cost = None, model, models.model_cost(model)
    else:
        ex = models.export_dwn(model, MSB)
        cost = pilot_np.dwn_cost(layers_of(ex), fe=ex['fe'])
        scorer = models.IntDWN(ex)
    binary, three, t_score, t_eval = evaluate(f, scorer, n_val, n_test)
    out = dict(fold=f, label=rc['label'], kind=rc['kind'], fe=rc['fe'], art=rc['art'], lam=rc['lam'], steps=steps,
               cost=cost, R=int(model.R), n_train=[len(recs[c]) for c in sorted(recs)], train_curve=curve,
               decay_log=dec.log if dec else [], train_s=round(t_train, 1), score_s=round(t_score, 1),
               eval_s=round(t_eval, 1), total_s=round(time.time() - t0, 1), gpu_peak_mb=round(gpu_mb),
               binary=binary, three=three, v14_hash=V14_HASH, code_version=streamlut.__version__)
    if rc['kind'] == 'E':
        out['cnn'] = dict(scale=d['scale'], scale_env=d['scale_env'], fe=fe)
    if save:
        name = f"fold{f}_{rc['label']}"
        if ex is None:
            torch.save(model.state_dict(), ROOT / f'w5d/models/{name}.pt')
        else:
            pilot_np.save_export(ROOT / f'w5d/models/{name}_int.npz', ex)
        (ROOT / f'w5d/runs/{name}.json').write_text(json.dumps(pilot_np.jsonable(out)))
    del model, scorer
    torch.cuda.empty_cache()
    return out


def line(r):
    b, t, c = r['binary'], r['three'], r['cost']
    hw = f"LUT+SRL {c['lut_eq']:,}" if c.get('kind') == 'dwn' else f"{c.get('macs_per_sample', 0):,} MAC/sample"
    loss = f" | loss {r['train_curve'][-1][1]:.3f}" if r.get('train_curve') else ''
    rec = ' / '.join(f'{x:.2f}' for x in t['test_recall_per_class'])
    return (f"{r['label']:9s} fold {r['fold']} | 3-class F1 {t['test']['macro_f1']:.3f} (recall H/IR/OR {rec}) | "
            f"healthy-vs-damaged F1 {b['test']['macro_f1']:.3f} | delay {1000 * b['test']['any_median_delay_s']:.0f} ms | "
            f"FA/h {b['test']['fa_per_h']:.0f} | {hw}{loss} | {r.get('total_s', 0):.0f} s")"""

C_SMOKE = """# 7b. Smoke test: each kind of run for 20 steps on fold 0 with 2 + 2 episodes (nothing saved), then a time estimate
t_all, est = time.time(), 0.0
f0 = CFG['folds'][0]
n_fold = {f: sum(len(e['x']) for e in DATA[f]['val'] + DATA[f]['test']) for f in CFG['folds']}
n_eps = {f: len(DATA[f]['val']) + len(DATA[f]['test']) for f in CFG['folds']}
seen = {}
for rc in RUNS_CFG:
    key = (rc['kind'], rc['fe'], rc['lam'] > 0)
    if key not in seen:
        r = run_one(f0, rc, steps=20, n_val=2, n_test=2, save=False)
        n_s = sum(len(e['x']) for e in DATA[f0]['val'][:2] + DATA[f0]['test'][:2])
        seen[key] = (r['train_s'] / 20, r['score_s'] / max(n_s, 1), r['eval_s'] / 4)
        print(f"smoke {rc['label']:9s}: {1000 * seen[key][0]:6.0f} ms/step | scoring {1e6 * seen[key][1]:.2f} us/sample | "
              f"evaluation {seen[key][2]:.1f} s/episode | GPU peak {r['gpu_peak_mb']:,} MB")
    per_step, per_sample, per_ep = seen[key]
    est += sum(per_step * CFG['steps'] + per_sample * n_fold[f] + per_ep * n_eps[f] + (40 if rc['lam'] else 10)
               for f in CFG['folds'])
print(f'smoke test PASS ({time.time() - t_all:.0f} s). All runs need about {est / 60:.0f} min (finished runs are skipped).')
REPORT['estimate_min'] = round(est / 60)"""

MD_RUNS = """## The runs
One line per finished run, config by config. If Colab disconnects, or if you stop it, choose Run all again: finished runs are skipped."""

C_MAIN = """# 8. All runs, config by config (most important first); finished runs are loaded from Drive and skipped
RUNS = []
for rc in RUNS_CFG:
    for f in CFG['folds']:
        path = ROOT / f"w5d/runs/fold{f}_{rc['label']}.json"
        if path.exists():
            r = json.loads(path.read_text())
            if r.get('v14_hash') == V14_HASH and r.get('code_version') == streamlut.__version__:
                RUNS.append(r)
                print('saved:', line(r))
                continue
        print(f"{rc['label']} | fold {f}: training ...", flush=True)
        r = run_one(f, rc)
        RUNS.append(r)
        print(line(r), flush=True)
print(f'{len(RUNS)} runs done')"""

C_REFS = """# 9. References under v1.4: C-S and E-S (Week 4) and Fd0.16 (Week 5b), from Week 5c if it has finished, else scored here
def score_ref(f, ref):
    d = DATA[f]
    folder = (W4 if ref['src'] == 'w4' else W5B) / 'models'
    if ref['how'] == 'cnn':
        m = models.build('E', ref['stem'].split('-')[1], None, scale=d['scale'], n_classes=3, sizes=pilot_np.SIZES_PU)
        m.load_state_dict(torch.load(folder / f"fold{f}_{ref['stem']}.pt", map_location=DEVICE, weights_only=True))
        cost = models.model_cost(m)
    else:
        ex = pilot_np.load_export(folder / f"fold{f}_{ref['stem']}_int.npz")
        m, cost = models.IntDWN(ex), pilot_np.dwn_cost(layers_of(ex), fe=ex['fe'])
    binary, three, t_score, t_eval = evaluate(f, m, None, None)
    del m
    torch.cuda.empty_cache()
    return dict(fold=f, label=ref['label'], source=f"{ref['src']}:{ref['stem']}", scoring=ref['how'], cost=cost,
                score_s=round(t_score, 1), eval_s=round(t_eval, 1), binary=binary, three=three,
                v14_hash=V14_HASH, code_version=streamlut.__version__)


REF_RUNS, REF_FROM = [], {}
for ref in REFS:
    for f in CFG['folds']:
        r, src = None, None
        for p, where in ((ROOT / f"w5c/runs/fold{f}_{ref['label']}.json", 'w5c'),
                         (ROOT / f"w5d/runs/ref_fold{f}_{ref['label']}.json", 'w5d')):
            if p.exists():
                x = json.loads(p.read_text())
                if x.get('v14_hash') == V14_HASH:
                    r, src = x, where
                    break
        if r is None:
            print(f"{ref['label']} fold {f}: not in Week 5c, scoring it here ...", flush=True)
            r, src = score_ref(f, ref), 'scored here'
            (ROOT / f"w5d/runs/ref_fold{f}_{ref['label']}.json").write_text(json.dumps(pilot_np.jsonable(r)))
        REF_RUNS.append(r)
        REF_FROM[f"{ref['label']}:{f}"] = src
        print(f'[{src}]', line(r))"""

C_SUMMARY = """# 10. Summary and the pre-registered questions Q1, Q2, Q4, Q5 (Q3 is in the next cell); about 5 minutes of bootstrap
import pandas as pd
LABELS = [rc['label'] for rc in RUNS_CFG]
ALL = ['C-S', 'Cenv', 'C-art', 'Cenv-art', 'E-S', 'Eenv', 'E-art', 'Eenv-art', 'Fd0.16', 'Fenv', 'Fenv-art', 'D0.16']
by = {(r['fold'], r['label']): r for r in RUNS + REF_RUNS}
FOLDS = CFG['folds']
def fmean(lab, get):
    v = [get(by[(f, lab)]) for f in FOLDS]
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else float('nan')
cols = {'3-class F1': lambda r: r['three']['test']['macro_f1'], '3-class no stage': lambda r: r['three']['test_raw']['macro_f1'],
        'recall H': lambda r: r['three']['test_recall_per_class'][0], 'recall IR': lambda r: r['three']['test_recall_per_class'][1],
        'recall OR': lambda r: r['three']['test_recall_per_class'][2],
        'F1': lambda r: r['binary']['test']['macro_f1'], 'F1 no stage': lambda r: r['binary']['test_raw']['macro_f1'],
        'fault delay ms': lambda r: 1000 * r['binary']['test']['any_median_delay_s'],
        'fault missed': lambda r: r['binary']['test']['any_miss_rate'], 'FA/h': lambda r: r['binary']['test']['fa_per_h'],
        'LUT+SRL': lambda r: r['cost'].get('lut_eq', float('nan')), 'MAC/sample': lambda r: r['cost'].get('macs_per_sample', float('nan')),
        'final loss': lambda r: r['train_curve'][-1][1] if r.get('train_curve') else float('nan')}
SUMMARY = pd.DataFrame([{'model': lab, **{c: fmean(lab, g) for c, g in cols.items()}} for lab in ALL]).set_index('model')
print('Test, mean of 3 folds; v1.4 decision stage (256-ms running average, then argmax). F1 = healthy vs damaged.')
display(SUMMARY.round(3))
print('3-class F1 per fold:')
display(pd.DataFrame([{'model': r['label'], 'fold': r['fold'], 'F1': r['three']['test']['macro_f1']} for r in RUNS + REF_RUNS])
        .pivot(index='model', columns='fold', values='F1').loc[ALL].round(3))

def as_run(r, name, raw, task):
    t = r[task]
    return dict(fold=r['fold'], model=name, size='S', test=t['test_raw' if raw else 'test'],
                episode_stats=t['episode_stats_raw' if raw else 'episode_stats'], clusters=t['clusters'])
def compare(a, b, task='binary'):
    out = {}
    for raw in (False, True):
        runs = []
        for f in FOLDS:
            runs += [as_run(by[(f, a)], a, raw, task), as_run(by[(f, b)], b, raw, task)]
        out['no_stage' if raw else 'v14'] = pilot_np.paired_compare(runs, (a, 'S'), (b, 'S'), n_boot=P['n_boot'])
    return out
def show(c, title):
    for key in ('v14', 'no_stage'):
        pl = c[key]['pooled']
        print(f"  {title:34s} [{'v1.4' if key == 'v14' else 'no stage'}]: {pl['point']['macro_f1']:+.3f} "
              f"[{pl['ci']['macro_f1'][0]:+.3f}, {pl['ci']['macro_f1'][1]:+.3f}]{' *' if c[key]['pooled_ci_excludes_0'] else ''} | "
              + '; '.join(f"f{x['fold']} {x['diff']['macro_f1']:+.3f}" for x in c[key]['per_fold']))
def ci_lo(c):
    return c['v14']['pooled']['ci']['macro_f1'][0]

QUESTIONS = {}
val3 = {lab: fmean(lab, lambda r: r['three']['val']['macro_f1']) for lab in ('Cenv-art', 'Fenv-art')}
SEL = 'Fenv-art' if val3['Fenv-art'] > val3['Cenv-art'] else 'Cenv-art'
q1 = [by[(f, SEL)]['three']['test']['macro_f1'] for f in FOLDS]
c1 = compare(SEL, 'C-S', 'three')
QUESTIONS['Q1'] = dict(selected=SEL, val_3class=val3, per_fold=q1, mean=float(np.mean(q1)),
                       passed=bool(np.mean(q1) >= 0.80 and min(q1) >= 0.60), vs_C=c1,
                       other={lab: [by[(f, lab)]['three']['test']['macro_f1'] for f in FOLDS] for lab in ('Cenv-art', 'Fenv-art')})
print(f"\\nQ1  selected on validation: {SEL} (validation 3-class F1: Cenv-art {val3['Cenv-art']:.3f}, Fenv-art {val3['Fenv-art']:.3f})")
print(f"    fault type: {SEL} test 3-class F1 {np.mean(q1):.3f} (folds {', '.join(f'{v:.3f}' for v in q1)}) -> "
      f"{'PASSED: names the fault type on unseen bearings' if QUESTIONS['Q1']['passed'] else 'not passed (needs >= 0.80 mean and >= 0.60 per fold)'}")
show(c1, f'{SEL} vs C-S, 3 classes')
c2 = compare(SEL, 'C-S', 'binary')
QUESTIONS['Q2'] = dict(selected=SEL, result=c2, ci_low=ci_lo(c2), passed=bool(ci_lo(c2) > -0.02))
print(f"Q2  no loss on healthy vs damaged: lower CI end {ci_lo(c2):+.3f} -> {'PASSED' if QUESTIONS['Q2']['passed'] else 'not passed (needs > -0.02)'}")
show(c2, f'{SEL} vs C-S, healthy vs damaged')
c4 = compare('D0.16', 'C-S', 'binary')
cost_d, cost_c = SUMMARY.loc['D0.16', 'LUT+SRL'], SUMMARY.loc['C-S', 'LUT+SRL']
QUESTIONS['Q4'] = dict(result=c4, ci_low=ci_lo(c4), cost_d=cost_d, cost_c=cost_c,
                       passed=bool(ci_lo(c4) > -0.02 and cost_d < cost_c))
print(f"Q4  learned per-layer taps: D0.16 vs C-S lower CI end {ci_lo(c4):+.3f}, LUT+SRL {cost_d:,.0f} vs {cost_c:,.0f} -> "
      f"{'PASSED' if QUESTIONS['Q4']['passed'] else 'not passed'}")
show(c4, 'D0.16 vs C-S, healthy vs damaged')
QUESTIONS['Q5'] = dict(selected=SEL, binary=compare('Eenv-art', SEL, 'binary'), three=compare('Eenv-art', SEL, 'three'))
print(f'Q5  the CNN with the same front end and data (Eenv-art minus {SEL}):')
show(QUESTIONS['Q5']['three'], f'Eenv-art vs {SEL}, 3 classes')
show(QUESTIONS['Q5']['binary'], f'Eenv-art vs {SEL}, healthy vs damaged')

print('\\nWhich ingredient helps (a minus b; pooled 95 % CI over the 3 folds; * = excludes 0):')
ABL = {}
for a, b_ in (('Cenv', 'C-S'), ('C-art', 'C-S'), ('Cenv-art', 'Cenv'), ('Cenv-art', 'C-art'), ('Eenv', 'E-S'), ('E-art', 'E-S'),
              ('Eenv-art', 'E-S'), ('Fenv', 'Fd0.16'), ('Fenv-art', 'Fenv'), ('Fenv-art', 'Cenv-art')):
    ABL[f'{a} vs {b_}'] = dict(three=compare(a, b_, 'three'), binary=compare(a, b_, 'binary'))
    show(ABL[f'{a} vs {b_}']['three'], f'{a} vs {b_}, 3 classes')
    show(ABL[f'{a} vs {b_}']['binary'], f'{a} vs {b_}, healthy vs damaged')

print('\\nPer test bearing, 3 classes: share of scored samples given the right class (v1.4)')
rows = [{'fold': r['fold'], 'bearing': g, 'class': pu.CLASSES[v['true']], 'model': r['label'], 'recall': v['recall']}
        for r in RUNS + REF_RUNS for g, v in r['three']['test_diag']['groups'].items()]
BEARINGS3 = pd.DataFrame(rows).pivot_table(index=['fold', 'class', 'bearing'], columns='model', values='recall')
display(BEARINGS3[[c for c in ALL if c in BEARINGS3.columns]].round(2))"""

C_PERIOD = """# 11. Q3: do the learned envelope delays sit at the bearing's fault periods? (and a figure of the alignment)
import matplotlib.pyplot as plt
FP = pilot_np.fault_periods(P['fs'])
print('fault periods in samples at 16 kHz:', ', '.join(f'{k} {v:.1f}' for k, v in FP.items()))
def model_path(f, label):
    return W5B / f'models/fold{f}_Fd0.16_int.npz' if label == 'Fd0.16' else ROOT / f'w5d/models/fold{f}_{label}_int.npz'
PERIOD, DELAYS = {}, {}
for label, group in (('Fenv', 'env'), ('Fenv', 'raw'), ('Fenv-art', 'env'), ('Fenv-art', 'raw'), ('Fd0.16', 'raw')):
    if not all(model_path(f, label).exists() for f in FOLDS):
        continue
    sets = [pilot_np.tap_delays(pilot_np.load_export(model_path(f, label)), group) for f in FOLDS]
    DELAYS[f'{label}:{group}'] = sets
    pa = pilot_np.period_alignment_pooled(sets, R)
    PERIOD[f'{label}:{group}'] = pa
    print(f"  {label:9s} {group} taps: {pa['hits']}/{pa['n']} distinct delays at a fault period ({100 * pa['share']:.0f} %) | "
          f"chance: local {100 * pa['expected_local']:.0f} %, p = {pa['p_local']:.2g} | uniform {100 * pa['expected']:.0f} %, p = {pa['p']:.2g}")
q3 = PERIOD.get('Fenv-art:env')
QUESTIONS['Q3'] = dict(primary=q3, controls={k: v for k, v in PERIOD.items() if k != 'Fenv-art:env'},
                       passed=bool(q3 is not None and q3['p_local'] < 0.01))
print(f"Q3  learned envelope delays at the fault periods: {'PASSED' if QUESTIONS['Q3']['passed'] else 'not passed'} "
      f"(Fenv-art, 3 folds pooled, local null, p < 0.01; Fenv is the replication)")

INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
SCALES = np.round(np.arange(0.70, 1.3001, 0.005), 3)
fig, ax = plt.subplots(figsize=(8.2, 3.8))
for key, col, ls, name in (('Fenv-art:env', BLUE, '-', 'Fenv-art, envelope taps'), ('Fenv:env', BLUE, ':', 'Fenv, envelope taps'),
                           ('Fenv-art:raw', ORANGE, '--', 'Fenv-art, raw-bit taps'), ('Fd0.16:raw', AQUA, ':', 'Fd0.16 (no envelope), raw-bit taps')):
    if key in DELAYS:
        prof = np.mean([pilot_np.period_profile(ds, R, SCALES) for ds in DELAYS[key]], axis=0)
        ax.plot(SCALES, prof, ls, color=col, lw=2, label=name)
ax.axvline(1.0, color=INK2, lw=1)
ax.annotate('true fault periods', (1.0, ax.get_ylim()[0]), xytext=(4, 4), textcoords='offset points', color=INK2, fontsize=8)
ax.set_xlabel('fault periods scaled by (1 = the bearing\\'s real BPFO/BPFI periods)', color=INK)
ax.set_ylabel('share of learned delays within 3 %', color=INK)
ax.set_title('Do the learned delays track the fault periods? (mean of 3 folds)', color=INK, loc='left')
ax.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=8, labelcolor=INK)
plt.tight_layout()
plt.savefig(ROOT / 'w5d/pu_period_profile.png', dpi=150)
plt.show()"""

C_PLOT = """# 12. Figure: 3-class and healthy-vs-damaged F1 of every model (mean, and each fold)
COL = {'C': ORANGE, 'E': AQUA, 'F': BLUE, 'D': ORANGE}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
ys = np.arange(len(ALL))[::-1]
for ax, task, title in ((axes[0], 'three', '3 classes (H / IR / OR)'), (axes[1], 'binary', 'healthy vs damaged')):
    for y, lab in zip(ys, ALL):
        vals = [by[(f, lab)][task]['test']['macro_f1'] for f in FOLDS]
        col = COL[lab[0]]
        ax.plot(vals, [y] * len(vals), 'o', color=col, ms=5, alpha=0.45, mew=0)
        ax.plot([np.mean(vals)], [y], 'D' if lab[0] in 'CD' else 'o', color=col, ms=8, mec='white', mew=1.2)
    for yb in (ys[3] - 0.5, ys[7] - 0.5, ys[10] - 0.5):          # between the C, E, F and D families
        ax.axhline(yb, color=GRID, lw=1)
    if task == 'three':
        ax.axvline(0.80, color=INK2, lw=1, ls='--')
        ax.annotate('Q1 bar (0.80)', (0.80, ys[0] + 0.6), xytext=(3, 0), textcoords='offset points', color=INK2, fontsize=8)
    ax.set_title(title, color=INK, loc='left', fontsize=10)
    ax.set_xlabel('macro-F1 on unseen test bearings (v1.4)', color=INK)
    ax.grid(True, axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_yticks(ys)
axes[0].set_yticklabels(ALL, color=INK)
fig.suptitle(f'Paderborn, bearing-wise: front end (env), artificial-damage training (art) and learned taps. '
             f'Large marker = mean of 3 folds, small = each fold. Selected for Q1 on validation: {SEL}.',
             color=INK2, fontsize=9, x=0.01, ha='left')
plt.tight_layout()
plt.savefig(ROOT / 'w5d/pu_w5d_f1.png', dpi=150)
plt.show()"""

C_REPORT = """# 13. Save the report and send it back
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), runs=RUNS, refs=REF_RUNS, refs_from=REF_FROM,
              summary=SUMMARY.reset_index().to_dict('records'), questions=QUESTIONS, ablations=ABL,
              period={k: {kk: vv for kk, vv in v.items()} for k, v in PERIOD.items()},
              period_delays=DELAYS, fault_periods=FP)
(ROOT / 'w5d/w5d_report.json').write_text(json.dumps(pilot_np.jsonable(REPORT)))
short = {'gpu': REPORT['gpu'], 'selected': SEL, 'passed': {q: QUESTIONS[q].get('passed') for q in ('Q1', 'Q2', 'Q3', 'Q4')},
         'summary': SUMMARY[['3-class F1', 'recall IR', 'recall OR', 'F1', 'fault delay ms', 'FA/h', 'LUT+SRL', 'MAC/sample']]
                    .round(3).reset_index().to_dict('records')}
print(json.dumps(pilot_np.jsonable(short), indent=1))
print('\\nSaved', ROOT / 'w5d/w5d_report.json', '- send this file back.')"""

C_DISCONNECT = """# 14. Disconnect this runtime so it stops using compute units (everything is saved in Drive)
from google.colab import runtime
runtime.unassign()"""

MD_NEXT = """## Next
Send `w5d/w5d_report.json` (and `w5c/w5c_report.json` if not sent yet). Together they fix:
- the paper's claim on Paderborn: damage detection only, or naming the fault type too (Q1, Q2);
- the method's form: fixed taps (C) or learned taps with the memory cost (Q3, Q4);
- the configuration that Week 6 (ECG, AFDB) and the hardware weeks use."""


def cells():
    out = [("markdown", MD_INTRO, ""), ("code", C_PIP, "colab"), ("code", C_SETUP, "colab"),
           ("markdown", MD_CODE, "")]
    for name in PACKAGE:
        body = (HERE / "streamlut" / name).read_text()
        out.append(("code", "%%writefile {CODE}/" + name + "\n" + body, f"write:{name}"))
    out += [("code", C_IMPORT, ""), ("markdown", MD_DATA, ""), ("code", C_LOAD, ""),
            ("code", C_CONFIG, ""), ("code", C_RUNONE, ""), ("code", C_SMOKE, ""),
            ("markdown", MD_RUNS, ""), ("code", C_MAIN, ""), ("code", C_REFS, ""),
            ("code", C_SUMMARY, ""), ("code", C_PERIOD, ""), ("code", C_PLOT, ""),
            ("code", C_REPORT, ""), ("code", C_DISCONNECT, "colab"), ("markdown", MD_NEXT, "")]
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_w5d_physics.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
