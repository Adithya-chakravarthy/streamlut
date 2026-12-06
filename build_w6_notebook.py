"""Builds paper2_w6_afdb.ipynb (Week 6: the second dataset, ECG atrial fibrillation on the
MIT-BIH AF database (AFDB), record-wise 5-fold CV; C-S, Cenv, E-S and Eenv; the frozen v1.4
decision stage; per-sample, EC57-style episode, onset-delay and Einhaus-style window metrics
with record-bootstrap CIs; plus the Paderborn episode-bearing map for the two-way bootstrap).

Each cell is (kind, source, tag). Tags: 'colab' = needs Colab (replaced by a stand-in in the
local glue test), 'write:<file>' = %%writefile of a package file, '' = plain code.
"""
import json
import sys
from pathlib import Path

from build_notebook import to_ipynb

HERE = Path(__file__).resolve().parent
PACKAGE = ("__init__.py", "cwru.py", "streams.py", "protocol.py", "sanity.py", "pilot_np.py",
           "models.py", "pu.py", "afdb.py")

MD_INTRO = """# StreamLUT — Week 6: the second dataset, atrial fibrillation in ECG (MIT-BIH AFDB)

**Before you start:** nothing else is needed. This notebook downloads AFDB from PhysioNet into `MyDrive/streamlut/afdb/raw/` the first time (about 600 MB, a few minutes). Later runs reuse it.
- Choose Runtime → Change runtime type → **T4 GPU** → Save. Then Runtime → **Run all**.
- **Time:** about 2–2½ hours: 20 training runs, plus scoring 230 hours of ECG. Cell 7b prints an estimate after a smoke test. Finished runs are saved in Drive (`w6/`); if Colab disconnects, Run all again and they are skipped.
- The last cell disconnects the runtime.

**Data (fixed before any W6 run):**
- AFDB: 23 records with signals, 10 h each, 250 Hz.
- Lead 1 only. The stored 12-bit ADC codes are used as they are: no resampling, no requantization.
- Labels from the reference rhythm annotations: AF = AFIB; non-AF = N, AFL and J.
- Flat lines (runs of ≥ 1 s at one value: the database's unreadable blocks, or lead-off) are excluded from training and scoring.
- **Record-wise 5-fold cross-validation.** Records are sorted by AF share and dealt into 5 folds of 5, 5, 5, 4 and 4. Every record is tested exactly once, by a model that never saw it. The fold lists are saved and published.
- Front-end thresholds and the CNN's scales come from the training records only (every 10th valid sample).

**Models (size S, 4,000 steps, the Paderborn recipe, 2 classes):** C-S, Cenv, E-S and Eenv.
- Cenv and Eenv add the envelope bits, |Δx| summed over 16 samples (64 ms at 250 Hz), with no speed bit. This is close to the slope energy that classic QRS (heartbeat) detectors use.
- Training crops are class-balanced. Each crop lies inside one rhythm run of valid samples.

**Evaluation (fixed before any run):**
- **Decision stage:** v1.4 unchanged in integer terms: b = 12, θ = 0, k = 1. At 250 Hz that is a 16.4-s running average, so nothing is tuned.
- **Per-sample AF vs non-AF:** macro-F1, sensitivity, specificity, PPV. The first 60 s of each record (warm-up) and ±5 s around every rhythm or validity change are excluded.
- **EC57-style events:**
  - AF episode sensitivity and +P (an episode is found if a detection overlaps it);
  - AF duration sensitivity and +P;
  - AF onset delay (to the first detection that stays AF for 5 s) and misses;
  - false alarms per hour of non-AF.
- **Einhaus-style windows:** non-overlapping 42-s windows that are entirely AF or entirely sinus rhythm. The window's decision is the majority of its samples.
- **CIs:** cluster bootstrap over the 23 records (1,999 resamples), paired for model differences.

**Questions (fixed before the run):**
- **A1:** C-S vs E-S, per-sample macro-F1 (the main comparison, as on Paderborn).
- **A2:** does the envelope help C on ECG? Cenv − C-S, CI above 0.
- **A3:** the same for the CNN: Eenv − E-S.
- **A4 (descriptive):** the Einhaus-style window accuracy and F1 of every model, next to Einhaus et al.'s reported 95.8 % (F1 95.6, 2,844 LUTs). That is not like for like: their train/test split is unspecified and their windows are at 125 Hz.
- **Secondary:** everything again without records 04936 and 05091, whose annotations are questioned in the literature.

**At the end, send back `w6/w6_report.json`.** It also carries the Paderborn episode–bearing map for the corrected confidence intervals."""

C_PIP = """# 1. Install torch-dwn (compiles its CUDA kernel: a few minutes) and wfdb (to cross-check our AFDB reader)
!pip -q install torch-dwn wfdb
import importlib.metadata as md
print('torch-dwn', md.version('torch-dwn'), '| wfdb', md.version('wfdb'))"""

C_SETUP = """# 2. Google Drive, folders and GPU
import os, sys, json, time, platform
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
ROOT = Path('/content/drive/MyDrive/streamlut')
CODE = str(ROOT / 'code/streamlut')
for d in ('code/streamlut', 'afdb/raw', 'w6/runs', 'w6/models'):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
import torch
if not torch.cuda.is_available():
    raise RuntimeError('No GPU in this session. Runtime -> Change runtime type -> T4 GPU -> Save, then Run all again.')
DEVICE = 'cuda'
REPORT = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'python': platform.python_version(),
          'torch': torch.__version__, 'torch_dwn': md.version('torch-dwn'), 'gpu': torch.cuda.get_device_name(0)}
print('GPU:', REPORT['gpu'], '| folder:', ROOT)"""

MD_INTRO_LOCAL = """# StreamLUT — Week 6 on the laptop GPU: atrial fibrillation in ECG (MIT-BIH AFDB)

This is the same notebook as the Colab version, set up for your own GPU (WSL2 Ubuntu, JupyterLab). The same code, data rules, models and questions apply (see `paper2-results-log.md`, W6).
- **Before you start:** the laptop GPU setup must be done (`paper2-local-gpu-setup.md`), and the internet must be on for the first few minutes. Cell 1 installs `wfdb` if it is missing, and cell 5 downloads AFDB from PhysioNet (about 600 MB) into `~/streamlut_drive/afdb/raw/`. After that, no internet is needed.
- **Run:** Run → Run All Cells. **Time:** about 1–1½ hours, since this GPU is about 2× faster than Colab's T4. Keep the charger in and the laptop awake.
- If you stop it, or the kernel restarts, choose Run All Cells again: finished runs are saved in `~/streamlut_drive/w6/` and skipped.
- **At the end, send back `~/streamlut_drive/w6/w6_report.json`.** In JupyterLab, open `streamlut_drive/w6`, then right-click the file → Download.

**Data, models and questions:** as in the Colab version.
- AFDB: 23 records, lead 1, the stored 12-bit codes, record-wise 5-fold cross-validation.
- C-S, Cenv, E-S and Eenv; the frozen v1.4 decision stage.
- A1: C-S vs E-S. A2: does the envelope help C? A3: does it help the CNN? A4: 42-s windows next to Einhaus et al. (descriptive).
- The Paderborn episode map (cell 11) needs the Week 3 data from Drive, so it is skipped here. A separate one-minute Colab notebook exports it."""

C_PIP_LOCAL = """# 1. The environment (laptop): torch-dwn is already installed; wfdb is added if missing (to cross-check the AFDB reader)
import importlib, importlib.metadata as md, subprocess, sys
try:
    md.version('wfdb')
except md.PackageNotFoundError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'wfdb'])
    importlib.invalidate_caches()
print('torch-dwn', md.version('torch-dwn'), '| wfdb', md.version('wfdb'))"""

C_SETUP_LOCAL = """# 2. Folders and GPU (this laptop): data and results go to ~/streamlut_drive
import os, sys, json, time, platform
from pathlib import Path
ROOT = Path(os.environ.get('STREAMLUT_DATA', str(Path.home() / 'streamlut_drive')))
CODE = str(ROOT / 'code/streamlut')
for d in ('code/streamlut', 'afdb/raw', 'w6/runs', 'w6/models'):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
import torch
if not torch.cuda.is_available():
    raise RuntimeError('PyTorch sees no GPU. In Ubuntu, `nvidia-smi` must show the RTX 5060 (setup guide, step 5).')
DEVICE = 'cuda'
REPORT = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'python': platform.python_version(), 'machine': 'laptop',
          'torch': torch.__version__, 'torch_dwn': md.version('torch-dwn'), 'gpu': torch.cuda.get_device_name(0)}
print('GPU:', REPORT['gpu'], '| folder:', ROOT)"""

C_DONE_LOCAL = """# 13. Done (nothing to disconnect on the laptop)
print('Week 6 finished. Send back', ROOT / 'w6/w6_report.json', '(JupyterLab: right-click it -> Download).')"""

MD_CODE = """## Project code
The next cells write the package to `MyDrive/streamlut/code/streamlut/`. New this week: `afdb.py`, with the AFDB download, readers, labels, folds, crop sampler and AF metrics."""

C_IMPORT = """# 4. Import the code and run every self-test (the GPU checks take about a minute)
sys.path.insert(0, str(ROOT / 'code'))
import importlib
import numpy as np
import streamlut
from streamlut import cwru, streams, protocol, sanity, pilot_np, models, pu, afdb
for m in (streamlut, cwru, streams, protocol, sanity, pilot_np, models, pu, afdb):
    importlib.reload(m)
protocol.self_test()
pilot_np.self_test()
pu.self_test()
afdb.self_test()
MSB = models.self_check(DEVICE)
P = afdb.PROTOCOL_AF
AF_HASH = protocol.protocol_hash(dict(P, v14=pilot_np.V14))
REPORT.update(protocol_af=P, af_hash=AF_HASH, code_version=streamlut.__version__, data_version=afdb.DATA_VERSION,
              lut_address_msb_first=MSB)
print('code', streamlut.__version__, '| AF protocol', P['version'], '| hash', AF_HASH)"""

MD_DATA = """## Data
The first run downloads AFDB from PhysioNet into Drive; later runs read it from there. Our own reader is cross-checked against the `wfdb` package on the first record."""

C_DATA = """# 5. AFDB: download once (about 600 MB), read all 23 records, cross-check the reader, folds
RAW = ROOT / 'afdb/raw'
t0 = time.time()
n_new = afdb.download(RAW, log=lambda m: None)
print(f'download: {n_new} new files ({time.time() - t0:.0f} s) -> {RAW}')
READER = 'own'
try:
    import wfdb
    r0 = afdb.RECORDS[0]
    w = wfdb.rdrecord(str(RAW / r0), physical=False)
    a = wfdb.rdann(str(RAW / r0), 'atr')
    mine = afdb.load_record(RAW, r0, P)
    ours = [(s, x) for s, _, x in afdb.read_ann(RAW / f'{r0}.atr') if x.startswith('(')]
    theirs = [(int(s), (x or '').split('\\x00')[0].strip()) for s, x in zip(a.sample, a.aux_note) if (x or '').startswith('(')]
    same = np.array_equal(w.d_signal[:, P['lead']].astype(np.int16), mine['x']) and ours == theirs
    READER = 'own (identical to wfdb)' if same else 'wfdb'
    print(f'reader cross-check on {r0}:', 'identical to wfdb' if same else 'DIFFERENT from wfdb -> using wfdb for every record')
except ImportError:
    print('wfdb not installed: cross-check skipped, using our reader')


def load(rec):
    if READER != 'wfdb':
        return afdb.load_record(RAW, rec, P)
    w = wfdb.rdrecord(str(RAW / rec), physical=False)
    a = wfdb.rdann(str(RAW / rec), 'atr')
    x = np.ascontiguousarray(w.d_signal[:, P['lead']].astype(np.int16))
    anns = [(int(s), 0, (t or '').split('\\x00')[0].strip()) for s, t in zip(a.sample, a.aux_note)]
    return dict(x=x, rhythm=afdb.rhythm_array(anns, len(x)), valid=~afdb.flat_mask(x, int(P['flat_run_s'] * P['fs'])),
                n_header=w.sig_len, fs=w.fs)


REC, RSUM, ENV_SUB = {}, {}, {}
print(f"{'record':7s} {'hours':>6s} {'AF %':>6s} {'AF episodes':>12s} {'flat %':>7s} {'unlabeled %':>12s}")
for rec in afdb.RECORDS:
    r = load(rec)
    if r['n_header'] and r['n_header'] != len(r['x']):
        print(f'  note: {rec} has {len(r["x"])} samples, the header says {r["n_header"]}')
    REC[rec] = r
    RSUM[rec] = afdb.record_summary(r)
    ok = r['valid'] & (afdb.af_label(r['rhythm']) >= 0)
    ENV_SUB[rec] = pilot_np.envelope_np(r['x'])[ok][::P['thr_stride']]
    s = RSUM[rec]
    print(f"{rec:7s} {s['hours']:6.2f} {100 * s['af_frac']:6.1f} {s['af_episodes']:12d} {100 * s['flat_frac']:7.3f} {100 * s['unlabeled_frac']:12.3f}")
FOLDS = afdb.make_folds({r: RSUM[r]['af_frac'] for r in afdb.RECORDS}, P['n_folds'])
fold_file = ROOT / 'afdb/folds.json'
if fold_file.exists():
    assert json.loads(fold_file.read_text()) == FOLDS, 'the folds differ from the saved ones (data changed?)'
else:
    fold_file.write_text(json.dumps(FOLDS))
FD = {}
for f, test in enumerate(FOLDS):
    train = [r for r in afdb.RECORDS if r not in test]
    sub = np.concatenate([REC[r]['x'][REC[r]['valid'] & (afdb.af_label(REC[r]['rhythm']) >= 0)][::P['thr_stride']] for r in train])
    ev = np.concatenate([ENV_SUB[r] for r in train])
    FD[f] = dict(test=test, train=train, thr=pilot_np.thermometer_thresholds([sub], 32), scale=float(sub.astype(np.float64).std()),
                 thr_env=pilot_np.thermometer_thresholds([ev], 32), scale_env=float(ev.astype(np.float64).std()))
    af_h = sum(RSUM[r]['af_frac'] * RSUM[r]['hours'] for r in test)
    print(f"fold {f}: test {', '.join(test)} ({sum(RSUM[r]['hours'] for r in test):.0f} h, {af_h:.1f} h AF) | {len(train)} training records")
REPORT.update(reader=READER, records=RSUM, folds=FOLDS)"""

C_CONFIG = """# 6. The runs, fixed before the first one (size S, 4,000 steps, 2 classes; C-S and E-S first)
TR = pilot_np.TRAIN_PU
CFG = dict(steps=TR['steps'], per_class=24, out_len=TR['out_len'], seed=TR['seed'], lr_dwn=TR['lr_dwn'],
           lr_cnn=TR['lr_cnn'], milestones=list(TR['milestones']), chunk=65536, folds=list(range(P['n_folds'])))
FE = {'raw': pilot_np.FE_RAW, 'env': pilot_np.FE_ENV}
RUNS_CFG = [dict(label='C-S', kind='C', fe='raw'), dict(label='E-S', kind='E', fe='raw'),
            dict(label='Cenv', kind='C', fe='env'), dict(label='Eenv', kind='E', fe='env')]
for rc in RUNS_CFG:
    print(f"  {rc['label']:5s} {'C (streamed LUT network, fixed dilated taps)' if rc['kind'] == 'C' else 'E (causal CNN)'}, "
          f"front end: {'raw + envelope' if rc['fe'] == 'env' else 'raw'}")
print(f"{len(RUNS_CFG)} models x {len(CFG['folds'])} folds = {len(RUNS_CFG) * len(CFG['folds'])} runs")
REPORT['cfg'] = dict(CFG, runs=RUNS_CFG)"""

C_RUNONE = """# 7a. One run: train on the fold's training records -> integer model -> scores per sample of every test record -> AF metrics
def run_one(f, rc, steps=None, max_test_s=None, save=True):
    d = FD[f]
    t0 = time.time()
    steps = steps or CFG['steps']
    fe = FE[rc['fe']]
    model = models.build(rc['kind'], 'S', d['thr'], scale=d['scale'], seed=CFG['seed'], n_classes=2,
                         sizes=pilot_np.SIZES_PU, fe=fe, thr_env=d['thr_env'] if fe['env'] else None, scale_env=d['scale_env'])
    sampler = afdb.AFSampler([REC[r] for r in d['train']], model.R - 1 + CFG['out_len'], CFG['per_class'], seed=1000 + f)
    torch.cuda.reset_peak_memory_stats()
    curve, t_train = models.train_model(model, sampler, steps, CFG['lr_cnn'] if rc['kind'] == 'E' else CFG['lr_dwn'],
                                        CFG['milestones'], device=DEVICE, seed=CFG['seed'], verbose=save)
    gpu_mb = torch.cuda.max_memory_allocated() / 2 ** 20
    if rc['kind'] == 'E':
        ex, scorer, cost = None, model, models.model_cost(model)
    else:
        ex = models.export_dwn(model, MSB)
        cost = pilot_np.dwn_cost([dict(mapping=L['mapping'], delays=tuple(L['delays']), n_src=L['n_src'],
                                       width=np.asarray(L['mapping']).shape[0]) for L in ex['layers']], fe=ex['fe'])
        scorer = models.IntDWN(ex)
    per, t_score, t_eval, n_s = {}, 0.0, 0.0, 0
    for r in d['test']:
        n = len(REC[r]['x']) if not max_test_s else min(len(REC[r]['x']), int(max_test_s * P['fs']))
        t1 = time.time()
        sc = models.stream_scores(scorer, REC[r]['x'][:n], chunk=CFG['chunk'], device=DEVICE)
        t2 = time.time()
        per[r] = afdb.record_stats(afdb.decisions(sc, P['ema_bits']), REC[r]['rhythm'][:n], REC[r]['valid'][:n], P)
        t_score, t_eval, n_s = t_score + t2 - t1, t_eval + time.time() - t2, n_s + n
        del sc
    out = dict(fold=f, label=rc['label'], kind=rc['kind'], fe=rc['fe'], steps=steps, cost=cost, R=int(model.R),
               train_curve=curve, train_s=round(t_train, 1), score_s=round(t_score, 1), eval_s=round(t_eval, 1),
               n_scored=n_s, total_s=round(time.time() - t0, 1), gpu_peak_mb=round(gpu_mb), per_record=per,
               metrics=afdb.aggregate(list(per.values())), af_hash=AF_HASH, code_version=streamlut.__version__)
    if rc['kind'] == 'E':
        out['cnn'] = dict(scale=d['scale'], scale_env=d['scale_env'], fe=fe)
    if save:
        name = f"fold{f}_{rc['label']}"
        if ex is None:
            torch.save(model.state_dict(), ROOT / f'w6/models/{name}.pt')
        else:
            pilot_np.save_export(ROOT / f'w6/models/{name}_int.npz', ex)
        (ROOT / f'w6/runs/{name}.json').write_text(json.dumps(pilot_np.jsonable(out)))
    del model, scorer
    torch.cuda.empty_cache()
    return out


def line(r):
    m, c = r['metrics'], r['cost']
    hw = f"LUT+SRL {c['lut_eq']:,}" if c.get('kind') == 'dwn' else f"{c.get('macs_per_sample', 0):,} MAC/sample"
    loss = f" | loss {r['train_curve'][-1][1]:.3f}" if r.get('train_curve') else ''
    return (f"{r['label']:5s} fold {r['fold']} | F1 {m['macro_f1']:.3f} (Se {m['se']:.3f}, Sp {m['sp']:.3f}) | "
            f"episodes Se {m['ep_se']:.2f} +P {m['ep_ppv']:.2f} | onset delay {m['delay_med_s']:.0f} s, missed {m['miss_rate']:.2f} | "
            f"FA/h {m['fa_per_h']:.2f} | 42-s windows acc {m['win_acc']:.3f} | {hw}{loss} | {r.get('total_s', 0):.0f} s")"""

C_SMOKE = """# 7b. Smoke test: each model for 20 steps on fold 0, scoring 30 min of each test record (nothing saved), then a time estimate
t_all, est = time.time(), 0.0
n_test = {f: sum(len(REC[r]['x']) for r in FD[f]['test']) for f in CFG['folds']}
for rc in RUNS_CFG:
    r = run_one(0, rc, steps=20, max_test_s=1800, save=False)
    per_step, per_sample = r['train_s'] / 20, (r['score_s'] + r['eval_s']) / max(r['n_scored'], 1)
    print(f"smoke {rc['label']:5s}: {1000 * per_step:6.0f} ms/step | scoring + metrics {1e6 * per_sample:.2f} us/sample | "
          f"GPU peak {r['gpu_peak_mb']:,} MB")
    est += sum(per_step * CFG['steps'] + per_sample * n_test[f] + 15 for f in CFG['folds'])
print(f'smoke test PASS ({time.time() - t_all:.0f} s). All runs need about {est / 60:.0f} min (finished runs are skipped).')
REPORT['estimate_min'] = round(est / 60)"""

MD_RUNS = """## The runs
One line per finished run. If Colab disconnects, choose Run all again: finished runs are skipped."""

C_MAIN = """# 8. All runs, model by model (C-S and E-S first); finished runs are loaded from Drive and skipped
RUNS = []
for rc in RUNS_CFG:
    for f in CFG['folds']:
        path = ROOT / f"w6/runs/fold{f}_{rc['label']}.json"
        if path.exists():
            r = json.loads(path.read_text())
            if r.get('af_hash') == AF_HASH and r.get('code_version') == streamlut.__version__:
                RUNS.append(r)
                print('saved:', line(r))
                continue
        print(f"{rc['label']} | fold {f}: training ...", flush=True)
        r = run_one(f, rc)
        RUNS.append(r)
        print(line(r), flush=True)
print(f'{len(RUNS)} runs done')"""

C_SUMMARY = """# 9. Summary: pooled over the 23 records (each tested once), record-bootstrap CIs, and the questions A1-A4 (about 2 min)
import pandas as pd
LAB = [rc['label'] for rc in RUNS_CFG]
by = {(r['fold'], r['label']): r for r in RUNS}
STATS = {}
for lab in LAB:
    per = {}
    for f in CFG['folds']:
        per.update(by[(f, lab)]['per_record'])
    STATS[lab] = [per[r] for r in afdb.RECORDS]
KEEP = [i for i, r in enumerate(afdb.RECORDS) if r not in afdb.SUSPECT]
def summarize(idx):
    out = {}
    for lab in LAB:
        st = [STATS[lab][i] for i in idx]
        out[lab] = dict(metrics=afdb.aggregate(st), ci=afdb.bootstrap_ci(st))
    return out
SUM_ALL, SUM_21 = summarize(range(len(afdb.RECORDS))), summarize(KEEP)
cost = {lab: by[(0, lab)]['cost'] for lab in LAB}
def table(S):
    rows = []
    for lab in LAB:
        m, ci = S[lab]['metrics'], S[lab]['ci']
        rows.append({'model': lab, 'F1': m['macro_f1'], 'F1 CI': f"[{ci['macro_f1'][0]:.3f}, {ci['macro_f1'][1]:.3f}]",
                     'Se': m['se'], 'Sp': m['sp'], 'PPV': m['ppv'], 'episode Se': m['ep_se'], 'episode +P': m['ep_ppv'],
                     'duration Se': m['dur_se'], 'duration +P': m['dur_ppv'], 'onset delay s': m['delay_med_s'],
                     'missed onsets': m['miss_rate'], 'FA/h': m['fa_per_h'], '42-s acc': m['win_acc'], '42-s F1': m['win_f1_af'],
                     'cost': cost[lab].get('lut_eq', cost[lab].get('macs_per_sample'))})
    return pd.DataFrame(rows).set_index('model')
print('All 23 records (pooled; each record tested once by a model that never saw it):')
display(table(SUM_ALL).round(3))
print('Without 04936 and 05091 (secondary):')
display(table(SUM_21).round(3))

def comp(a, b, idx):
    return afdb.paired_ci([STATS[a][i] for i in idx], [STATS[b][i] for i in idx])
QUESTIONS = {}
for name, (a, b) in {'A1': ('C-S', 'E-S'), 'A2': ('Cenv', 'C-S'), 'A3': ('Eenv', 'E-S'), 'LUT vs CNN with envelope': ('Cenv', 'Eenv')}.items():
    c_all, c_21 = comp(a, b, range(len(afdb.RECORDS))), comp(a, b, KEEP)
    QUESTIONS[name] = dict(a=a, b=b, all=c_all, without_suspect=c_21)
    for tag, c in (('23 records', c_all), ('21 records', c_21)):
        print(f"{name:26s} {a} - {b} [{tag}]: F1 {c['point']['macro_f1']:+.3f} [{c['ci']['macro_f1'][0]:+.3f}, {c['ci']['macro_f1'][1]:+.3f}]"
              f"{' *' if c['excludes_0']['macro_f1'] else ''} | duration Se {c['point']['dur_se']:+.3f} | duration +P {c['point']['dur_ppv']:+.3f}"
              f" | 42-s acc {c['point']['win_acc']:+.3f}")
for q in ('A2', 'A3'):
    QUESTIONS[q]['helps'] = bool(QUESTIONS[q]['all']['ci']['macro_f1'][0] > 0)
print(f"A2 the envelope helps C on ECG: {'YES' if QUESTIONS['A2']['helps'] else 'not shown'} | "
      f"A3 the envelope helps the CNN: {'YES' if QUESTIONS['A3']['helps'] else 'not shown'}")
EINHAUS = dict(acc=95.8, f1=95.6, luts=2844, note='BIG model; split unspecified; ~42-s windows at 125 Hz; Spartan-7 S15')
print('\\nA4 (descriptive) 42-s windows, all records:')
for lab in LAB:
    m, ci = SUM_ALL[lab]['metrics'], SUM_ALL[lab]['ci']
    print(f"  {lab:5s} accuracy {100 * m['win_acc']:.1f} % [{100 * ci['win_acc'][0]:.1f}, {100 * ci['win_acc'][1]:.1f}] | "
          f"F1 (AF) {100 * m['win_f1_af']:.1f} | {m['n_windows']:,} windows")
print(f"  Einhaus et al. (reported): accuracy {EINHAUS['acc']} %, F1 {EINHAUS['f1']} %, {EINHAUS['luts']:,} LUTs ({EINHAUS['note']})")
PER_REC = pd.DataFrame({lab: [afdb.aggregate([s])['macro_f1'] for s in STATS[lab]] for lab in LAB}, index=afdb.RECORDS)
PER_REC['AF %'] = [100 * RSUM[r]['af_frac'] for r in afdb.RECORDS]
PER_REC['fold'] = [next(f for f, t in enumerate(FOLDS) if r in t) for r in afdb.RECORDS]
print('\\nPer record, per-sample macro-F1:')
display(PER_REC.round(3))"""

C_PLOT = """# 10. Figure: per-record F1 of every model, and the 42-s window accuracy with CIs
import matplotlib.pyplot as plt
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
COL = {'C-S': '#f47230', 'Cenv': '#f47230', 'E-S': '#00b894', 'Eenv': '#00b894'}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
for i, lab in enumerate(LAB):
    v = PER_REC[lab].values
    ax.plot(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, 'o', color=COL[lab], ms=4, alpha=0.5, mew=0,
            mfc=COL[lab] if 'env' not in lab else 'white', mec=COL[lab])
    m, ci = SUM_ALL[lab]['metrics']['macro_f1'], SUM_ALL[lab]['ci']['macro_f1']
    ax.errorbar([i + 0.3], [m], yerr=[[m - ci[0]], [ci[1] - m]], fmt='D', color=COL[lab], ms=7, capsize=3)
ax.set_xticks(range(len(LAB)))
ax.set_xticklabels(LAB, color=INK)
ax.set_ylabel('per-sample macro-F1 (AF vs non-AF)', color=INK)
ax.set_title('Each record (dots) and pooled with 95 % CI (diamond)', color=INK, loc='left', fontsize=10)
ax = axes[1]
for i, lab in enumerate(LAB):
    m, ci = SUM_ALL[lab]['metrics']['win_acc'], SUM_ALL[lab]['ci']['win_acc']
    ax.errorbar([i], [100 * m], yerr=[[100 * (m - ci[0])], [100 * (ci[1] - m)]], fmt='D', color=COL[lab], ms=7, capsize=3)
ax.axhline(EINHAUS['acc'], color=INK2, lw=1, ls='--')
ax.annotate('Einhaus et al. (reported; split unspecified)', (len(LAB) - 0.5, EINHAUS['acc']), xytext=(0, 4),
            textcoords='offset points', ha='right', color=INK2, fontsize=8)
ax.set_xticks(range(len(LAB)))
ax.set_xticklabels(LAB, color=INK)
ax.set_ylabel('42-s window accuracy (%)', color=INK)
ax.set_title('Einhaus-style windows, record-wise CV', color=INK, loc='left', fontsize=10)
for ax in axes:
    ax.grid(True, axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(ROOT / 'w6/afdb_w6.png', dpi=150)
plt.show()"""

C_PUMAP = """# 11. Paderborn: each validation/test episode's four bearings, for the two-way bootstrap of the W5c/W5d comparisons (seconds)
W3 = ROOT / 'w3'
PU_MAP = {}
if (W3 / 'pu_folds.json').exists():
    for f in range(3):
        for split in ('val', 'test'):
            p = W3 / f'pu_streams_fold{f}_{split}.npz'
            if p.exists():
                PU_MAP[f'{f}:{split}'] = [[pu.parse_rid(rid)[0] for rid, _, _ in e['sources']] for e in pu.load_streams(p)]
    (W3 / 'pu_episode_bearings.json').write_text(json.dumps(PU_MAP))
    print('Paderborn episode bearings exported:', {k: len(v) for k, v in PU_MAP.items()})
else:
    print('no Week 3 data in this Drive: skipped')"""

C_REPORT = """# 12. Save the report and send it back
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), runs=RUNS, summary_all=SUM_ALL, summary_without_suspect=SUM_21,
              questions=QUESTIONS, einhaus=EINHAUS, per_record_f1=PER_REC.reset_index().to_dict('records'),
              pu_episode_bearings=PU_MAP)
(ROOT / 'w6/w6_report.json').write_text(json.dumps(pilot_np.jsonable(REPORT)))
short = {lab: {k: round(SUM_ALL[lab]['metrics'][k], 3) for k in ('macro_f1', 'se', 'sp', 'dur_se', 'dur_ppv', 'win_acc')} for lab in LAB}
print(json.dumps(dict(gpu=REPORT['gpu'], reader=READER, a2_env_helps_C=QUESTIONS['A2']['helps'],
                      a3_env_helps_E=QUESTIONS['A3']['helps'], summary=short), indent=1))
print('\\nSaved', ROOT / 'w6/w6_report.json', '- send this file back.')"""

C_DISCONNECT = """# 13. Disconnect this runtime so it stops using compute units (everything is saved in Drive)
from google.colab import runtime
runtime.unassign()"""

MD_NEXT = """## Next
Send `w6/w6_report.json`. With it:
- the paper gets its second dataset;
- the Paderborn confidence intervals can be recomputed with healthy and damaged bearings both resampled;
- the hardware track starts with C-S (and Cenv)."""


def cells(local=False):
    """The notebook's cells; local=True gives the laptop version (no Drive, no Colab)."""
    if local:
        out = [("markdown", MD_INTRO_LOCAL, ""), ("code", C_PIP_LOCAL, "local"), ("code", C_SETUP_LOCAL, "local"),
               ("markdown", MD_CODE, "")]
    else:
        out = [("markdown", MD_INTRO, ""), ("code", C_PIP, "colab"), ("code", C_SETUP, "colab"),
               ("markdown", MD_CODE, "")]
    for name in PACKAGE:
        body = (HERE / "streamlut" / name).read_text()
        out.append(("code", "%%writefile {CODE}/" + name + "\n" + body, f"write:{name}"))
    out += [("code", C_IMPORT, ""), ("markdown", MD_DATA, ""), ("code", C_DATA, ""),
            ("code", C_CONFIG, ""), ("code", C_RUNONE, ""), ("code", C_SMOKE, ""),
            ("markdown", MD_RUNS, ""), ("code", C_MAIN, ""), ("code", C_SUMMARY, ""),
            ("code", C_PLOT, ""), ("code", C_PUMAP, ""), ("code", C_REPORT, ""),
            ("code", C_DONE_LOCAL, "local") if local else ("code", C_DISCONNECT, "colab"), ("markdown", MD_NEXT, "")]
    return out


if __name__ == "__main__":
    local = "--local" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--local"]
    out = Path(args[0]) if args else HERE / ("paper2_w6_afdb_local.ipynb" if local else "paper2_w6_afdb.ipynb")
    out.write_text(json.dumps(to_ipynb(cells(local)), indent=1))
    print("wrote", out)
