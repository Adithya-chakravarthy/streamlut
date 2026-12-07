"""Builds paper2_w6c_diff_local.ipynb (Week 6c, laptop GPU): the ECG difference-channel fallback of
plan v3.2 (red-team item 13, "only if raw thresholds fail across records"). The same models,
recipe, folds and evaluation as Week 6, with the first difference of the stored codes as input.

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

MD_INTRO = """# StreamLUT — Week 6c on the laptop GPU: the ECG difference channel (AFDB)

**Why:** in Week 6 the LUT network with raw-amplitude bits (C-S) did not learn ECG: its training loss stayed at chance (0.70–0.79; ln 2 = 0.69), and its test decisions were nearly constant per record (95–100 % AF on six mostly non-AF records, 0–2 % on others). Each patient's ECG sits at its own baseline level, so the same amplitude bit means different things in different records. Plan v3.2 fixed the fallback in advance (red-team item 13: *ECG baseline wander across patients → difference channel, only if raw thresholds fail across records*). This notebook runs it.

**The change (only this):** the input of the same models is the first difference of the stored codes, d[t] = x[t] − x[t−1] (d = 0 at a record's first sample). The 32 thermometer thresholds and the CNN's scale come from the training records' d. In hardware this is one subtractor before the thermometer: still multiplier-free. Folds, recipe (4,000 steps, 48 crops), seed, the v1.4 decision stage, metrics and bootstrap are those of Week 6.

**Models:** Cd (the LUT network C, size S) and Ed (the CNN), 5 folds each. Week 6's C-S, E-S, Cenv and Eenv are loaded for the comparisons.

**Questions (fixed before the first run):**
- **D1 (main):** Cd − Ed: LUT network vs CNN with the same baseline-free input.
- **D2:** Cd − C-S: does the difference channel fix the LUT network? (95 % CI above 0)
- **D3 (descriptive):** Cd − E-S and Cd − Cenv. **D4 (descriptive):** Ed − E-S.
- **Diagnostic:** Cd's training loss against chance.
- Secondary: everything without 04936 and 05091; the 42-s windows.

**Before you start:** Week 6 must have run on this laptop (it downloaded AFDB and saved its runs in `~/streamlut_drive/w6/`). This notebook writes its own code folder (`code_w6c`), so it can run next to Week 6b or Week 7.
- **Run:** Run → Run All Cells. **Time:** about 30 minutes. If it stops, Run All Cells again: finished runs are skipped.
- **At the end, send back `~/streamlut_drive/w6c/w6c_report.json`.**"""

C_PIP = """# 1. The environment (laptop): torch-dwn and scikit-learn
import importlib, importlib.metadata as md, subprocess, sys
try:
    md.version('scikit-learn')
except md.PackageNotFoundError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'scikit-learn'])
    importlib.invalidate_caches()
print('torch-dwn', md.version('torch-dwn'), '| scikit-learn', md.version('scikit-learn'))"""

C_SETUP = """# 2. Folders and GPU (this laptop): code in ~/streamlut_drive/code_w6c, results in ~/streamlut_drive/w6c
import os, sys, json, time, platform
from pathlib import Path
ROOT = Path(os.environ.get('STREAMLUT_DATA', str(Path.home() / 'streamlut_drive')))
CODE = str(ROOT / 'code_w6c/streamlut')
for d in (Path(CODE), ROOT / 'w6c/runs', ROOT / 'w6c/models'):
    d.mkdir(parents=True, exist_ok=True)
import torch
if not torch.cuda.is_available():
    raise RuntimeError('PyTorch sees no GPU. In Ubuntu, `nvidia-smi` must show the RTX 5060 (setup guide, step 5).')
DEVICE = 'cuda'
REPORT = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'python': platform.python_version(), 'machine': 'laptop',
          'torch': torch.__version__, 'torch_dwn': md.version('torch-dwn'), 'gpu': torch.cuda.get_device_name(0)}
print('GPU:', REPORT['gpu'], '| folder:', ROOT)"""

MD_CODE = """## Project code
The next cells write the package to `~/streamlut_drive/code_w6c/streamlut/` (the same code as Weeks 6b/7; nothing in it changes for this week: the difference is taken in the data cell)."""

C_IMPORT = """# 4. Import the code and run every self-test (the GPU checks take about a minute)
sys.path.insert(0, str(Path(CODE).parent))
import importlib
import numpy as np
import streamlut
from streamlut import cwru, streams, protocol, sanity, pilot_np, models, pu, afdb
for m in (streamlut, cwru, streams, protocol, sanity, pilot_np, models, pu, afdb):
    importlib.reload(m)
assert Path(streamlut.__file__).parent == Path(CODE), streamlut.__file__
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
AFDB as Week 6 downloaded it, read with the same reader, the same folds; plus each record's first difference."""

C_DATA = """# 5. AFDB from Week 6, the first difference of every record, and per-fold thresholds of the difference
RAW = ROOT / 'afdb/raw'
miss = [f'{r}.{e}' for r in afdb.RECORDS for e in ('hea', 'dat', 'atr') if not (RAW / f'{r}.{e}').exists()]
if miss:
    raise FileNotFoundError(f'AFDB is not in {RAW} (Week 6 downloads it): ' + ', '.join(miss[:6]))
w6rep = json.loads((ROOT / 'w6/w6_report.json').read_text())
assert w6rep['af_hash'] == AF_HASH, 'the AF protocol differs from Week 6'
assert w6rep['reader'].startswith('own'), 'Week 6 used wfdb for every record; this notebook reads with our reader'
REC, RSUM = {}, {}
for rec in afdb.RECORDS:
    r = afdb.load_record(RAW, rec, P)
    r['d'] = np.diff(r['x'], prepend=r['x'][:1]).astype(np.int16)
    REC[rec], RSUM[rec] = r, afdb.record_summary(r)
FOLDS = afdb.make_folds({r: RSUM[r]['af_frac'] for r in afdb.RECORDS}, P['n_folds'])
assert FOLDS == json.loads((ROOT / 'afdb/folds.json').read_text()) == w6rep['folds'], 'the folds differ from Week 6'
FD = {}
for f, test in enumerate(FOLDS):
    train = [r for r in afdb.RECORDS if r not in test]
    sub = np.concatenate([REC[r]['d'][REC[r]['valid'] & (afdb.af_label(REC[r]['rhythm']) >= 0)][::P['thr_stride']] for r in train])
    FD[f] = dict(test=test, train=train, thr=pilot_np.thermometer_thresholds([sub], 32), scale=float(sub.astype(np.float64).std()))
    q = np.percentile(sub, [1, 50, 99])
    print(f"fold {f}: {len(train)} training records | d percentiles 1/50/99: {q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f} | "
          f"thresholds {FD[f]['thr'][0]:.1f} ... {FD[f]['thr'][-1]:.1f} | scale {FD[f]['scale']:.1f}")
REPORT.update(folds=FOLDS, thresholds={str(f): FD[f]['thr'].tolist() for f in FD})"""

C_W6 = """# 5b. Week 6's runs (C-S, E-S, Cenv, Eenv) for the comparisons
W6RUNS = []
for lab in ('C-S', 'E-S', 'Cenv', 'Eenv'):
    for f in range(P['n_folds']):
        r = json.loads((ROOT / f'w6/runs/fold{f}_{lab}.json').read_text())
        assert r['af_hash'] == AF_HASH and sorted(r['per_record']) == sorted(FOLDS[f])
        W6RUNS.append(r)
print(len(W6RUNS), 'Week 6 runs loaded (code', W6RUNS[0]['code_version'] + ')')"""

C_CONFIG = """# 6. The runs, fixed before the first one: Week 6's recipe, the difference as input
TR = pilot_np.TRAIN_PU
CFG = dict(steps=TR['steps'], per_class=24, out_len=TR['out_len'], seed=TR['seed'], lr_dwn=TR['lr_dwn'],
           lr_cnn=TR['lr_cnn'], milestones=list(TR['milestones']), chunk=65536, folds=list(range(P['n_folds'])),
           input='d[t] = x[t] - x[t-1], d = 0 at the first sample')
RUNS_CFG = [dict(label='Cd', kind='C', fe='raw', inp='d'), dict(label='Ed', kind='E', fe='raw', inp='d')]
for rc in RUNS_CFG:
    print(f"  {rc['label']:3s} {'C (streamed LUT network, fixed dilated taps)' if rc['kind'] == 'C' else 'E (causal CNN)'}, "
          f"input: the first difference of the codes")
print(f"{len(RUNS_CFG)} models x {len(CFG['folds'])} folds = {len(RUNS_CFG) * len(CFG['folds'])} runs")
REPORT['cfg'] = dict(CFG, runs=RUNS_CFG)"""

C_RUNONE = """# 7a. One run: train on the fold's training records -> integer model -> scores per sample of every test record -> AF metrics
def run_one(f, rc, steps=None, max_test_s=None, save=True):
    d = FD[f]
    t0 = time.time()
    steps = steps or CFG['steps']
    fe = pilot_np.FE_RAW
    model = models.build(rc['kind'], 'S', d['thr'], scale=d['scale'], seed=CFG['seed'], n_classes=2,
                         sizes=pilot_np.SIZES_PU, fe=fe)
    recs = [dict(REC[r], x=REC[r][rc['inp']]) for r in d['train']]
    sampler = afdb.AFSampler(recs, model.R - 1 + CFG['out_len'], CFG['per_class'], seed=1000 + f)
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
        x = REC[r][rc['inp']]
        n = len(x) if not max_test_s else min(len(x), int(max_test_s * P['fs']))
        t1 = time.time()
        sc = models.stream_scores(scorer, x[:n], chunk=CFG['chunk'], device=DEVICE)
        t2 = time.time()
        per[r] = afdb.record_stats(afdb.decisions(sc, P['ema_bits']), REC[r]['rhythm'][:n], REC[r]['valid'][:n], P)
        t_score, t_eval, n_s = t_score + t2 - t1, t_eval + time.time() - t2, n_s + n
        del sc
    out = dict(fold=f, label=rc['label'], kind=rc['kind'], fe=rc['fe'], inp=rc['inp'], steps=steps, cost=cost, R=int(model.R),
               train_curve=curve, train_s=round(t_train, 1), score_s=round(t_score, 1), eval_s=round(t_eval, 1),
               n_scored=n_s, total_s=round(time.time() - t0, 1), gpu_peak_mb=round(gpu_mb), per_record=per,
               metrics=afdb.aggregate(list(per.values())), af_hash=AF_HASH, code_version=streamlut.__version__)
    if rc['kind'] == 'E':
        out['cnn'] = dict(scale=d['scale'], fe=fe)
    if save:
        name = f"fold{f}_{rc['label']}"
        if ex is None:
            torch.save(model.state_dict(), ROOT / f'w6c/models/{name}.pt')
        else:
            pilot_np.save_export(ROOT / f'w6c/models/{name}_int.npz', ex)
        (ROOT / f'w6c/runs/{name}.json').write_text(json.dumps(pilot_np.jsonable(out)))
    del model, scorer
    torch.cuda.empty_cache()
    return out


def loss_end(r):
    return float(np.mean([c[1] for c in r['train_curve'][-3:]])) if r.get('train_curve') else float('nan')


def line(r):
    m, c = r['metrics'], r['cost']
    hw = f"LUT+SRL {c['lut_eq']:,}" if c.get('kind') == 'dwn' else f"{c.get('macs_per_sample', 0):,} MAC/sample"
    return (f"{r['label']:5s} fold {r['fold']} | F1 {m['macro_f1']:.3f} (Se {m['se']:.3f}, Sp {m['sp']:.3f}) | "
            f"episodes Se {m['ep_se']:.2f} +P {m['ep_ppv']:.2f} | FA/h {m['fa_per_h']:.2f} | 42-s windows acc {m['win_acc']:.3f} | "
            f"{hw} | training loss at the end {loss_end(r):.3f} (chance 0.693) | {r.get('total_s', 0):.0f} s")"""

C_SMOKE = """# 7b. Smoke test: each model for 20 steps on fold 0, scoring 30 min of each test record (nothing saved), then a time estimate
t_all, est = time.time(), 0.0
n_test = {f: sum(len(REC[r]['x']) for r in FD[f]['test']) for f in CFG['folds']}
for rc in RUNS_CFG:
    r = run_one(0, rc, steps=20, max_test_s=1800, save=False)
    per_step, per_sample = r['train_s'] / 20, (r['score_s'] + r['eval_s']) / max(r['n_scored'], 1)
    print(f"smoke {rc['label']:3s}: {1000 * per_step:6.0f} ms/step | scoring + metrics {1e6 * per_sample:.2f} us/sample | "
          f"GPU peak {r['gpu_peak_mb']:,} MB")
    est += sum(per_step * CFG['steps'] + per_sample * n_test[f] + 15 for f in CFG['folds'])
print(f'smoke test PASS ({time.time() - t_all:.0f} s). All runs need about {est / 60:.0f} min (finished runs are skipped).')
REPORT['estimate_min'] = round(est / 60)"""

MD_RUNS = """## The runs
One line per finished run. If it stops, Run All Cells again: finished runs are skipped."""

C_MAIN = """# 8. All runs (Cd first); finished runs are loaded and skipped
RUNS = []
for rc in RUNS_CFG:
    for f in CFG['folds']:
        path = ROOT / f"w6c/runs/fold{f}_{rc['label']}.json"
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

C_SUMMARY = """# 9. Summary with Week 6's models, record-bootstrap CIs, and the questions D1-D4 (a few minutes)
import pandas as pd
LAB = ['C-S', 'Cenv', 'Cd', 'E-S', 'Eenv', 'Ed']
by = {(r['fold'], r['label']): r for r in RUNS + W6RUNS}
STATS = {}
for lab in LAB:
    per = {}
    for f in CFG['folds']:
        per.update(by[(f, lab)]['per_record'])
    STATS[lab] = [per[r] for r in afdb.RECORDS]
KEEP = [i for i, r in enumerate(afdb.RECORDS) if r not in afdb.SUSPECT]
def summarize(idx):
    return {lab: dict(metrics=afdb.aggregate([STATS[lab][i] for i in idx]), ci=afdb.bootstrap_ci([STATS[lab][i] for i in idx]))
            for lab in LAB}
SUM_ALL, SUM_21 = summarize(range(len(afdb.RECORDS))), summarize(KEEP)
LOSS = {lab: [loss_end(by[(f, lab)]) for f in CFG['folds']] for lab in LAB}
def table(S):
    rows = []
    for lab in LAB:
        m, ci = S[lab]['metrics'], S[lab]['ci']
        rows.append({'model': lab, 'F1': m['macro_f1'], 'F1 CI': f"[{ci['macro_f1'][0]:.3f}, {ci['macro_f1'][1]:.3f}]",
                     'Se': m['se'], 'Sp': m['sp'], 'PPV': m['ppv'], 'episode Se': m['ep_se'], 'episode +P': m['ep_ppv'],
                     'duration Se': m['dur_se'], 'duration +P': m['dur_ppv'], 'onset delay s': m['delay_med_s'],
                     'FA/h': m['fa_per_h'], '42-s acc': m['win_acc'], 'training loss (end)': float(np.mean(LOSS[lab]))})
    return pd.DataFrame(rows).set_index('model')
print('All 23 records (pooled; each record tested once by a model that never saw it). Chance training loss = 0.693:')
display(table(SUM_ALL).round(3))
print('Without 04936 and 05091 (secondary):')
display(table(SUM_21).round(3))
print('Per-fold F1:')
display(pd.DataFrame({lab: [by[(f, lab)]['metrics']['macro_f1'] for f in CFG['folds']] for lab in LAB}).T.round(3))

def comp(a, b, idx):
    return afdb.paired_ci([STATS[a][i] for i in idx], [STATS[b][i] for i in idx])
QUESTIONS = {}
for name, (a, b) in {'D1': ('Cd', 'Ed'), 'D2': ('Cd', 'C-S'), 'D3 vs E-S': ('Cd', 'E-S'), 'D3 vs Cenv': ('Cd', 'Cenv'),
                     'D4': ('Ed', 'E-S')}.items():
    c_all, c_21 = comp(a, b, range(len(afdb.RECORDS))), comp(a, b, KEEP)
    QUESTIONS[name] = dict(a=a, b=b, all=c_all, without_suspect=c_21)
    for tag, c in (('23 records', c_all), ('21 records', c_21)):
        print(f"{name:11s} {a:4s} - {b:4s} [{tag}]: F1 {c['point']['macro_f1']:+.3f} [{c['ci']['macro_f1'][0]:+.3f}, "
              f"{c['ci']['macro_f1'][1]:+.3f}]{' *' if c['excludes_0']['macro_f1'] else ''} | 42-s acc {c['point']['win_acc']:+.3f}")
lo1, hi1 = QUESTIONS['D1']['all']['ci']['macro_f1']
QUESTIONS['D1']['reading'] = 'LUT better' if lo1 > 0 else ('CNN better' if hi1 < 0 else 'no difference shown')
QUESTIONS['D2']['fixed'] = bool(QUESTIONS['D2']['all']['ci']['macro_f1'][0] > 0)
QUESTIONS['loss'] = {lab: LOSS[lab] for lab in LAB}
print(f"\\nD1 (LUT vs CNN, same difference input): {QUESTIONS['D1']['reading']} | "
      f"D2 (the difference channel fixes C): {'YES' if QUESTIONS['D2']['fixed'] else 'not shown'} | "
      f"Cd training loss at the end: {', '.join(f'{v:.3f}' for v in LOSS['Cd'])} (chance 0.693)")
EINHAUS = dict(acc=95.8, f1=95.6, luts=2844, note='BIG model; split unspecified; ~42-s windows at 125 Hz; Spartan-7 S15')
print('\\n42-s windows, all records:')
for lab in LAB:
    m, ci = SUM_ALL[lab]['metrics'], SUM_ALL[lab]['ci']
    print(f"  {lab:5s} accuracy {100 * m['win_acc']:.1f} % [{100 * ci['win_acc'][0]:.1f}, {100 * ci['win_acc'][1]:.1f}] | "
          f"F1 (AF) {100 * m['win_f1_af']:.1f}")
print(f"  Einhaus et al. (reported): accuracy {EINHAUS['acc']} %, F1 {EINHAUS['f1']} % ({EINHAUS['note']})")
SHARE = pd.DataFrame({lab: [100 * np.asarray(s['conf'])[:, 1].sum() / max(np.asarray(s['conf']).sum(), 1) for s in STATS[lab]]
                      for lab in LAB}, index=afdb.RECORDS)
SHARE.insert(0, 'AF % (true)', [100 * RSUM[r]['af_frac'] for r in afdb.RECORDS])
print('\\nPer record: true AF share and the share of scored samples each model calls AF (record-level bias shows here):')
display(SHARE.round(1))"""

C_PLOT = """# 10. Figure: per-record AF share called vs true, and F1 with CIs
import matplotlib.pyplot as plt
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
COL = {'C-S': '#f47230', 'Cenv': '#f47230', 'Cd': '#f47230', 'E-S': '#00b894', 'Eenv': '#00b894', 'Ed': '#00b894'}
MARK = {'C-S': 'o', 'Cenv': 's', 'Cd': 'D', 'E-S': 'o', 'Eenv': 's', 'Ed': 'D'}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
for lab in ('C-S', 'Cd', 'E-S', 'Ed'):
    ax.plot(SHARE['AF % (true)'], SHARE[lab], MARK[lab], color=COL[lab], ms=5, alpha=0.7,
            mfc=COL[lab] if lab in ('C-S', 'E-S') else 'white', label=lab)
ax.plot([0, 100], [0, 100], color=INK2, lw=1, ls='--')
ax.set_xlabel('true AF share of the record (%)', color=INK)
ax.set_ylabel('share called AF (%)', color=INK)
ax.set_title('Each record: called vs true AF share', color=INK, loc='left', fontsize=10)
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
for i, lab in enumerate(LAB):
    m, ci = SUM_ALL[lab]['metrics']['macro_f1'], SUM_ALL[lab]['ci']['macro_f1']
    ax.errorbar([i], [m], yerr=[[m - ci[0]], [ci[1] - m]], fmt=MARK[lab], color=COL[lab], ms=7, capsize=3)
ax.set_xticks(range(len(LAB)))
ax.set_xticklabels(LAB, color=INK)
ax.set_ylabel('per-sample macro-F1 (AF vs non-AF)', color=INK)
ax.set_title('Pooled over 23 records, 95 % CI', color=INK, loc='left', fontsize=10)
for ax in axes:
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(ROOT / 'w6c/afdb_w6c.png', dpi=150)
plt.show()"""

C_REPORT = """# 11. Save the report and send it back
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), runs=RUNS, summary_all=SUM_ALL, summary_without_suspect=SUM_21,
              questions=QUESTIONS, einhaus=EINHAUS, af_share=SHARE.reset_index().to_dict('records'))
(ROOT / 'w6c/w6c_report.json').write_text(json.dumps(pilot_np.jsonable(REPORT)))
short = {lab: round(SUM_ALL[lab]['metrics']['macro_f1'], 3) for lab in LAB}
print(json.dumps(dict(gpu=REPORT['gpu'], f1=short, D1=QUESTIONS['D1']['reading'], D2_fixed=QUESTIONS['D2']['fixed']), indent=1))
print('\\nSaved', ROOT / 'w6c/w6c_report.json', '- send this file back.')"""

C_DONE = """# 12. Done
print('Week 6c finished. Send back', ROOT / 'w6c/w6c_report.json', '(JupyterLab: right-click it -> Download).')"""


def cells():
    out = [("markdown", MD_INTRO, ""), ("code", C_PIP, "local"), ("code", C_SETUP, "local"), ("markdown", MD_CODE, "")]
    for name in PACKAGE:
        body = (HERE / "streamlut" / name).read_text()
        out.append(("code", "%%writefile {CODE}/" + name + "\n" + body, f"write:{name}"))
    out += [("code", C_IMPORT, ""), ("markdown", MD_DATA, ""), ("code", C_DATA, ""), ("code", C_W6, ""),
            ("code", C_CONFIG, ""), ("code", C_RUNONE, ""), ("code", C_SMOKE, ""), ("markdown", MD_RUNS, ""),
            ("code", C_MAIN, ""), ("code", C_SUMMARY, ""), ("code", C_PLOT, ""), ("code", C_REPORT, ""),
            ("code", C_DONE, "")]
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_w6c_diff_local.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
