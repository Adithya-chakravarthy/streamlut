"""Builds paper2_w9_cnn_hls_local.ipynb (Week 9, laptop): the CNN baselines (E-S, Eenv) in fixed
point, their accuracy at 8 and 16 bits on the whole test set, and the Vitis HLS files that put the
chosen one on the same FPGAs as the LUT networks (C:\\streamlut_cnn, built on Windows by
hls_host.py).

Each cell is (kind, source, tag). Tags: 'local' = needs the laptop setup (replaced by stand-ins
in the glue test), 'write:<file>' = %%writefile of a package file, '' = plain code.
"""
import json
import sys
from pathlib import Path

from build_notebook import to_ipynb

HERE = Path(__file__).resolve().parent
PACKAGE = ("__init__.py", "cwru.py", "streams.py", "protocol.py", "sanity.py", "pilot_np.py",
           "models.py", "pu.py", "afdb.py", "rtl.py", "cnnq.py", "cnn_hls.py", "hls_host.py")

MD_INTRO = """# StreamLUT — Week 9 on the laptop: the CNN baseline on the same FPGA

**Before you start:**
- The same data and models as Week 6b: `~/streamlut_drive/w3`, `w4/models` and `w5d/models`.
- The GPU is optional (only used for one check). It needs about 3 GB of memory.
- **Run:** Run → Run All Cells. **Time:** about 10–20 minutes.

**What it does (the rules are fixed before any number is seen):**
1. **Loads the seed-0 CNN baselines,** E-S and Eenv, folds 0–2: the CNNs of every table so far.
2. **Checks the NumPy copy against the trained model.** The notebook computes the CNN's float model in NumPy and checks it against the model itself (models.stream_scores).
3. **Fixed point, two widths, no retraining:**
   - weights: 8 or 16 bits, a power-of-two scale per output channel;
   - activations: 8 or 16 bits, unsigned (after ReLU), a power-of-two scale per layer, set on training data;
   - 64-bit-safe accumulators.
   The first layer reads the integer code, envelope and speed bit directly. Every operation is an integer one.
4. **Accuracy on validation and test, both tasks,** with the same integer decision stage as the LUT networks, at float, 8 bits and 16 bits.
5. **The width rule:** 8 bits if, for both models and both tasks, the validation macro-F1 (fold mean) is within 0.01 of the float model's; otherwise 16 bits. Validation only, so the test numbers don't choose.
6. **Writes `C:\\streamlut_cnn\\` for fold 0 (E-S and Eenv):**
   - the C++ for Vitis HLS (the C++ is compiled here with g++ first and checked bit for bit);
   - test vectors;
   - one Tcl script per build: three variants × two chips;
   - `hls_host.py`, which runs everything on Windows.

**The two hardware variants of the same CNN (100 MHz):**
- **RT and RT2:** one multiply-accumulate per clock, enough for the 16-kHz stream (two formulations of the same arithmetic; RT2 was added on 6 Dec after Vitis HLS crashed on RT).
- **FAST:** each output channel's 3 × 16 products at once.

**At the end, send back `~/streamlut_drive/w9/w9_report.json`.** Then run `hls_host.py` (the last cell prints how)."""

C_SETUP = """# 2. Folders (this laptop): code in ~/streamlut_drive/code_w9, results in ~/streamlut_drive/w9, HLS files in C:\\\\streamlut_cnn
import os, sys, json, time, platform
from pathlib import Path
ROOT = Path(os.environ.get('STREAMLUT_DATA', str(Path.home() / 'streamlut_drive')))
CODE = str(ROOT / 'code_w9/streamlut')
W9 = ROOT / 'w9'
HLS = Path('/mnt/c/streamlut_cnn') if Path('/mnt/c').is_dir() else W9 / 'hls'
HLS_WIN = 'C:/streamlut_cnn' if str(HLS).startswith('/mnt/c') else str(HLS)
for d in (Path(CODE), W9, HLS):
    d.mkdir(parents=True, exist_ok=True)
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
REPORT = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'python': platform.python_version(), 'machine': 'laptop',
          'torch': torch.__version__, 'device': DEVICE, 'cpu_count': os.cpu_count()}
mem = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
REPORT['memory_gb'] = dict(total=round(mem['MemTotal'] / 2 ** 20, 1), available=round(mem['MemAvailable'] / 2 ** 20, 1))
print('results:', W9, '| HLS files:', HLS, '| device:', DEVICE, f"| memory available: {REPORT['memory_gb']['available']} GB")"""

MD_CODE = """## Project code
The next cells write the package to `~/streamlut_drive/code_w9/streamlut/`. New this week:
- `cnnq.py`: the CNN in fixed point;
- `cnn_hls.py`: its C++ for Vitis HLS;
- `hls_host.py`: the Windows script that runs Vitis."""

C_IMPORT = """# 4. Import the code and run the self-tests (the C++ one compiles with g++)
sys.path.insert(0, str(Path(CODE).parent))
import importlib
import numpy as np
import streamlut
from streamlut import cwru, streams, protocol, pilot_np, models, pu, rtl, cnnq, cnn_hls
for m in (streamlut, cwru, streams, protocol, pilot_np, models, pu, rtl, cnnq, cnn_hls):
    importlib.reload(m)
assert Path(streamlut.__file__).parent == Path(CODE), streamlut.__file__
protocol.self_test()
pilot_np.self_test()
pu.self_test()
cnnq.self_test()
assert cnn_hls.self_test() is not None, 'g++ is missing: in a terminal, sudo apt install -y g++'
P = pu.PROTOCOL
REPORT.update(code_version=streamlut.__version__, protocol_pu_hash=protocol.protocol_hash(P), v14=pilot_np.V14)
print('code', streamlut.__version__)"""

C_DATA = """# 5. The Week 3 data (fold by fold) and the seed-0 CNNs: E-S (Week 4) and Eenv (Week 5d)
W3 = ROOT / 'w3'
w3rep = json.loads((W3 / 'w3_report.json').read_text())
assert w3rep['data_version'] == pu.DATA_VERSION and w3rep['protocol_pu_hash'] == protocol.protocol_hash(P)
folds = {int(k): v for k, v in json.loads((W3 / 'pu_folds.json').read_text()).items()}
MODEL_DIRS = [ROOT / 'w4/models', ROOT / 'w5d/models', ROOT / 'w4', ROOT / 'w5d']
def find_model(name):
    return next((d / name for d in MODEL_DIRS if (d / name).exists()), None)
LABELS = {'E-S': pilot_np.FE_RAW, 'Eenv': pilot_np.FE_PHYS}
FILES = {(f, lab): find_model(f'fold{f}_{lab}.pt') for f in sorted(folds) for lab in LABELS}
miss = [f'fold{f}_{lab}' for (f, lab), p in FILES.items() if p is None]
if miss:
    raise FileNotFoundError('CNN models not found in w4/models or w5d/models: ' + ', '.join(miss))
GROUP = lambda rid: pu.parse_rid(rid)[0]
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
    allc = np.concatenate([c for cs in train.values() for c in cs])
    env = np.concatenate([pilot_np.envelope_np(c) for cs in train.values() for c in cs])
    DATA[f] = dict(train=train, side=side, val=val, test=test, scale=float(allc.astype(np.float64).std()),
                   scale_env=float(env.astype(np.float64).std()),
                   val_bin=[pilot_np.binary_episode(e) for e in val], test_bin=[pilot_np.binary_episode(e) for e in test],
                   val_speed=[pilot_np.speed_bit(e['cond']) for e in val], test_speed=[pilot_np.speed_bit(e['cond']) for e in test])
    del allc, env
    print(f"fold {f}: {len(val)} validation and {len(test)} test episodes | scale {DATA[f]['scale']:.1f}, envelope {DATA[f]['scale_env']:.1f}")"""

C_FLOAT = """# 6. The float model in NumPy (cnnq.float_forward) against the trained model itself (models.stream_scores)
PARAMS, FCHECK = {}, {}
for (f, lab), path in sorted(FILES.items()):
    d, fe = DATA[f], LABELS[lab]
    m = models.build('E', 'S', None, scale=d['scale'], n_classes=3, sizes=pilot_np.SIZES_PU, fe=fe, scale_env=d['scale_env'])
    m.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    PARAMS[(f, lab)] = cnnq.params_from_state(m.state_dict(), fe, d['scale'], d['scale_env'])
    e = d['test'][0]
    x = e['x'][:40000]
    ref = models.stream_scores(m, x, device=DEVICE, speed=d['test_speed'][0])
    got = cnnq.float_forward(PARAMS[(f, lab)], x, d['test_speed'][0])
    rel = float(np.abs(ref - got).max() / max(np.abs(ref).max(), 1e-9))
    FCHECK[f'{lab} fold {f}'] = rel
    print(f'{lab} fold {f}: largest difference {rel:.2e} of the largest logit', 'OK' if rel < 1e-4 else 'DIFFERENT')
    del m
assert max(FCHECK.values()) < 1e-4, 'the NumPy model differs from the trained CNN: send me this output'"""

C_QUANT = """# 7. Fixed point at 8 and 16 bits: activation levels from the training measurements (6 per class, 40,000 samples each)
QS, LEVELS = {}, {}
for (f, lab), Pm in sorted(PARAMS.items()):
    d = DATA[f]
    cal = []
    for c, xs in sorted(d['train'].items()):
        idx = np.linspace(0, len(xs) - 1, min(6, len(xs))).round().astype(int)
        cal += [(xs[i][:40000], d['side'][c][i]) for i in idx]
    LEVELS[(f, lab)] = cnnq.calibrate(Pm, cal)
    for bits in (8, 16):
        QS[(f, lab, bits)] = cnnq.quantize(Pm, LEVELS[(f, lab)], bits, bits)
    q8 = QS[(f, lab, 8)]
    print(f"{lab} fold {f}: activation levels {np.round(LEVELS[(f, lab)], 2).tolist()} | 8-bit exponents {q8['f']}, "
          f"input shifts {q8['in_shift'].tolist()}")"""

C_SCORE = """# 8. Accuracy: every validation and test episode, float / 8 / 16 bits, both tasks (6 model-folds in parallel)
import concurrent.futures as cf, multiprocessing as mp, warnings
warnings.filterwarnings('ignore', message='.*multi-threaded.*fork.*')


def ev(f, vs, ts, stage):
    d = DATA[f]
    e = lambda v, ve, t, te, C: pilot_np.evaluate_run_v14(v, ve, t, te, P=P, n_classes=C, group_of=GROUP, stage=stage, light=True)
    bs = pilot_np.binary_counts if stage == 'int' else pilot_np.binary_scores
    out = dict(binary=e([bs(s) for s in vs], d['val_bin'], [bs(s) for s in ts], d['test_bin'], 2),
               three=e(vs, d['val'], ts, d['test'], 3))
    return {t: dict(val=out[t]['val']['macro_f1'], test=out[t]['test']['macro_f1'], test_full=out[t]['test']) for t in out}


def score_one(key):
    f, lab = key
    d, Pm = DATA[f], PARAMS[key]
    res, t0 = {}, time.time()
    for variant in ('float', 8, 16):
        fn = (lambda x, sp: cnnq.float_forward(Pm, x, sp)) if variant == 'float' else \\
             (lambda x, sp, q=QS[(f, lab, variant)]: cnnq.int_forward(q, x, sp))
        vs = [fn(e['x'], sp) for e, sp in zip(d['val'], d['val_speed'])]
        ts = [fn(e['x'], sp) for e, sp in zip(d['test'], d['test_speed'])]
        r = ev(f, vs, ts, 'float' if variant == 'float' else 'int')
        if variant == 'float':
            fts = ts
        else:                                   # the integer stage on integer scores against the float stage on float scores
            r['decisions_vs_float'] = pilot_np.decisions_differ(fts, ts)
        res[str(variant)] = r
    return key, res, round(time.time() - t0, 1)


ACC = {}
keys = sorted(PARAMS)
mem = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
WORKERS = max(1, min(len(keys), (os.cpu_count() or 2) // 2, int(mem['MemAvailable'] / 2 ** 20 // 1.0)))
print(f'{len(keys)} model-folds, {WORKERS} at a time')
try:
    with cf.ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context('fork')) as pool:
        for fut in cf.as_completed([pool.submit(score_one, k) for k in keys]):
            key, res, secs = fut.result()
            ACC[key] = res
            print(f"{key[1]} fold {key[0]} ({secs:.0f} s): " + " | ".join(
                f"{v}: healthy vs damaged {res[v]['binary']['test']:.3f}, 3 classes {res[v]['three']['test']:.3f}" for v in ('float', '8', '16')), flush=True)
except Exception as e:
    print('parallel run failed (', repr(e), ') - continuing one at a time')
    for k in keys:
        if k not in ACC:
            key, res, secs = score_one(k)
            ACC[key] = res
            print(f"{key[1]} fold {key[0]} ({secs:.0f} s): " + " | ".join(
                f"{v}: {res[v]['binary']['test']:.3f} / {res[v]['three']['test']:.3f}" for v in ('float', '8', '16')), flush=True)"""

C_CHOOSE = """# 9. The width rule (validation only): 8 bits if every model and task is within 0.01 of float, else 16
import pandas as pd
rows = []
for lab in LABELS:
    for task in ('binary', 'three'):
        row = dict(model=lab, task='healthy vs damaged' if task == 'binary' else '3 classes')
        for v in ('float', '8', '16'):
            row[f'val {v}'] = round(float(np.mean([ACC[(f, lab)][v][task]['val'] for f in sorted(folds)])), 4)
            row[f'test {v}'] = round(float(np.mean([ACC[(f, lab)][v][task]['test'] for f in sorted(folds)])), 4)
        rows.append(row)
TABLE = pd.DataFrame(rows)
display(TABLE)
GAP8 = max(abs(r['val 8'] - r['val float']) for r in rows)
WIDTH = 8 if GAP8 <= 0.01 else 16
print(f'largest 8-bit validation gap {GAP8:.4f} -> the hardware CNN uses {WIDTH} bits')"""

C_HLS = """# 10. The Vitis HLS files for fold 0 (E-S and Eenv), checked here with g++ first, and the Windows script
import shutil, subprocess, re
f0 = sorted(folds)[0]
NAMES = {'E-S': f'es_f{f0}', 'Eenv': f'eenv_f{f0}'}
GEN = {}
for lab, name in NAMES.items():
    Q = QS[(f0, lab, WIDTH)]
    d = DATA[f0]
    a = 0
    b = next((i for i in range(1, len(d['test'])) if d['test_speed'][i] != d['test_speed'][0]), len(d['test']) - 1)
    streams_ = [(d['test'][a]['x'][:1500], d['test_speed'][a]), (d['test'][b]['x'][:1000], d['test_speed'][b])]
    folder = HLS / name
    shutil.rmtree(folder, ignore_errors=True)
    info = cnn_hls.write_model(folder, Q, name, streams_, data_dir=f'{HLS_WIN}/{name}')
    # the same C++ with g++ on the same vectors (64-bit types), RT and FAST
    tmp = W9 / 'gxx' / name
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(folder, tmp)
    (tmp / 'tb_paths.h').write_text(f'#define DATA_DIR "{tmp}"\\n')
    ok = {}
    for variant, flag in (('rt', []), ('rt2', ['-DRT2']), ('fast', ['-DFAST'])):
        exe = str(tmp / f'sim_{variant}')
        cmd = ['g++', '-O2', '-w', '-o', exe, '-I', str(tmp), str(tmp / 'cnn.cpp'), str(tmp / 'cnn_tb.cpp')] + flag
        subprocess.run(cmd, check=True)
        out = subprocess.run([exe], capture_output=True, text=True).stdout
        ok[variant] = 'PASS: bit-exact' in out
        print(f'{name} {variant}: g++ C simulation -> {out.strip().splitlines()[-2]}')
    GEN[name] = dict(model=lab, fold=f0, bits=WIDTH, vectors=info, gxx=ok, bounds=cnn_hls.bounds(Q),
                     macs_per_sample=pilot_np.cnn_cost(Q['channels'], n_classes=Q['n_classes'], in_ch=Q['n_in'])['macs_per_sample'], R=Q['R'],
                     out_exp=Q['out_exp'], f=Q['f'], in_shift=Q['in_shift'].tolist())
assert all(all(g['gxx'].values()) for g in GEN.values()), 'the C++ differs from the integer model: send me this output'
COMPS = cnn_hls.components(list(NAMES.values()))
(HLS / 'tcl').mkdir(exist_ok=True)
for c in COMPS:
    (HLS / 'tcl' / f"{c['name']}.tcl").write_text(cnn_hls.component_tcl(HLS_WIN, c['model'], c['variant'], c['part'], c['csim']))
(HLS / 'components.json').write_text(json.dumps(COMPS, indent=1))
shutil.copy(Path(CODE) / 'hls_host.py', HLS / 'hls_host.py')
STEPS = \"\"\"CNN baseline on the FPGA (Vitis HLS 2025.1), on Windows:
 1. Command Prompt (Start -> type cmd -> Enter):
        cd C:\\\\streamlut_cnn
        python hls_host.py
    12 builds (E-S and Eenv; RT2, RT and FAST; XC7A35T and XC7S15), about 60-100 minutes; each prints a line.
 2. Send C:\\\\streamlut_cnn\\\\hls_summary.json and C:\\\\streamlut_cnn\\\\hls_reports.zip.
\"\"\"
(HLS / 'README.txt').write_text(STEPS)
print(f'{len(COMPS)} builds written to {HLS}:', ', '.join(c['name'] for c in COMPS))"""

C_REPORT = """# 11. Save the report, and the Windows steps
def slim(acc):
    return {v: {t: dict(val=r[t]['val'], test=r[t]['test']) for t in ('binary', 'three')} | (
        {'decisions_vs_float': r.get('decisions_vs_float')} if v != 'float' else {}) for v, r in acc.items()}
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), float_check=FCHECK, width=WIDTH, gap8=GAP8,
              table=TABLE.to_dict('records'), accuracy={f'{lab} fold {f}': slim(ACC[(f, lab)]) for (f, lab) in sorted(ACC)},
              levels={f'{lab} fold {f}': LEVELS[(f, lab)] for (f, lab) in sorted(LEVELS)}, hls=GEN,
              components=[c['name'] for c in COMPS], hls_folder=str(HLS))
(W9 / 'w9_report.json').write_text(json.dumps(pilot_np.jsonable(REPORT)))
print(STEPS)
print('Saved', W9 / 'w9_report.json', '- send this file back (JupyterLab: right-click it -> Download).')"""

MD_NEXT = """## Next
1. Send `~/streamlut_drive/w9/w9_report.json`.
2. Run `python hls_host.py` in `C:\\streamlut_cnn` (the last cell printed how).
3. Send `hls_summary.json` and `hls_reports.zip`.

With them, the paper's main table compares the LUT networks with the CNN at equal accuracy on the same chips: LUTs, flip-flops, DSPs, BRAM, clocks per sample and throughput."""


def cells():
    out = [("markdown", MD_INTRO, ""), ("code", C_SETUP, "local"), ("markdown", MD_CODE, "")]
    for name in PACKAGE:
        body = (HERE / "streamlut" / name).read_text()
        out.append(("code", "%%writefile {CODE}/" + name + "\n" + body, f"write:{name}"))
    out += [("code", C_IMPORT, ""), ("code", C_DATA, ""), ("code", C_FLOAT, ""), ("code", C_QUANT, ""),
            ("code", C_SCORE, ""), ("code", C_CHOOSE, ""), ("code", C_HLS, ""), ("code", C_REPORT, ""),
            ("markdown", MD_NEXT, "")]
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_w9_cnn_hls_local.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
