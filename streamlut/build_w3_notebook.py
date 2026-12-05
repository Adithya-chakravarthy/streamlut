"""Builds paper2_w3_paderborn.ipynb (Week 3: Paderborn download, checks, bearing-wise folds,
12-bit codes, evaluation streams, difficulty check) from the tested streamlut/ files.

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

MD_INTRO = """# StreamLUT — Week 3: Paderborn data (download, checks, bearing-wise folds, streams)

**This week needs no GPU.** Choose Runtime → Change runtime type → **CPU** → Save, which saves your GPU units. Then Runtime → **Run all**.

**Time:** 30–60 minutes, mostly downloading about 4.8 GB (29 bearings) from the Paderborn server. If that server fails, the Zenodo mirror is used instead. Keep this tab open. If Colab disconnects, choose **Run all** again: bearings already prepared are skipped.

What it does:
1. Mounts Drive and makes sure a RAR extractor is installed.
2. Writes the project code to Drive, adding the new `pu.py`, and runs the self-tests.
3. For each bearing: downloads the archive, checks all 80 measurements (4 operating conditions × 20), decimates the vibration from 64 kHz to 16 kHz, and saves it in Drive. Each archive is deleted from the Colab disk afterwards.
4. Prints the data checks.
5. Makes 3 **bearing-wise** folds.
   - Every healthy and real-damage bearing is in exactly one test set.
   - Validation uses one other bearing per class.
   - The 12 artificially damaged bearings are prepared for optional extra training only.
6. Converts the data to 12-bit codes, using a full scale from each fold's training bearings, and builds the evaluation streams: 60 test and 30 validation episodes per fold.
   - Each episode is one operating condition: healthy | healthy | fault | same fault.
   - The control splices join different bearings.
7. Plots one episode and runs the difficulty check, a random forest on window features that is not a paper baseline.
8. Saves `w3/w3_report.json`. **Send that file back.**
9. Disconnects the runtime."""

C_SETUP = """# 1. Google Drive, folders and a RAR extractor
import os, sys, json, time, shutil, subprocess, platform
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
ROOT = Path('/content/drive/MyDrive/streamlut')
CODE = str(ROOT / 'code/streamlut')
LOCAL = Path('/content/pu_work')            # archives and extracted files stay on the Colab disk
for d in ('code/streamlut', 'pu/b16k', 'w3'):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
(LOCAL / 'rar').mkdir(parents=True, exist_ok=True)
TOOLS = ('unrar', '7z', 'unar', 'bsdtar')
if not any(shutil.which(t) for t in TOOLS):
    subprocess.run('apt-get -qq update && (apt-get -qq install -y unrar || apt-get -qq install -y unar)',
                   shell=True)
print('RAR extractor:', [t for t in TOOLS if shutil.which(t)] or 'NONE - ask for help')
REPORT = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'python': platform.python_version(),
          'rar_tool': [t for t in TOOLS if shutil.which(t)][:1]}
print('Drive folder:', ROOT)"""

MD_CODE = """## Project code
The next cells write the package to `MyDrive/streamlut/code/streamlut/`. The new file is `pu.py`. `streams.py` and `sanity.py` gain optional arguments, and their behaviour for CWRU is unchanged."""

C_IMPORT = """# 3. Import the code and run the self-tests
sys.path.insert(0, str(ROOT / 'code'))
import importlib
import numpy as np
import streamlut
from streamlut import cwru, streams, protocol, sanity, pilot_np, pu
for m in (streamlut, cwru, streams, protocol, sanity, pilot_np, pu):
    importlib.reload(m)
protocol.self_test()
pilot_np.self_test()
pu.self_test()
P = pu.PROTOCOL
REPORT.update(code_version=streamlut.__version__, data_version=pu.DATA_VERSION, protocol_pu=P,
              protocol_pu_hash=protocol.protocol_hash(P))
_ = (ROOT / 'w3/protocol_pu.json').write_text(json.dumps(P, indent=1))"""

MD_DATA = """## Download and prepare every bearing
One line per bearing. Measurements that fail a check are listed in the next cell and left out. (KA08's `N15_M01_F10_KA08_2` is known to be unreadable; KA08 is training-only.)"""

C_PREPARE = """# 4. Download, check and decimate every bearing (bearings already in Drive are skipped)
USE = pu.bearing_table(use_artificial=True)
B16K = ROOT / 'pu/b16k'
CHECKS_PATH = ROOT / 'pu/checks.json'
checks = json.loads(CHECKS_PATH.read_text()) if CHECKS_PATH.exists() else {}
t_all = time.time()
for i, row in enumerate(USE, 1):
    code = row['code']
    if (B16K / f'{code}.npz').exists() and code in checks:
        print(f'[{i:2d}/{len(USE)}] {code}: already prepared')
        continue
    src = pu.download(LOCAL / 'rar', [code])
    rows, sig, unexpected = pu.process_bearing(LOCAL / 'rar' / f'{code}.rar', LOCAL / 'mat', code)
    np.savez(B16K / f'{code}.npz', **sig)
    checks[code] = dict(cls=row['cls'], origin=row['origin'], source=src[code], rows=rows,
                        unexpected=unexpected)
    CHECKS_PATH.write_text(json.dumps(checks))
    (LOCAL / 'rar' / f'{code}.rar').unlink(missing_ok=True)       # free the Colab disk
    durs = [r['dur_s'] for r in rows if r['ok']]
    notes = sorted({r['note'] for r in rows if r['note']})
    print(f"[{i:2d}/{len(USE)}] {code} ({row['cls']}, {row['origin']}): "
          f"{sum(r['ok'] for r in rows)}/{len(rows)} measurements ok"
          + (f", {min(durs):.2f}-{max(durs):.2f} s" if durs else '')
          + (f" | {'; '.join(notes)}" if notes else ''), flush=True)
print(f'done in {(time.time() - t_all) / 60:.1f} min')"""

C_CHECKS = """# 5. Data checks: one line per bearing, then every measurement that failed
import pandas as pd
T = pd.DataFrame([r for c in checks.values() for r in c['rows']])
T['cls'] = T['code'].map(pu.class_of)
per = T.groupby('code', sort=False).agg(cls=('cls', 'first'), ok=('ok', 'sum'), n=('ok', 'size'),
                                        dur_min=('dur_s', 'min'), dur_max=('dur_s', 'max'),
                                        rms=('rms', 'median'))
display(per)
bad = T[~T['ok']]
print(f"{int(T['ok'].sum())}/{len(T)} measurements pass the checks")
if len(bad):
    display(bad[['stem', 'dur_s', 'note']])
print('Median RMS of the raw vibration per class and operating condition:')
display(T[T['ok']].pivot_table(index='cls', columns='cond', values='rms', aggfunc='median').round(3))
REPORT['checks'] = dict(n_ok=int(T['ok'].sum()), n=int(len(T)),
                        failed=bad[['stem', 'note']].to_dict('records'),
                        sources={c: v['source'] for c, v in checks.items()},
                        unexpected={c: v['unexpected'] for c, v in checks.items() if v['unexpected']})"""

MD_FOLDS = """## Folds, 12-bit codes and streams
The test bearings rotate over the 3 folds. The ADC full scale comes from each fold's training bearings only, using the same rule as for CWRU."""

C_FOLDS = """# 6. Bearing-wise folds and 12-bit codes
sig = {}                                    # stem -> 16 kHz float32, healthy and real bearings
for row in pu.bearing_table(use_artificial=False):
    z = np.load(B16K / f"{row['code']}.npz")
    sig.update({k: z[k] for k in z.files})
FOLDS, CODES = {}, {}
for f in (0, 1, 2):
    part = pu.fold_split(f)
    st = {p: [s for b in part[p] for s in pu.stems(b) if s in sig] for p in part}
    full = cwru.fit_full_scale([sig[s] for s in st['train']], P['adc_quantile'], P['adc_margin'])
    CODES[f] = {s: cwru.quantize12(sig[s], full) for p in st for s in st[p]}
    clipped = float(np.mean(np.concatenate([np.abs(CODES[f][s]) >= 2047 for s in st['test']])))
    np.savez_compressed(ROOT / f'w3/pu_fold{f}_codes.npz', **CODES[f])
    FOLDS[f] = dict(train=part['train'], val=part['val'], test=part['test'], full_scale=full,
                    clipped_test=clipped, n_meas={p: len(v) for p, v in st.items()})
    print(f"fold {f}: test {part['test']} | val {part['val']} | train {len(part['train'])} bearings | "
          f"full scale {full:.3f} | clipped test samples {100 * clipped:.3f} %")
_ = (ROOT / 'w3/pu_folds.json').write_text(json.dumps(FOLDS, indent=1))
assert pu.check_folds()"""

C_STREAMS = """# 7. Evaluation streams: 60 test and 30 validation episodes per fold
STREAMS, EPS = {}, {}
for f in (0, 1, 2):
    STREAMS[f] = {}
    for part, n_ep, seed in (('val', P['episodes_val'], P['stream_seed_val'] + f),
                             ('test', P['episodes_test'], P['stream_seed_test'] + f)):
        pool = pu.make_pool(CODES[f], FOLDS[f][part])
        eps = pu.build_streams(pool, n_ep, seed, fs=pu.FS, seg_s=tuple(P['seg_s']),
                               xfade_ms=P['xfade_ms'])
        pu.save_streams(ROOT / f'w3/pu_streams_fold{f}_{part}.npz', eps)
        STREAMS[f][part] = pu.stream_summary(eps)
        EPS[(f, part)] = eps
    v, t = STREAMS[f]['val'], STREAMS[f]['test']
    print(f"fold {f}: test {t['n']} episodes ({t['minutes']} min, {t['clusters']} fault bearings, "
          f"conditions {t['conditions']}, control splices across bearings H {t['ctrl_H_across_bearings']:.2f} / "
          f"F {t['ctrl_F_across_bearings']:.2f}) | validation {v['n']} episodes ({v['minutes']} min)")
REPORT['streams'] = STREAMS"""

C_PLOT = """# 8. One test episode: where the splices and the fault onset are
import matplotlib.pyplot as plt
e = EPS[(0, 'test')][1]
t = np.arange(len(e['x'])) / pu.FS
COL = {0: '#257de0', 1: '#f47230', 2: '#00b894'}            # H, IR, OR
fig, ax = plt.subplots(figsize=(12, 3.4))
bounds = [0] + [ev[0] for ev in e['events']] + [len(e['x'])]
for j in range(4):
    c = int(e['y'][bounds[j]])
    ax.axvspan(bounds[j] / pu.FS, bounds[j + 1] / pu.FS, color=COL[c], alpha=0.10, lw=0)
    bearing = pu.parse_rid(e['sources'][j][0])[0]
    ax.text((bounds[j] + bounds[j + 1]) / 2 / pu.FS, 1.02, f"{pu.CLASSES[c]} ({bearing})",
            transform=ax.get_xaxis_transform(), ha='center', color='#191919', fontsize=9)
ax.plot(t, e['x'], color='#191919', lw=0.4)
for tt, kind, a, b in e['events']:
    ax.axvline(tt / pu.FS, color='#191919', lw=1.2, ls='-' if kind == 'onset' else '--')
ax.set_xlabel('time (s)')
ax.set_ylabel('12-bit code')
ax.set_title(f"Fold 0, test episode 1 ({pu.CONDITIONS[e['cond']]}): dashed = control splice, solid = fault onset",
             loc='left', fontsize=10, pad=18)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(ROOT / 'w3/pu_episode_example.png', dpi=150)
plt.show()"""

C_RF = """# 9. Difficulty check (window features + random forest; not a paper baseline)
label_of = {s: pu.CLS_IDX[pu.class_of(pu.parse_stem(s)[1])] for s in sig}
RF = {}
for f in (0, 1, 2):
    st = {p: [s for b in FOLDS[f][p] for s in pu.stems(b) if s in CODES[f]] for p in ('train', 'val', 'test')}
    RF[f] = sanity.run_fold(CODES[f], st, label_of, n=2048, hop=4096)
    print(f"fold {f}: macro-F1 {RF[f]['macro_f1']:.3f} | recall H, IR, OR = {RF[f]['recall_per_class']} | "
          f"{RF[f]['n_test_windows']} test windows")
REPORT['difficulty_rf'] = RF"""

C_REPORT = """# 10. Save the report and send it back
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), folds=FOLDS)
(ROOT / 'w3/w3_report.json').write_text(json.dumps(pilot_np.jsonable(REPORT), indent=1))
short = dict(data_version=REPORT['data_version'], protocol_pu_hash=REPORT['protocol_pu_hash'],
             measurements_ok=f"{REPORT['checks']['n_ok']}/{REPORT['checks']['n']}",
             failed=[r['stem'] for r in REPORT['checks']['failed']],
             full_scale=[round(FOLDS[f]['full_scale'], 3) for f in FOLDS],
             clipped_test_pct=[round(100 * FOLDS[f]['clipped_test'], 3) for f in FOLDS],
             test_minutes=[STREAMS[f]['test']['minutes'] for f in STREAMS],
             rf_macro_f1=[RF[f]['macro_f1'] for f in RF])
print(json.dumps(pilot_np.jsonable(short), indent=1))
print('\\nSaved', ROOT / 'w3/w3_report.json', '- send this file back.')"""

C_DISCONNECT = """# 11. Disconnect this runtime so it stops using compute units (everything is saved in Drive)
from google.colab import runtime
runtime.unassign()"""

MD_NEXT = """## Next
Send `w3/w3_report.json` (and `w2/w2_report.json` if you haven't yet). Week 4 trains A′, A, C and E on these Paderborn folds (GPU), checks gate G0b and adds the distinct-tap penalty."""


def cells():
    out = [("markdown", MD_INTRO, ""), ("code", C_SETUP, "colab"), ("markdown", MD_CODE, "")]
    for name in PACKAGE:
        body = (HERE / "streamlut" / name).read_text()
        out.append(("code", "%%writefile {CODE}/" + name + "\n" + body, f"write:{name}"))
    out += [("code", C_IMPORT, ""), ("markdown", MD_DATA, ""), ("code", C_PREPARE, ""),
            ("code", C_CHECKS, ""), ("markdown", MD_FOLDS, ""), ("code", C_FOLDS, ""),
            ("code", C_STREAMS, ""), ("code", C_PLOT, ""), ("code", C_RF, ""),
            ("code", C_REPORT, ""), ("code", C_DISCONNECT, "colab"), ("markdown", MD_NEXT, "")]
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_w3_paderborn.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
