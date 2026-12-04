"""Builds paper2_w1_setup_cwru.ipynb from the tested streamlut/ files.

Each cell is (kind, source, tag). Tags: 'colab' = needs Colab/GPU/network (skipped in
the local glue test), 'write:<file>' = %%writefile of a package file, '' = plain code.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRIVE = "/content/drive/MyDrive/streamlut"

MD_INTRO = """# StreamLUT — Week 1 (v1.1b): setup, CWRU data and the frozen evaluation protocol

**Before you start:** Runtime → Change runtime type → **T4 GPU**, then Runtime → **Run all**. It takes about 30–45 minutes, mostly the download and the MNIST check. Everything is saved in Google Drive under `MyDrive/streamlut/`.

What this notebook does:
1. Installs `torch-dwn` and checks it on the GPU with one epoch of MNIST. If Colab has no GPU free, choose **Connect** to use a CPU runtime: the check is skipped and everything else still runs.
2. Writes the project code (`streamlut/`) to Drive, so every later notebook imports exactly the same files.
3. Runs the protocol self-tests. The decision rule and the metrics are fixed **before** any model is trained.
4. Downloads the CWRU 48 kHz drive-end files and checks each one (length, speed, contents). File 174 is left out: it holds a variable named X173, has no speed value and only 1.33 s of data at 48 kHz, so it is most likely a mislabelled 12 kHz recording. 39 files are used.
5. Decimates every class with the same filter to 12 kHz, builds the three leave-one-fault-size-out folds, converts to 12-bit codes, and builds the test and validation streams with control splices.
6. Runs a quick difficulty check (window features + random forest).
7. Writes `w1/w1_report.json`. **Send that file back** (or copy the last cell's output)."""

C_PIP = """# 1. Install torch-dwn first, before torch is imported
!pip -q install torch-dwn
!pip show torch-dwn | head -2"""

C_SETUP = """# 2. Google Drive, folders and GPU check (the data steps also run without a GPU)
import os, sys, json, time, platform
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')

ROOT = Path('%s')
for d in ('code/streamlut', 'data/cwru/raw', 'w1'):
    (ROOT / d).mkdir(parents=True, exist_ok=True)

import torch
REPORT = {'started': time.strftime('%%Y-%%m-%%d %%H:%%M:%%S'), 'python': platform.python_version(),
          'torch': torch.__version__}
GPU = torch.cuda.is_available()
REPORT['gpu'] = torch.cuda.get_device_name(0) if GPU else 'none (CPU runtime)'
if GPU:
    import torch_dwn as dwn
    print('GPU:', REPORT['gpu'], '| torch-dwn imported')
else:
    print('No GPU in this session: the torch-dwn check (cell 3) is skipped.')
    print('Everything else (data, folds, streams) runs on the CPU.')
print('Drive folder:', ROOT)""" % DRIVE

C_MNIST = """# 3. torch-dwn check on the GPU: one epoch of the README's MNIST model (skipped without a GPU)
if not GPU:
    REPORT['mnist_1epoch_acc'] = 'skipped (CPU runtime)'
    print('Skipped: no GPU in this session (the check passed in the first run).')
else:
    import torch.nn as nn, torch.nn.functional as F, torchvision
    torch.manual_seed(0)
    tr = torchvision.datasets.MNIST('/content/mnist', train=True, download=True)
    te = torchvision.datasets.MNIST('/content/mnist', train=False, download=True)
    x_tr = tr.data.reshape(len(tr.data), -1).float() / 255
    x_te = te.data.reshape(len(te.data), -1).float() / 255
    thermo = dwn.DistributiveThermometer(3).fit(x_tr)
    b_tr = thermo.binarize(x_tr).flatten(start_dim=1).to(torch.uint8)
    b_te = thermo.binarize(x_te).flatten(start_dim=1).to(torch.uint8)
    model = nn.Sequential(dwn.LUTLayer(b_tr.size(1), 2000, n=6, mapping='learnable'),
                          dwn.LUTLayer(2000, 1000, n=6),
                          dwn.GroupSum(10, tau=1/0.3)).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    t0 = time.time()
    model.train()
    perm = torch.randperm(len(b_tr))
    for i in range(0, len(b_tr), 32):
        idx = perm[i:i + 32]
        loss = F.cross_entropy(model(b_tr[idx].cuda().float()), tr.targets[idx].cuda())
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(b_te), 1000):
            pred = model(b_te[i:i + 1000].cuda().float()).argmax(1).cpu()
            correct += (pred == te.targets[i:i + 1000]).sum().item()
    acc = correct / len(b_te)
    REPORT['mnist_1epoch_acc'] = round(acc, 4)
    REPORT['mnist_1epoch_s'] = round(time.time() - t0)
    print(f'DWN on MNIST after 1 epoch: test accuracy {acc:.3f} ({time.time() - t0:.0f} s)')
    print('PASS' if acc > 0.5 else 'CHECK: close to chance (0.1), so the torch-dwn install is probably broken')"""

MD_CODE = """## Project code
The next five cells write the package to Drive (`MyDrive/streamlut/code/streamlut/`). Later notebooks import the same files, so the protocol cannot drift between experiments."""

C_IMPORT = """# 4. Import the project code and run the protocol self-tests
sys.path.insert(0, str(ROOT / 'code'))
import importlib
import streamlut
from streamlut import cwru, streams, protocol, sanity
for m in (streamlut, cwru, streams, protocol, sanity):
    importlib.reload(m)
protocol.self_test()
P = protocol.PROTOCOL
REPORT['protocol'] = P
REPORT['protocol_hash'] = protocol.protocol_hash()
(ROOT / 'w1/protocol_v1.json').write_text(json.dumps(P, indent=1))"""

MD_CWRU = """## CWRU data
Every class comes from the **48 kHz** drive-end recordings, because the normal-baseline files (97–100) are 48 kHz. All files go through the same anti-aliased decimation to 12 kHz, so no class carries a different resampling filter that a model could learn instead of the fault.

File 174 (inner race, 0.014\", 0 HP) is excluded; see `cwru.EXCLUDE` for the reason.

Folds (leave one fault size out, after Hendriks et al. 2022): the test set holds the faults of one size (a different physical bearing per fault type and size) plus one normal load. CWRU has only one healthy bearing, so the healthy class is split by load only. That limitation is why the paper's main vibration benchmark is Paderborn; CWRU is the pilot."""

C_DOWNLOAD = """# 5. Download the files (a few MB each; files already in Drive are skipped)
RAW = ROOT / 'data/cwru/raw'
t0 = time.time()
cwru.download(RAW)
print(f'download finished in {time.time() - t0:.0f} s')"""

C_LOAD = """# 6. Load and check every file
import numpy as np, pandas as pd
table, sig48 = cwru.load_all(RAW)
df = pd.DataFrame(table)
display(df[['fid', 'cls', 'size', 'load', 'n_raw', 'dur_s', 'rpm', 'ok', 'note']])
bad = df[~df.ok].fid.tolist()
print(f'{int(df.ok.sum())}/{len(df)} files pass the checks' + (f' | CHECK: {bad}' if bad else ''))
print('excluded:', {k: v[:60] + '...' for k, v in cwru.EXCLUDE.items()})
REPORT['data_version'] = cwru.DATA_VERSION
REPORT['cwru_excluded'] = cwru.EXCLUDE
REPORT['cwru_files_ok'] = int(df.ok.sum())
REPORT['cwru_files_bad'] = [int(b) for b in bad]
REPORT['cwru_notes'] = {int(r.fid): r.note for r in df.itertuples() if r.note}
REPORT['cwru_dur_s'] = {int(r.fid): float(r.dur_s) for r in df.itertuples()}
REPORT['cwru_rpm'] = {int(r.fid): (None if r.rpm is None or r.rpm != r.rpm else float(r.rpm))
                      for r in df.itertuples()}"""

C_DECIM = """# 7. The same anti-aliased decimation for every class: 48 kHz -> 12 kHz
sig12 = {fid: cwru.decimate(x) for fid, x in sig48.items()}
np.savez_compressed(ROOT / 'w1/cwru_12k_float32.npz', **{str(k): v for k, v in sig12.items()})
(ROOT / 'w1/cwru_meta.json').write_text(json.dumps(table, indent=1))
lens = [len(v) for v in sig12.values()]
print(f'{len(sig12)} recordings at 12 kHz, {min(lens)}-{max(lens)} samples each')"""

C_FOLDS = """# 8. Leave-one-fault-size-out folds and 12-bit codes (ADC full scale from training files only)
meta = {r['fid']: r for r in cwru.records()}
cls_idx = {c: i for i, c in enumerate(cwru.CLASSES)}
folds = {}
for f in range(3):
    part = cwru.fold_split(f)                 # raises if a leakage check fails
    full_scale = cwru.fit_full_scale([sig12[i] for i in part['train']],
                                     P['adc_quantile'], P['adc_margin'])
    codes = {i: cwru.quantize12(sig12[i], full_scale) for p in part.values() for i in p}
    clipped = {p: float(np.mean([np.mean(np.abs(codes[i].astype(np.int32)) >= 2047)
                                 for i in part[p]])) for p in part}
    np.savez_compressed(ROOT / f'w1/fold{f}_codes.npz', **{str(k): v for k, v in codes.items()})
    folds[f] = {'test_size_mils': cwru.SIZES[f], 'full_scale': full_scale,
                'clipped_frac': clipped, **part}
    print(f'fold {f}: test = 0.{cwru.SIZES[f]:03d}" faults + normal load {f} | '
          f'train {len(part["train"])} / val {len(part["val"])} / test {len(part["test"])} files | '
          f'clipped test samples {100 * clipped["test"]:.3f} %')
(ROOT / 'w1/folds.json').write_text(json.dumps(folds, indent=1))
REPORT['folds'] = folds"""

C_STREAMS = """# 9. Evaluation streams with fixed seeds: N | N (control splice) | fault (onset) | same fault (control splice)
stream_info = {}
for f in range(3):
    z = np.load(ROOT / f'w1/fold{f}_codes.npz')
    codes = {int(k): z[k] for k in z.files}
    def pool(fids):
        d = {}
        for i in fids:
            d.setdefault(meta[i]['cls'], []).append((i, codes[i]))
        return d
    kw = dict(seg_s=tuple(P['seg_s']), xfade_ms=P['xfade_ms'])
    test_eps = streams.build_streams(pool(folds[f]['test']), P['episodes_test'],
                                     P['stream_seed_test'] + f, P['fs'], **kw)
    val_eps = streams.build_streams(pool(folds[f]['val']), P['episodes_val'],
                                    P['stream_seed_val'] + f, P['fs'], **kw)
    streams.save_streams(ROOT / f'w1/streams_fold{f}_test.npz', test_eps)
    streams.save_streams(ROOT / f'w1/streams_fold{f}_val.npz', val_eps)
    stream_info[f] = {'test_min': round(sum(len(e['x']) for e in test_eps) / P['fs'] / 60, 2),
                      'val_min': round(sum(len(e['x']) for e in val_eps) / P['fs'] / 60, 2),
                      'test_clusters': len({e['cluster'] for e in test_eps})}
    print(f'fold {f}: {len(test_eps)} test episodes ({stream_info[f]["test_min"]} min), '
          f'{len(val_eps)} validation episodes ({stream_info[f]["val_min"]} min)')
REPORT['streams'] = stream_info"""

C_PLOT = """# 10. Look at one test episode
import matplotlib.pyplot as plt
ep = streams.load_streams(ROOT / 'w1/streams_fold0_test.npz')[0]
t = np.arange(len(ep['x'])) / P['fs']
fig, ax = plt.subplots(2, 1, figsize=(11, 4), sharex=True)
ax[0].plot(t, ep['x'], lw=0.3)
ax[0].set_ylabel('12-bit code')
for (tt, kind, a, b) in ep['events']:
    for axis in ax:
        axis.axvline(tt / P['fs'], color='red' if kind == 'onset' else 'gray', ls='--', lw=1)
ax[1].step(t, ep['y'], where='post')
ax[1].set_yticks(range(len(cwru.CLASSES)), cwru.CLASSES)
ax[1].set_xlabel('time (s)')
ax[0].set_title(f'Fold 0, test episode 0 ({ep["fault"]}): grey = control splice, red = fault onset')
plt.tight_layout()
plt.savefig(ROOT / 'w1/episode_example.png', dpi=120)
plt.show()"""

C_SANITY = """# 11. Difficulty check: window features + random forest (fixed settings; not a paper baseline)
rows = []
for f in range(3):
    z = np.load(ROOT / f'w1/fold{f}_codes.npz')
    codes = {int(k): z[k] for k in z.files}
    res = sanity.run_fold(codes, folds[f], {i: cls_idx[meta[i]['cls']] for i in codes})
    rows.append({'fold': f, 'test size': f'0.{cwru.SIZES[f]:03d}"', **res})
sdf = pd.DataFrame(rows)
display(sdf)
REPORT['sanity_rf'] = rows
print(f'mean macro-F1 = {sdf.macro_f1.mean():.3f}. '
      'If every fold is close to 1.0, CWRU is too easy to separate the models.')"""

C_REPORT = """# 12. Save the report and send it back
REPORT['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
(ROOT / 'w1/w1_report.json').write_text(json.dumps(REPORT, indent=1, default=str))
summary = {k: REPORT.get(k) for k in ('gpu', 'mnist_1epoch_acc', 'data_version', 'cwru_files_ok',
                                      'cwru_files_bad', 'protocol_hash')}
summary['cwru_files_total'] = len(cwru.records())
summary['clipped_test_percent'] = {f: round(100 * folds[f]['clipped_frac']['test'], 3) for f in folds}
summary['sanity_rf_macro_f1'] = [r['macro_f1'] for r in REPORT['sanity_rf']]
print(json.dumps(summary, indent=1))
print('\\nSaved', ROOT / 'w1/w1_report.json', '- send this file back.')"""

MD_NEXT = """## Next
Week 4 (28 Dec – 3 Jan) loads `w1/fold*_codes.npz` and `w1/streams_fold*_*.npz`, trains A′ (streamed flat DWN), fixed-tap StreamLUT and the causal CNN, and scores all three with `streamlut/protocol.py` exactly as written here. That run decides gate G0."""


def cells():
    out = [("markdown", MD_INTRO, ""), ("code", C_PIP, "colab"),
           ("code", C_SETUP, "colab"), ("code", C_MNIST, "colab"),
           ("markdown", MD_CODE, "")]
    for name in ("__init__.py", "cwru.py", "streams.py", "protocol.py", "sanity.py"):
        body = (HERE / "streamlut" / name).read_text()
        out.append(("code", f"%%writefile {DRIVE}/code/streamlut/{name}\n" + body,
                    f"write:{name}"))
    out += [("code", C_IMPORT, ""), ("markdown", MD_CWRU, ""),
            ("code", C_DOWNLOAD, "colab"), ("code", C_LOAD, ""), ("code", C_DECIM, ""),
            ("code", C_FOLDS, ""), ("code", C_STREAMS, ""), ("code", C_PLOT, ""),
            ("code", C_SANITY, ""), ("code", C_REPORT, ""), ("markdown", MD_NEXT, "")]
    return out


def to_ipynb(cell_list):
    nb_cells = []
    for i, (kind, src, _) in enumerate(cell_list):
        lines = src.splitlines(keepends=True)
        c = {"cell_type": kind, "id": f"c{i:02d}", "metadata": {}, "source": lines}
        if kind == "code":
            c.update(outputs=[], execution_count=None)
        nb_cells.append(c)
    return {"cells": nb_cells,
            "metadata": {"accelerator": "GPU",
                         "colab": {"provenance": [], "gpuType": "T4"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_w1_setup_cwru.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
