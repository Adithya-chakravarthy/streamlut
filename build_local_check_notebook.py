"""Builds paper2_local_gpu_check.ipynb: a one-time check that the user's own laptop GPU (RTX 5060
Laptop, in WSL2 Ubuntu) can run the StreamLUT code: the environment, every self-test (including
the GPU self-check, which compiles and verifies torch-dwn's kernels), a speed and memory
benchmark of every model kind on synthetic data (no Drive data needed), and integer
exactness at full size.

Each cell is (kind, source, tag). No Colab cells: everything runs locally in JupyterLab.
"""
import json
import sys
from pathlib import Path

from build_notebook import to_ipynb

HERE = Path(__file__).resolve().parent

MD_INTRO = """# StreamLUT — laptop GPU check (run once, about 15–20 min)

**What it checks:** whether your laptop's RTX 5060 can run the project's training, before any real run uses it.
1. The environment: Python, PyTorch, CUDA, the GPU and the CUDA compiler.
2. Every self-test, including the GPU self-check. That check compiles torch-dwn's GPU code (a few minutes the first time) and verifies that the integer models match the trained ones exactly.
3. Speed and memory: every model kind (C, C with the envelope front end, F, F with the envelope front end, D, the CNN) trains for 200 steps on synthetic data. No Drive data is needed. The times are compared with Colab's T4.
4. Integer exactness of full-size models on this GPU.

**Before you start:** follow `paper2-local-gpu-setup.md` steps 1–9. The project code must be in `~/streamlut` (a copy of `C:\\github\\streamlut`).

**Run:** in JupyterLab, Run → Run All Cells. At the end, send back `~/streamlut_local/local_check.json`."""

C_ENV = """# 1. Environment: Python, PyTorch, CUDA, the GPU and the compiler
import os, sys, json, time, platform, shutil, subprocess
from pathlib import Path
import importlib.metadata as md
REPO = Path(os.environ.get('STREAMLUT_REPO', str(Path.home() / 'streamlut')))
OUT = Path(os.environ.get('STREAMLUT_OUT', str(Path.home() / 'streamlut_local')))
OUT.mkdir(parents=True, exist_ok=True)
import torch
REPORT = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'python': platform.python_version(), 'platform': platform.platform(),
          'cpu_threads': os.cpu_count(), 'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
          'arch_list': os.environ.get('TORCH_CUDA_ARCH_LIST')}
try:
    REPORT['torch_dwn'] = md.version('torch-dwn')
except md.PackageNotFoundError:
    REPORT['torch_dwn'] = None
nvcc = shutil.which('nvcc')
REPORT['nvcc'] = (subprocess.run([nvcc, '--version'], capture_output=True, text=True).stdout.strip().splitlines() or [''])[-1] if nvcc else None
if not torch.cuda.is_available():
    raise RuntimeError('PyTorch sees no GPU. In Ubuntu, `nvidia-smi` must show the RTX 5060, and torch must be the +cu130 build (setup guide, steps 5 and 8).')
prop = torch.cuda.get_device_properties(0)
REPORT.update(gpu=prop.name, capability=f'{prop.major}.{prop.minor}', vram_gb=round(prop.total_memory / 2 ** 30, 1))
DEVICE = 'cuda'
for k in ('python', 'cpu_threads', 'torch', 'torch_cuda', 'torch_dwn', 'nvcc', 'arch_list', 'gpu', 'capability', 'vram_gb'):
    print(f'{k:12s} {REPORT[k]}')
if REPORT['torch_dwn'] is None:
    print('\\n!! torch-dwn is not installed in this environment (setup guide, step 8).')
if not nvcc:
    print('\\n!! nvcc (the CUDA compiler) is not on PATH. torch-dwn needs it to compile its GPU code (setup guide, step 7).')
assert (REPO / 'streamlut' / 'models.py').exists(), f'the project code is not in {REPO} (setup guide, step 9)'"""

C_TESTS = """# 2. The project code and every self-test (the GPU self-check compiles torch-dwn's kernels: a few minutes the first time)
sys.path.insert(0, str(REPO))
import numpy as np
import streamlut
from streamlut import protocol, pilot_np, pu, models
assert hasattr(pilot_np, 'FE_PHYS'), f'old code ({streamlut.__version__}): copy the repo folder again (setup guide, step 9)'
protocol.self_test()
pilot_np.self_test()
pu.self_test()
t0 = time.time()
MSB = models.self_check(DEVICE)
REPORT.update(code_version=streamlut.__version__, self_check='PASS', self_check_s=round(time.time() - t0, 1),
              lut_address_msb_first=MSB)
print(f"code {streamlut.__version__} | GPU self-check PASS in {REPORT['self_check_s']:.0f} s | LUT address order "
      f"{'MSB' if MSB else 'LSB'}-first (Colab's T4: LSB-first)")
REPORT['same_address_order_as_colab'] = (MSB is False)"""

C_BENCH = """# 3. Speed and memory: every model kind, 200 training steps each on synthetic data (about 10 min)
BENCH_STEPS, WARMUP = 200, 20
TR = pilot_np.TRAIN_PU
R, HOP = pilot_np.receptive_field(), TR['hop']
rng = np.random.default_rng(0)
def synth(cls, n=64000):                     # noise plus impacts every 130 or 210 samples (IR- and OR-like)
    x = rng.normal(0, 300, n)
    if cls:
        x[::{1: 130, 2: 210}[cls]] += 1500
    return np.clip(np.round(x), -2048, 2047).astype(np.int16)
recs = {c: [synth(c) for _ in range(4)] for c in range(3)}
side = {c: [0, 1, 0, 1] for c in range(3)}
allc = np.concatenate([r for rs in recs.values() for r in rs])
env = np.concatenate([pilot_np.envelope_np(r) for rs in recs.values() for r in rs])
thr, thr_env = pilot_np.thermometer_thresholds([allc], 32), pilot_np.thermometer_thresholds([env], 32)
scale, scale_env = float(allc.std()), float(env.std())
T4_MS = {'C-S': 97, 'Cenv': None, 'Fd0.16': 107, 'Fenv': None, 'D0.16': 154, 'E-S': 3}   # ms/step on Colab's T4 (W4, W5b)
BENCH = [('C-S', 'C', pilot_np.FE_RAW, 0.0), ('Cenv', 'C', pilot_np.FE_PHYS, 0.0), ('Fd0.16', 'F', pilot_np.FE_RAW, 0.16),
         ('Fenv', 'F', pilot_np.FE_PHYS, 0.16), ('D0.16', 'D', pilot_np.FE_RAW, 0.16), ('E-S', 'E', pilot_np.FE_RAW, 0.0)]
SPEED, TRAINED = {}, {}
for label, kind, fe, lam in BENCH:
    kw = dict(delays=tuple(range(R))) if kind == 'F' else {}
    model = models.build(kind, 'S', thr, scale=scale, seed=0, n_classes=3, sizes=pilot_np.SIZES_PU, hop=HOP, fe=fe,
                         thr_env=thr_env if fe['env'] else None, scale_env=scale_env, **kw)
    crop = model.R + 3 * HOP if kind == 'F' else model.R - 1 + TR['out_len']
    sampler = pilot_np.CropSampler(recs, crop, TR['per_class'], seed=1, side_by_class=side)
    dec = None if kind == 'E' else models.TapDecay(model, lam, every=50, start=0)
    lr = TR['lr_cnn'] if kind == 'E' else TR['lr_dwn']
    torch.cuda.reset_peak_memory_stats()
    models.train_model(model, sampler, WARMUP, lr, device=DEVICE, verbose=False)          # compile, allocate
    torch.cuda.synchronize()
    curve, secs = models.train_model(model, sampler, BENCH_STEPS, lr, device=DEVICE, verbose=False, after_step=dec)
    torch.cuda.synchronize()
    ms = 1000 * secs / BENCH_STEPS
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    SPEED[label] = dict(ms_per_step=round(ms, 1), min_per_4000_steps=round(ms * 4 / 60, 1), peak_gb=round(peak, 2),
                        t4_ms_per_step=T4_MS[label], vs_t4=round(T4_MS[label] / ms, 2) if T4_MS[label] else None,
                        loss_first=round(curve[0][1], 3), loss_last=round(curve[-1][1], 3))
    if kind != 'E':
        TRAINED[label] = models.export_dwn(model, MSB)
    t4 = f"(T4: {T4_MS[label]} ms/step -> {SPEED[label]['vs_t4']}x)" if T4_MS[label] else ''
    print(f"{label:7s} {ms:7.1f} ms/step = {SPEED[label]['min_per_4000_steps']:5.1f} min per 4,000-step run {t4:28s} | "
          f"GPU memory peak {peak:4.1f} GB | loss {curve[0][1]:.3f} -> {curve[-1][1]:.3f}", flush=True)
    del model, sampler
    torch.cuda.empty_cache()
REPORT['speed'] = SPEED"""

C_EXACT = """# 4. Integer exactness of full-size models on this GPU (the saved integer model = the NumPy reference, bit for bit)
EXACT = {}
for label in ('C-S', 'Cenv', 'Fenv', 'D0.16'):
    ex = TRAINED[label]
    x = synth(2, 3000)
    for speed in ((0, 1) if ex['fe'].get('speed') else (0,)):
        got = models.stream_scores(models.IntDWN(ex), x, chunk=1024, device=DEVICE, speed=speed)
        ref = pilot_np.dwn_forward_np(ex, x, speed=speed)
        ok = bool(np.array_equal(np.rint(got[ex['R'] - 1:] * ex['tau']).astype(np.int64), ref))
        EXACT[f'{label}/speed{speed}'] = ok
        print(f"{label:7s} speed bit {speed}: integer re-scoring on the GPU {'== NumPy reference' if ok else '!= NumPy reference (send me this)'}")
REPORT['exact'] = EXACT"""

C_REPORT = """# 5. Verdict and report: send back ~/streamlut_local/local_check.json
vram = REPORT['vram_gb']
peak = max(v['peak_gb'] for v in SPEED.values())
ok = REPORT['self_check'] == 'PASS' and all(EXACT.values()) and peak < 0.9 * vram
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), max_peak_gb=peak, usable=bool(ok))
(OUT / 'local_check.json').write_text(json.dumps(pilot_np.jsonable(REPORT), indent=1))
print(f"GPU {REPORT['gpu']} ({vram} GB) | largest model peak {peak:.1f} GB | self-check {REPORT['self_check']} | "
      f"integer exactness {'all equal' if all(EXACT.values()) else 'MISMATCH'}")
print('VERDICT:', 'this laptop can run the training notebooks' if ok else 'not ready yet - send me the report')
print('Saved', OUT / 'local_check.json', '- send this file back.')"""


def cells():
    return [("markdown", MD_INTRO, ""), ("code", C_ENV, ""), ("code", C_TESTS, ""), ("code", C_BENCH, ""),
            ("code", C_EXACT, ""), ("code", C_REPORT, "")]


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_local_gpu_check.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
