"""Builds paper2_w7_rtl_local.ipynb (Week 7, laptop, CPU only): Verilog for C-S and Cenv from their
integer exports, bit-exact simulation against the Python models (iverilog on a short excerpt,
Verilator on every test episode of every fold), and the Vivado scripts for resources and timing.

Each cell is (kind, source, tag). Tags: 'local' = needs the laptop setup (replaced by stand-ins
in the glue test), 'write:<file>' = %%writefile of a package file, '' = plain code.
"""
import json
import sys
from pathlib import Path

from build_notebook import to_ipynb

HERE = Path(__file__).resolve().parent
PACKAGE = ("__init__.py", "cwru.py", "streams.py", "protocol.py", "sanity.py", "pilot_np.py",
           "models.py", "pu.py", "afdb.py", "rtl.py")

MD_INTRO = """# StreamLUT — Week 7 on the laptop: Verilog for C-S and Cenv, checked bit for bit

**Before you start:**
- `verilator` and `iverilog` installed in Ubuntu (`sudo apt install -y verilator iverilog`).
- The Paderborn data and models in `~/streamlut_drive/` (`w3/`, `w4/models/`, `w5d/models/`), as for Week 6b.
- No GPU needed, and it writes its code to `~/streamlut_drive/code_w7/`, so it doesn't touch Week 6b's. It needs about 3 GB of memory: run it next to Week 6b only if cell 2 shows enough available memory, otherwise after 6b.
- **Run:** Run → Run All Cells. **Time:** about 20–40 minutes.
- **At the end, send back `~/streamlut_drive/w7/w7_report.json`.** Then run the Vivado builds (cell 10 prints how).

**What it does:**
1. Generates one Verilog module per model and fold (C-S and Cenv, folds 0–2) from the integer export: thermometer (and envelope) front end, the LUT layers with their shift registers, popcount, and the FPGA's integer decision stage. Every stage is one register; all state moves on valid.
2. Checks the generator's wiring in Python against the models (first seconds of a test episode).
3. **iverilog** on a 2-second excerpt and **Verilator** on the same, then **Verilator on every test episode of every fold** (about 11 million samples per fold). The testbench compares every output sample (popcounts, class decision, healthy-vs-damaged decision) with the Python reference, which is exactly what the reported results use.
4. Writes `C:\\streamlut_hw\\` with the Verilog and a Vivado script: out-of-context builds of C-S and Cenv on the Cmod A7's XC7A35T (folds 0–2) and on the Spartan-7 XC7S15 of Einhaus et al. (fold 0), at 100 MHz."""

C_TOOLS = """# 1. The simulators (Ubuntu): verilator and iverilog
import shutil, subprocess
for tool, args in (('verilator', ['--version']), ('iverilog', ['-V'])):
    path = shutil.which(tool)
    if path is None:
        raise RuntimeError(f'{tool} is not installed. In a terminal: sudo apt update && sudo apt install -y verilator iverilog')
    out = subprocess.run([tool] + args, capture_output=True, text=True)
    print(tool, '|', (out.stdout or out.stderr).splitlines()[0])"""

C_SETUP = """# 2. Folders (this laptop): code in ~/streamlut_drive/code_w7, results in ~/streamlut_drive/w7, Vivado files in C:\\\\streamlut_hw
import os, sys, json, time, platform
from pathlib import Path
ROOT = Path(os.environ.get('STREAMLUT_DATA', str(Path.home() / 'streamlut_drive')))
CODE = str(ROOT / 'code_w7/streamlut')
W7 = ROOT / 'w7'
HW = Path('/mnt/c/streamlut_hw') if Path('/mnt/c').is_dir() else W7 / 'hw'
for d in (Path(CODE), W7 / 'rtl', W7 / 'sim', HW):
    d.mkdir(parents=True, exist_ok=True)
REPORT = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'python': platform.python_version(), 'machine': 'laptop',
          'cpu_count': os.cpu_count()}
mem = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
REPORT['memory_gb'] = dict(total=round(mem['MemTotal'] / 2 ** 20, 1), available=round(mem['MemAvailable'] / 2 ** 20, 1))
print('results:', W7, '| Vivado files:', HW)
print(f"memory: {REPORT['memory_gb']['total']} GB total, {REPORT['memory_gb']['available']} GB available "
      f"(this notebook needs about 3 GB; if less is available, finish or shut down other notebooks first)")"""

MD_CODE = """## Project code
The next cells write the package to `~/streamlut_drive/code_w7/streamlut/`. New this week: `rtl.py` (the Verilog generator, the testbench and the hardware-arithmetic model)."""

C_IMPORT = """# 4. Import the code and run the self-tests (no GPU)
sys.path.insert(0, str(Path(CODE).parent))
import importlib
import numpy as np
import streamlut
from streamlut import cwru, streams, protocol, pilot_np, pu, rtl
for m in (streamlut, cwru, streams, protocol, pilot_np, pu, rtl):
    importlib.reload(m)
assert Path(streamlut.__file__).parent == Path(CODE), streamlut.__file__
protocol.self_test()
pilot_np.self_test()
pu.self_test()
rtl.self_test()
P = pu.PROTOCOL
REPORT.update(code_version=streamlut.__version__, protocol_pu_hash=protocol.protocol_hash(P))
print('code', streamlut.__version__)"""

C_DATA = """# 5. The Week 3 test streams and the seed-0 models (C-S from Week 4, Cenv from Week 5d)
W3 = ROOT / 'w3'
w3rep = json.loads((W3 / 'w3_report.json').read_text())
assert w3rep['data_version'] == pu.DATA_VERSION and w3rep['protocol_pu_hash'] == protocol.protocol_hash(P)
folds = {int(k): v for k, v in json.loads((W3 / 'pu_folds.json').read_text()).items()}
MODEL_DIRS = [ROOT / 'w4/models', ROOT / 'w5d/models', ROOT / 'w4', ROOT / 'w5d']
def find_model(name):
    return next((d / name for d in MODEL_DIRS if (d / name).exists()), None)
MODELS = {'cs': 'C-S', 'cenv': 'Cenv'}
FILES = {(key, f): find_model(f'fold{f}_{lab}_int.npz') for key, lab in MODELS.items() for f in sorted(folds)}
miss = [f'fold{f}_{MODELS[k]}' for (k, f), p in FILES.items() if p is None]
if miss:
    raise FileNotFoundError('models not found in w4/models or w5d/models: ' + ', '.join(miss))
TEST = {f: pu.load_streams(W3 / f'pu_streams_fold{f}_test.npz') for f in sorted(folds)}
for f, eps in TEST.items():
    print(f"fold {f}: {len(eps)} test episodes, {sum(len(e['x']) for e in eps) / 1e6:.2f} M samples "
          f"({sum(len(e['x']) for e in eps) / P['fs'] / 60:.1f} min) | test bearings {', '.join(folds[f]['test'])}")"""

C_GEN = """# 6. Verilog per model and fold; the wiring checked in Python against the models on the first 2 s of a test episode
GEN = {}
for (key, f), path in sorted(FILES.items()):
    name = f'{key}_f{f}'
    ex = pilot_np.load_export(path)
    st = rtl.structure(ex)
    d = W7 / 'rtl' / name
    d.mkdir(parents=True, exist_ok=True)
    (d / f'{name}.v').write_text(rtl.verilog(st, name))
    (d / 'tb.v').write_text(rtl.testbench(st, name))
    e = TEST[f][0]
    n = min(len(e['x']), 2 * P['fs'])
    streams_ = [(e['x'][:n], pilot_np.speed_bit(e['cond']))]
    stim = rtl.stimulus(ex['R'], streams_)
    sim, exp = rtl.simulate(st, stim), rtl.expected(ex, streams_)
    keep = sim['mark'] == 0
    same = all(np.array_equal(sim[k][keep], exp[k]) for k in ('pc', 'z', 'dec', 'dec2'))
    assert same, f'{name}: the explicit wiring differs from the Python model'
    cs = rtl.cost_summary(st)
    pilot = pilot_np.dwn_cost([dict(mapping=L['mapping'], delays=tuple(L['delays']), n_src=L['n_src'],
                                    width=np.asarray(L['mapping']).shape[0]) for L in ex['layers']], fe=ex['fe'])
    GEN[name] = dict(model=MODELS[key], fold=f, file=str(path.relative_to(ROOT)), R=ex['R'], fe=ex['fe'],
                     wiring_check=bool(same), rtl=cs, pilot_cost=pilot, verilog_lines=len((d / f'{name}.v').read_text().splitlines()))
    print(f"{name}: {MODELS[key]} fold {f} | LUTs per layer {cs['luts']} | shift-register bits {cs['sr_bits']:,} in "
          f"{cs['sr_lines']} lines | pilot LUT+SRL {pilot['lut_eq']:,} | wiring check OK ({n:,} samples)")"""

C_SIMFN = """# 7. Running the simulators (each in its own folder; the testbench reads stim.txt and expect.txt there)
import shutil, subprocess


def write_files(wdir, ex, streams_):
    \"\"\"stim.txt and expect.txt, written stream by stream (bounded memory).\"\"\"
    return rtl.write_streams(wdir / 'stim.txt', wdir / 'expect.txt', ex, streams_)


def simulate_rtl(tool, wdir, name, timeout=7200):
    \"\"\"Compile and run the testbench with iverilog or Verilator in wdir; returns the output text.\"\"\"
    src = [str(W7 / 'rtl' / name / 'tb.v'), str(W7 / 'rtl' / name / f'{name}.v')]
    if tool == 'iverilog':
        steps = [['iverilog', '-g2012', '-o', 'sim.vvp'] + src, ['vvp', '-n', 'sim.vvp']]
    else:
        steps = [['verilator', '--binary', '--timing', '-O3', '-j', '2', '--output-split', '10000', '-Wno-fatal',
                  '-Wno-lint', '-Wno-style', '--top-module', 'tb', '-o', 'sim'] + src, ['./obj_dir/sim']]
    text = ''
    for cmd in steps:
        out = subprocess.run(cmd, cwd=wdir, capture_output=True, text=True, timeout=timeout)
        text += out.stdout + out.stderr
        if out.returncode != 0:
            text += f'\\n[{cmd[0]} exited with {out.returncode}]'
            break
    return text


def show(tag, text, res):
    if res is None:
        print(f'{tag}: did not finish. Last lines:')
        print('\\n'.join(text.strip().splitlines()[-25:]))
    else:
        print(f"{tag}: {'PASS' if res['passed'] else 'FAIL'} | {res['checked']:,} samples checked, "
              f"{res['preroll']:,} pre-roll, {res['mismatches']:,} mismatches")"""

C_SMOKE = """# 8. A 2-second excerpt of the first test episode, with iverilog and with Verilator (C-S and Cenv, fold 0)
SMOKE = {}
f0 = sorted(folds)[0]
for key in MODELS:
    name = f'{key}_f{f0}'
    ex = pilot_np.load_export(FILES[(key, f0)])
    e = TEST[f0][0]
    streams_ = [(e['x'][:2 * P['fs']], pilot_np.speed_bit(e['cond']))]
    for tool in ('iverilog', 'verilator'):
        wdir = W7 / 'sim' / f'smoke_{tool}_{name}'
        wdir.mkdir(parents=True, exist_ok=True)
        write_files(wdir, ex, streams_)
        t0 = time.time()
        text = simulate_rtl(tool, wdir, name, timeout=1800)
        res = rtl.parse_result(text)
        SMOKE[f'{tool}:{name}'] = dict(result=res, seconds=round(time.time() - t0, 1), log_tail=text.strip().splitlines()[-30:])
        show(f'{tool:9s} {name} (2 s excerpt, {time.time() - t0:.0f} s)', text, res)
assert all(v['result'] and v['result']['passed'] for v in SMOKE.values()), 'a smoke simulation failed: see above (send me the lines)'"""

C_FULL = """# 9. Verilator on every test episode of every fold (each stream after its R-1 pre-roll), C-S and Cenv
FULL = {}
for (key, f), path in sorted(FILES.items()):
    name = f'{key}_f{f}'
    ex = pilot_np.load_export(path)
    wdir = W7 / 'sim' / f'full_{name}'
    wdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    info = write_files(wdir, ex, [(e['x'], pilot_np.speed_bit(e['cond'])) for e in TEST[f]])
    t1 = time.time()
    text = simulate_rtl('verilator', wdir, name)
    res = rtl.parse_result(text)
    FULL[name] = dict(model=MODELS[key], fold=f, episodes=len(TEST[f]), files=info, result=res,
                      python_s=round(t1 - t0, 1), verilator_s=round(time.time() - t1, 1),
                      log_tail=text.strip().splitlines()[-30:])
    show(f'Verilator {name}: {len(TEST[f])} test episodes ({t1 - t0:.0f} s Python, {time.time() - t1:.0f} s Verilator)', text, res)
    for big in ('stim.txt', 'expect.txt'):
        (wdir / big).unlink(missing_ok=True)
ALL_PASS = all(v['result'] and v['result']['passed'] for v in FULL.values())
print('\\nBit-exact on every test sample of every fold:', 'YES' if ALL_PASS else 'NO (see above)')"""

C_VIVADO = """# 10. Vivado: the Verilog and one script for all builds, in C:\\\\streamlut_hw
BUILDS = [(f'{k}_f{f}', 'a35t') for k in MODELS for f in sorted(folds)] + [(f'{k}_f{f0}', 's15') for k in MODELS]
for name in sorted({b[0] for b in BUILDS}):
    (HW / name).mkdir(parents=True, exist_ok=True)
    shutil.copy(W7 / 'rtl' / name / f'{name}.v', HW / name / f'{name}.v')
(HW / 'run_all.tcl').write_text(rtl.vivado_files(BUILDS, period_ns=10.0))
print(f'{len(BUILDS)} builds written to {HW} (XC7A35T: folds 0-2; XC7S15: fold 0), 100 MHz, out of context.')
print('On Windows: Start -> "Vivado 2025.2 Tcl Shell", then type:')
print('    cd C:/streamlut_hw')
print('    source run_all.tcl')
print('About 3-5 minutes per build. At the end, zip C:\\\\streamlut_hw and send it.')"""

C_REPORT = """# 11. Save the report and send it back
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), generated=GEN, smoke=SMOKE, full=FULL, all_bit_exact=ALL_PASS,
              vivado_builds=BUILDS, hw_folder=str(HW))
(W7 / 'w7_report.json').write_text(json.dumps(pilot_np.jsonable(REPORT)))
print(json.dumps({k: (v['result'] or {}).get('passed') for k, v in FULL.items()}, indent=1))
print('\\nSaved', W7 / 'w7_report.json', '- send this file back (JupyterLab: right-click it -> Download).')"""

MD_NEXT = """## Next
Send `w7/w7_report.json`, then run the Vivado script (cell 10) and send the zipped `C:\\streamlut_hw` folder. With them:
- the hardware is bit-exact with every reported number;
- the paper gets measured LUT/FF/SRL use and timing, against the cost model, on the Cmod A7's chip and on Einhaus et al.'s;
- the board harness (UART, the whole test set on the Cmod A7) comes next."""


def cells():
    out = [("markdown", MD_INTRO, ""), ("code", C_TOOLS, "local"), ("code", C_SETUP, "local"), ("markdown", MD_CODE, "")]
    for name in PACKAGE:
        body = (HERE / "streamlut" / name).read_text()
        out.append(("code", "%%writefile {CODE}/" + name + "\n" + body, f"write:{name}"))
    out += [("code", C_IMPORT, ""), ("code", C_DATA, ""), ("code", C_GEN, ""), ("code", C_SIMFN, ""),
            ("code", C_SMOKE, ""), ("code", C_FULL, ""), ("code", C_VIVADO, ""), ("code", C_REPORT, ""),
            ("markdown", MD_NEXT, "")]
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_w7_rtl_local.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
