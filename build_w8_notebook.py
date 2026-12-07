"""Builds paper2_w8_board_local.ipynb (Week 8, laptop, CPU only): the Cmod A7 board test. The board's
Verilog (the Week 7 core, unchanged, inside a UART top at 100 MHz), simulated at its UART pins with
iverilog and Verilator; the Vivado script for the bitstreams; and, per model and fold, every byte
the PC sends and every byte the board must send back, with the Windows script that runs the test.

Each cell is (kind, source, tag). Tags: 'local' = needs the laptop setup (replaced by stand-ins
in the glue test), 'write:<file>' = %%writefile of a package file, '' = plain code.
"""
import json
import sys
from pathlib import Path

from build_notebook import to_ipynb

HERE = Path(__file__).resolve().parent
PACKAGE = ("__init__.py", "cwru.py", "streams.py", "protocol.py", "sanity.py", "pilot_np.py",
           "models.py", "pu.py", "afdb.py", "rtl.py", "board.py", "board_host.py")

MD_INTRO = """# StreamLUT — Week 8 on the laptop: the Cmod A7 board test

**Before you start:**
- The same setup as Week 7: `iverilog` and `verilator` in Ubuntu, and the Paderborn data and models in `~/streamlut_drive/` (`w3/`, `w4/models/`, `w5d/models/`).
- No GPU. It needs about 2 GB of memory, so it can run next to Week 6b or 6c.
- **Run:** Run → Run All Cells. **Time:** about 10–20 minutes.

**What it does:**
1. Generates the board's Verilog for C-S and Cenv on folds 0–2. Each design is the Week 7 core (checked to be identical) inside a top level with:
   - a UART link to the PC at 2 Mbaud;
   - the 12 → 100 MHz clock (MMCM);
   - three commands (start a stream, report, identify);
   - a CRC-32 of every popcount and running average.
2. Simulates the whole board at its UART pins with **iverilog** and **Verilator**. The bytes go in bit by bit, as the PC will send them, and every byte that comes back is compared with the Python reference.
3. Writes `C:\\streamlut_board\\` with:
   - the Verilog, the Cmod A7 pin file and the Vivado script for the 6 bitstreams;
   - for each model and fold, every byte the PC will send (`tx.bin`) and every byte the board must send back (`rx_expect.bin`);
   - the Windows script `board_host.py`, which runs the test.
4. Checks the expected bytes a second, independent way: the protocol and the hardware arithmetic, simulated in Python.

**Then, on Windows:** Vivado builds the bitstreams, and `python board_host.py` programs the board for each model and fold, streams the whole test set through it and compares every byte. The last cell prints these steps."""

C_TOOLS = """# 1. The simulators (Ubuntu): verilator and iverilog
import shutil, subprocess
for tool, args in (('verilator', ['--version']), ('iverilog', ['-V'])):
    path = shutil.which(tool)
    if path is None:
        raise RuntimeError(f'{tool} is not installed. In a terminal: sudo apt update && sudo apt install -y verilator iverilog')
    out = subprocess.run([tool] + args, capture_output=True, text=True)
    print(tool, '|', (out.stdout or out.stderr).splitlines()[0])"""

C_SETUP = """# 2. Folders: code in ~/streamlut_drive/code_w8, results in ~/streamlut_drive/w8, board files in C:\\\\streamlut_board
import os, sys, json, time, platform
from pathlib import Path
ROOT = Path(os.environ.get('STREAMLUT_DATA', str(Path.home() / 'streamlut_drive')))
CODE = str(ROOT / 'code_w8/streamlut')
W8 = ROOT / 'w8'
BOARD = Path('/mnt/c/streamlut_board') if Path('/mnt/c').is_dir() else W8 / 'board'
for d in (Path(CODE), W8 / 'sim', BOARD):
    d.mkdir(parents=True, exist_ok=True)
REPORT = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'python': platform.python_version(), 'machine': 'laptop',
          'cpu_count': os.cpu_count()}
mem = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
REPORT['memory_gb'] = dict(total=round(mem['MemTotal'] / 2 ** 20, 1), available=round(mem['MemAvailable'] / 2 ** 20, 1))
print('results:', W8, '| board files:', BOARD)
print(f"memory: {REPORT['memory_gb']['total']} GB total, {REPORT['memory_gb']['available']} GB available (this notebook needs about 2 GB)")"""

MD_CODE = """## Project code
The next cells write the package to `~/streamlut_drive/code_w8/streamlut/`. New this week:
- `board.py`: the board's protocol, its Verilog and testbench, the expected bytes, and a Python model of the board;
- `board_host.py`: the Windows script that runs the test."""

C_IMPORT = """# 4. Import the code and run the self-tests (no GPU)
sys.path.insert(0, str(Path(CODE).parent))
import importlib
import numpy as np
import streamlut
from streamlut import cwru, streams, protocol, pilot_np, pu, rtl, board
for m in (streamlut, cwru, streams, protocol, pilot_np, pu, rtl, board):
    importlib.reload(m)
assert Path(streamlut.__file__).parent == Path(CODE), streamlut.__file__
protocol.self_test()
pilot_np.self_test()
pu.self_test()
rtl.self_test()
board.self_test()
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

C_GEN = """# 6. The board's Verilog per model and fold (the Week 7 core, unchanged, inside the board top) and the Vivado files
import shutil
NAMES = [f'{k}_f{f}' for k in MODELS for f in sorted(folds)]
(BOARD / 'uart.v').write_text(board.uart_verilog())
(BOARD / 'cmod_a7.xdc').write_text(board.XDC)
(BOARD / 'program.tcl').write_text(board.PROGRAM_TCL)
(BOARD / 'build_board.tcl').write_text(board.build_tcl(NAMES))
shutil.copy(Path(CODE) / 'board_host.py', BOARD / 'board_host.py')
GEN, DIDS = {}, {}
for name in NAMES:
    key, f = name.split('_f')
    ex = pilot_np.load_export(FILES[(key, int(f))])
    st = rtl.structure(ex)
    core = rtl.verilog(st, name)
    DIDS[name] = did = board.design_id(core)
    d = BOARD / name
    d.mkdir(parents=True, exist_ok=True)
    (d / f'{name}.v').write_text(core)
    (d / f'board_{name}.v').write_text(board.board_verilog(st, name, did))
    same = {}
    for tag, old in (('w7_rtl', ROOT / 'w7' / 'rtl' / name / f'{name}.v'), ('streamlut_hw', Path('/mnt/c/streamlut_hw') / name / f'{name}.v')):
        if old.exists():
            same[tag] = old.read_text() == core
    GEN[name] = dict(model=MODELS[key], fold=int(f), design_id=f'{did:08X}', dims=board.dims(st), same_core_as=same)
    print(f"{name}: design id {did:08X} | CRC {board.dims(st)['NB']} bits per output | core identical to Week 7's: "
          + (', '.join(f'{k} {v}' for k, v in same.items()) or 'no Week 7 file found'))
assert all(all(v['same_core_as'].values()) for v in GEN.values()), 'the core differs from the one Week 7 checked: send me this output'"""

C_SIMFN = """# 7. Simulating the board at its UART pins (each run in its own folder; the testbench reads tx.hex and rx_expect.hex there)
def simulate_board(tool, wdir, name, timeout=3600):
    \"\"\"Compile and run tb_board with iverilog or Verilator in wdir (SIM defined); returns the output text.\"\"\"
    src = [str(wdir / 'tb_board.v'), str(BOARD / name / f'board_{name}.v'), str(BOARD / name / f'{name}.v'), str(BOARD / 'uart.v')]
    if tool == 'iverilog':
        steps = [['iverilog', '-g2012', '-DSIM', '-o', 'sim.vvp'] + src, ['vvp', '-n', 'sim.vvp']]
    else:
        steps = [['verilator', '--binary', '--timing', '-O3', '-j', '2', '--output-split', '10000', '-DSIM', '-Wno-fatal',
                  '-Wno-lint', '-Wno-style', '--top-module', 'tb_board', '-o', 'sim'] + src, ['./obj_dir/sim']]
    text = ''
    for cmd in steps:
        out = subprocess.run(cmd, cwd=wdir, capture_output=True, text=True, timeout=timeout)
        text += out.stdout + out.stderr
        if out.returncode != 0:
            text += f'\\n[{cmd[0]} exited with {out.returncode}]'
            break
    return text


def excerpt_streams(f, n):
    \"\"\"The start of the first test episode, then of the first one at the other speed (two streams).\"\"\"
    eps = TEST[f]
    a = eps[0]
    b = next((e for e in eps[1:] if pilot_np.speed_bit(e['cond']) != pilot_np.speed_bit(a['cond'])), eps[-1])
    return [(a['x'][:n[0]], pilot_np.speed_bit(a['cond'])), (b['x'][:n[1]], pilot_np.speed_bit(b['cond']))]"""

C_SIM = """# 8. The whole board at its UART pins: iverilog and Verilator, C-S and Cenv (fold 0), two test streams each, a few stray bytes first
SIMS = {}
f0 = sorted(folds)[0]
for key in MODELS:
    name = f'{key}_f{f0}'
    ex = pilot_np.load_export(FILES[(key, f0)])
    for tool, n in (('iverilog', (1200, 800)), ('verilator', (6000, 4000))):
        wdir = W8 / 'sim' / f'{tool}_{name}'
        shutil.rmtree(wdir, ignore_errors=True)
        wdir.mkdir(parents=True)
        info = board.excerpt(wdir, ex, excerpt_streams(f0, n), DIDS[name], name)
        t0 = time.time()
        text = simulate_board(tool, wdir, name)
        res = board.parse_board_result(text)
        SIMS[f'{tool}:{name}'] = dict(result=res, samples=info['samples'], bytes_in=info['tx'], bytes_back=info['rx'],
                                      seconds=round(time.time() - t0, 1), log_tail=text.strip().splitlines()[-30:])
        if res is None or not res['passed']:
            print(f'{tool} {name}: FAILED. Last lines:')
            print('\\n'.join(text.strip().splitlines()[-30:]))
        else:
            print(f"{tool:9s} {name}: PASS | {info['samples']:,} samples in 2 streams, {res['bytes_in']:,} bytes in, "
                  f"{res['bytes_back']:,} bytes back, every one as expected ({time.time() - t0:.0f} s)")
assert all(v['result'] and v['result']['passed'] for v in SIMS.values()), 'a board simulation failed: see above (send me the lines)'
print('\\nThe board design is bit-exact at its pins. When Vivado is free, start the bitstreams (Vivado Tcl Console):')
print('    cd C:/streamlut_board')
print('    source build_board.tcl')"""

C_FILES = """# 9. Every byte of the board test, per model and fold: tx.bin (what the PC sends) and rx_expect.bin (what the board must send back)
import concurrent.futures as cf, multiprocessing as mp, warnings
warnings.filterwarnings('ignore', message='.*multi-threaded.*fork.*')    # harmless here: the workers only run NumPy


def make_files(name):
    key, f = name.split('_f')
    f = int(f)
    ex = pilot_np.load_export(FILES[(key, f)])
    t0 = time.time()
    eps = TEST[f]
    labels = [f"ep{i} cluster {e['cluster']} {e['fault']} cond {e['cond']}" for i, e in enumerate(eps)]
    idx = board.write_board_files(BOARD / name, ex, [(e['x'], pilot_np.speed_bit(e['cond'])) for e in eps], DIDS[name], name, labels=labels)
    return name, {k: v for k, v in idx.items() if k != 'streams'}, round(time.time() - t0, 1)


FILES_INFO = {}
mem = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
avail_gb = mem['MemAvailable'] / 2 ** 20
WORKERS = max(1, min(len(NAMES), (os.cpu_count() or 2) // 2, int(avail_gb // 1.0)))
print(f'{len(NAMES)} model-folds, {WORKERS} at a time ({avail_gb:.1f} GB available); each takes about 5 minutes')
t0 = time.time()
try:
    with cf.ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context('fork')) as pool:
        for fut in cf.as_completed([pool.submit(make_files, n) for n in NAMES]):
            name, info, secs = fut.result()
            FILES_INFO[name] = dict(info, seconds=secs)
            print(f"{name}: {info['samples']:,} samples, {info['tx_bytes'] / 1e6:.1f} MB to send, {info['rx_bytes'] / 1e6:.1f} MB "
                  f"expected back ({secs:.0f} s; {len(FILES_INFO)}/{len(NAMES)} done)", flush=True)
except Exception as e:
    print('parallel run failed (', repr(e), ') - continuing one at a time')
    for name in NAMES:
        if name not in FILES_INFO:
            name, info, secs = make_files(name)
            FILES_INFO[name] = dict(info, seconds=secs)
            print(f"{name}: {info['samples']:,} samples ({secs:.0f} s)", flush=True)
print(f'all files written in {time.time() - t0:.0f} s')"""

C_CHECK = """# 10. A second, independent check of the expected bytes: the board's protocol and hardware arithmetic in Python (board.emulate)
#     on the ID command and the first stream of every model and fold, from tx.bin, against rx_expect.bin
CHECK = {}
for name in NAMES:
    key, f = name.split('_f')
    st = rtl.structure(pilot_np.load_export(FILES[(key, int(f))]))
    idx = json.loads((BOARD / name / 'index.json').read_text())
    s0 = idx['streams'][0]
    with open(BOARD / name / 'tx.bin', 'rb') as fh:
        tx = fh.read(s0['tx_offset'] + s0['tx_len'])
    with open(BOARD / name / 'rx_expect.bin', 'rb') as fh:
        rx = fh.read(s0['rx_offset'] + s0['rx_len'])
    got, _ = board.emulate(st, tx, DIDS[name])
    CHECK[name] = dict(samples=s0['n'], same=got == rx)
    print(f"{name}: first stream, {s0['n']:,} samples: {'same bytes' if got == rx else 'DIFFERENT'}")
assert all(v['same'] for v in CHECK.values()), 'the expected bytes differ from the emulation: send me this output'"""

C_REPORT = """# 11. Save the report, and the steps on Windows
REPORT.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), names=NAMES, generated=GEN, sims=SIMS, files=FILES_INFO,
              emulate_check=CHECK, board_folder=str(BOARD), baud=board.BAUD)
(W8 / 'w8_report.json').write_text(json.dumps(pilot_np.jsonable(REPORT)))
STEPS = \"\"\"Board test, on Windows:
 1. Vivado (normal app, no project open) -> Tcl Console at the bottom:
        cd C:/streamlut_board
        source build_board.tcl
    6 bitstreams, about 20-30 minutes. It ends with: ALL BOARD BUILDS DONE; failed:   (nothing after 'failed:' = all good).
 2. Plug in the Cmod A7. In Vivado, leave the Hardware Manager closed.
 3. Command Prompt (Start -> type cmd -> Enter):
        cd C:\\\\streamlut_board
        python board_host.py
    For each model and fold it programs the board, streams the whole test set (about 2 minutes each) and checks every byte.
 4. Send C:\\\\streamlut_board\\\\board_report.json and C:\\\\streamlut_board\\\\board_builds.txt.
\"\"\"
(BOARD / 'README.txt').write_text(STEPS)
print(STEPS)
print('Also send', W8 / 'w8_report.json', '(JupyterLab: right-click it -> Download).')"""

MD_NEXT = """## Next
Run the steps the last cell printed (Vivado, then `board_host.py`), and send `w8/w8_report.json`, `C:\\streamlut_board\\board_report.json` and `C:\\streamlut_board\\board_builds.txt`. With them, the paper can say that the board itself reproduces every decision of every test sample of every fold, with every popcount and running average checked by CRC, at 100 MHz on the Cmod A7."""


def cells():
    out = [("markdown", MD_INTRO, ""), ("code", C_TOOLS, "local"), ("code", C_SETUP, "local"), ("markdown", MD_CODE, "")]
    for name in PACKAGE:
        body = (HERE / "streamlut" / name).read_text()
        out.append(("code", "%%writefile {CODE}/" + name + "\n" + body, f"write:{name}"))
    out += [("code", C_IMPORT, ""), ("code", C_DATA, ""), ("code", C_GEN, ""), ("code", C_SIMFN, ""),
            ("code", C_SIM, ""), ("code", C_FILES, ""), ("code", C_CHECK, ""), ("code", C_REPORT, ""),
            ("markdown", MD_NEXT, "")]
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_w8_board_local.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
