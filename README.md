# StreamLUT

[![DOI](https://zenodo.org/badge/github/1483615003.svg)](https://doi.org/10.5281/zenodo.24942101)

Streaming weightless (lookup-table) neural networks for per-sample fault detection on small FPGAs.

This repository holds the code, the generated hardware and the result files of the letter

> Adithya C, "StreamLUT: Streaming Weightless Neural Networks for Per-Sample Fault Detection on Small FPGAs," submitted to *IEEE Embedded Systems Letters*, 2026.

StreamLUT is a causal, dilated temporal-convolutional weightless network (a DWN with 6-input LUT nodes). It takes one raw 12-bit ADC sample per clock cycle and decides on every sample. Its LUT kernels are shared over time and its history is kept in shift-register delay lines, so the 786 LUT evaluations per sample do not grow with the 683-sample receptive field. A generator (`streamlut/rtl.py`) turns a trained integer model into Verilog that reproduces it bit for bit. On the Paderborn bearing data, with every test bearing unseen, it is compared with a causal CNN of the same receptive field built at 8 bits with Vitis HLS, on the XC7A35T (Digilent Cmod A7) and the XC7S15.

## Check the letter's numbers

```
pip install numpy
python paper_numbers.py
```

The script reads only `results/` and recomputes every number in the letter's tables, accuracy, alarm, hardware, energy, verification and ECG statements: 279 checks, each printed next to the value in the letter. The confidence intervals use the same bootstrap function and seed as the notebooks, so they come out identical. The rows taken from the literature (Einhaus et al.) are not checked.

## Where each result comes from

| In the letter | Produced by | Files |
|---|---|---|
| Table I, StreamLUT rows; no-learning baseline | Week 6b (5 seeds, integer decision stage) | `results/w6b_report.json` |
| Table I, CNN rows; comparisons and CIs; fold-2 analysis | Week 9b (8-bit CNN, 5 seeds) with Week 6b | `results/w9b_report.json`, `results/w6b_report.json` |
| CNN width (8 bits) and the rule that chose it | Week 9 | `results/w9_report.json` |
| Table II and the alarm figures | Weeks 6b and 9b (per-bearing and per-episode records) | as above |
| Bearings behind each test episode (for the bootstrap) | `notebooks/paper2_pu_episode_map.ipynb` | `results/pu_episode_bearings.json` |
| Table III, StreamLUT rows; cost model; Fmax | Week 7 (Vivado out-of-context builds of `hardware/streamlut_verilog/`) | `results/vivado_streamlut/`, `results/w7_report.json` |
| Table III, CNN rows | Week 9 (FAST) and the RT2 rebuild (Vitis HLS 2025.1) | `results/hls_summary.json`, `results/vitis_cnn/` |
| Table III, CNN RT-LUT rows; StreamLUT on the XC7S6 | Week 10a (Vitis HLS 2025.1 `-DRT2 -DLUTONLY`; Vivado out of context) | `results/w10a_summary.json`, `results/vitis_cnn/*_rt2lut_s15/`, `results/vivado_streamlut/*/*_xc7s6csga225-1_*.txt` |
| Measured energy per decision | Week 10b (Cmod A7, INA219 on the VU pin; design and scripts in `hardware/w10b/`, `streamlut/w10b_host.py`, `streamlut/w10b_log.py`) | `results/w10b/` (`w10b_energy.json`, the INA219 log `w10b_log_20261207_192617.csv`, the build reports) |
| Verilator simulation of every test sample | Week 7 | `results/w7_report.json` |
| Board test (Cmod A7, 2-Mbaud UART) | Week 8 | `results/board_report.json`, `results/w8_report.json` |
| Limitations: ECG (MIT-BIH AFDB) | Weeks 6 and 6c | `results/w6_report.json`, `results/w6c_report.json` |

The trained models themselves are not stored here (`*.pt` is ignored). The seed-0 StreamLUT models of all three folds are in `hardware/streamlut_verilog/` in the form the FPGA runs (truth tables as LUT6 INIT values), and the fold-0 CNNs in `hardware/cnn_hls/` (8-bit weights in `cnn_params.h`).

## Development record, by week

The work was run week by week. Each step's questions and decision rules were written down before it ran; where a rule was changed after results had been seen, the record says so (evaluation v1.3 and v1.4 under Protocol versions). The record below is kept as it was written.

- **Week 1 (done):** the CWRU data pipeline and the frozen evaluation protocol.
- **Week 2 (done):** the CWRU pilot for gate G0, three model families:
  - A′: a streamed flat DWN with taps at the input only;
  - C: StreamLUT with fixed dilated taps at every layer;
  - E: a causal dilated CNN with the same receptive field (683 samples).
- **Week 3 (done):** Paderborn (PU) data: download, checks, bearing-wise folds, 12-bit codes and evaluation streams.
- **Week 4 (done):** Paderborn training and gate G0b (passed). After G0, A′ is the method and deeper taps are an ablation. Four model families, sizes S and M, 3 folds:
  - A′ (the method): a streamed flat DWN with learned input taps, one decision per sample;
  - A: a windowed DWN (standard practice), one decision per 341 samples;
  - C: fixed dilated taps at every layer (ablation);
  - E: the causal CNN.
- **Week 5a:** re-scores the 24 Week 4 models from their saved integer models, under evaluation v1.3 (no training):
  - a running average of the class scores before the decision;
  - healthy vs damaged as the main Paderborn task, with 3 classes as the secondary task;
  - near-ties on validation go to the setting with the fewest false alarms.
- **Week 5b:** the tap comparison. With A′'s flat network, do learned input delays beat tuned fixed delays at the same LUT+SRL?
  - fixed sets of 36, 96 or 192 delays, tuned on validation;
  - all 683 delays learned, with and without a marginal shift-register-cost push (`TapDecay`, four strengths);
  - plus C′ (random taps) and D (learned taps at every layer) against C.
- **Week 5c:** every Week 4 and Week 5b model re-scored under evaluation v1.4: one fixed decision stage for all models (argmax of a 256-ms running average), no per-run tuning, no training.
- **Week 5d:** can a streamed LUT network name the fault type on unseen real bearings? 27 runs with five pre-registered questions:
  - a multiplier-free envelope front end (|x[t] − x[t−1]| summed over 1 ms, as 32 thermometer bits) plus a speed bit;
  - training also on the 12 artificial-damage bearings;
  - a test of whether learned delays sit at the bearing's fault periods (local null);
  - learned taps at every layer with the memory cost (D0.16).
- **Week 6:** the second dataset, MIT-BIH AFDB (atrial fibrillation in ECG):
  - record-wise 5-fold cross-validation with C-S, Cenv, E-S and Eenv under the frozen v1.4 decision stage;
  - per-sample, EC57-style episode/duration, onset-delay and Einhaus-style 42-s window metrics, with record-bootstrap CIs.
- **Week 6b (laptop GPU):** C-S, Cenv, E-S and Eenv with 4 more seeds on Paderborn (seed 0 re-scored), the FPGA's integer decision stage (Z ← Z + s − (Z >> 12) on the popcounts, ties to the lower class), a no-learning baseline (a threshold on RMS, envelope mean or kurtosis of the last 256 ms) and confidence intervals that resample whole test bearings and seeds.
- **Week 6c (laptop GPU):** the ECG difference-channel fallback of plan v3.2, run because raw thresholds failed across AFDB records in Week 6: the same models and recipe with the first difference of the codes as input (Cd, Ed), compared with Week 6's models.
- **Week 7 (laptop, CPU):** the Verilog generator (`streamlut/rtl.py`): one module per integer export (thermometer and envelope front end, LUT layers with shift registers, popcount, the integer decision stage), a self-checking testbench, bit-exact simulation of every test episode with Verilator (and iverilog on an excerpt), and Vivado out-of-context builds on the XC7A35T and XC7S15.
- **Week 8 (laptop, CPU, then the Cmod A7):** the board test (`streamlut/board.py`, `streamlut/board_host.py`). The Week 7 core runs at 100 MHz (MMCM from the board's 12 MHz) behind a 2-Mbaud UART with a small protocol (START, REPORT, ID). The board returns one byte per output sample and, per stream, a count and a CRC-32 of every popcount and running average. The board top is simulated at its UART pins with iverilog and Verilator. Vivado builds the bitstreams, and a Windows script programs the board for each model and fold, streams the whole test set and compares every byte with the Python reference.
- **Week 9 (laptop, then Vitis HLS on Windows):** the CNN baselines (E-S, Eenv) on the same FPGAs (`streamlut/cnnq.py`, `streamlut/cnn_hls.py`, `streamlut/hls_host.py`).
  - Fixed point after training: per-channel power-of-two weight scales, per-layer activation scales from training data; 8 or 16 bits by a validation rule.
  - Accuracy on every fold at float, 8 and 16 bits.
  - C++ for Vitis HLS with the LUT networks' streaming structure: delay lines per layer, the same integer decision stage. It is checked bit for bit against the integer model with g++ and with Vitis C simulation.
  - Three forms of the same arithmetic, built on the XC7A35T and XC7S15 at 100 MHz: FAST (the 48 products of an output channel in parallel), RT (one multiply-accumulate per clock, nested loops) and RT2 (as RT, one flat loop per layer).
  - Vitis HLS 2025.1 crashed on all four RT builds (in its own range-analysis pass, after the C simulation had passed). RT2 was added on 6 Dec and built on both FPGAs; `hardware/cnn_hls/` holds the C++ and scripts of that rebuild exactly as run. The letter's real-time CNN rows are RT2.
- **Week 9b (laptop):** the 8-bit CNN (the width Week 9 chose, as built for the FPGA) for all five seeds, scored with the integer decision stage, and Week 6b's comparisons redone with it (H1: 8-bit against float; H2: StreamLUT against the CNN, significant only if the CI excludes 0 with both CNN versions; H3: unseen healthy bearings read correctly). No training. The letter's accuracy tables use these runs for the CNN.
- **Week 10a (Windows):** two extra hardware comparisons, no training (`build_w10a_package.py`, `streamlut/w10a_host.py`). StreamLUT raw and envelope (fold 0) out of context on the XC7S6, the smallest Spartan-7; and the RT2 CNN with every memory in LUTs and its multipliers in logic (`-DRT2 -DLUTONLY`, "RT-LUT") on the XC7S15, with a Vitis C simulation first.
- **Week 10b (Windows, Cmod A7, Arduino Nano, INA219):** the energy per decision (`build_w10b_package.py`, `hardware/w10b/`). One design holds StreamLUT (cs_f0) and the RT2 CNN (es_f0, the Week 9 HLS IP), fed from the CNN's test stimulus stored on chip; it switches every 20 s between idle, StreamLUT at 16 kHz and at 100 MS/s, the sample memory alone, and the CNN at 16 kHz and back to back, and shows the mode on three pins. `w10b_host.py` checks the design in xsim and builds it; the Nano (`w10b_ina219_logger.ino`) sums the INA219's conversions per 250-ms window and mode; `w10b_log.py` logs them and compares each mode with the idle slots around it.
- **Laptop GPU check:** a one-time notebook that verifies the code on the user's own GPU (WSL2 Ubuntu): self-tests, speed and memory of every model kind, and integer exactness.

**Not done:** energy measured on the board. The letter reports Vivado's power estimates and says so.


## Layout
- `streamlut/` is the Python package:
  - `cwru.py`: CWRU loading and file checks, leave-one-fault-size-out folds, 12-bit codes.
  - `streams.py`: evaluation streams with control splices (N | N | fault | same fault).
  - `protocol.py`: the commit rule, detection delay, false alarms, per-sample macro-F1 and the cluster bootstrap. Currently **pilot-v1.2**.
  - `sanity.py`: a difficulty check (window features + random forest). It is not a paper baseline.
  - `pilot_np.py`: everything in the pilot that needs no GPU:
    - thermometer thresholds, fixed LUT wiring, the class-balanced crop sampler;
    - an integer (NumPy) reference of the streamed DWN, and its export format;
    - the LUT+SRL cost model (corrected on 5 Dec: a tap at the end of a 32-step segment uses the SRL's free cascade output);
    - the G0 evidence, with paired cluster-bootstrap CIs;
    - the Paderborn sizes (`SIZES_PU`, `TRAIN_PU`), paired model comparisons with fold-stratified cluster-bootstrap CIs, and the G0b evidence;
    - diagnostics at the operating point: short-lived vs persistent false alarms after control splices, and how each test bearing is classified;
    - evaluation v1.3 (`evaluate_run_v13`): running average, healthy-vs-damaged scores and episodes, and the stability-aware operating point;
    - candidate-delay sets (`log_delays`, `d_candidates`, `random_taps`) and per-tap marginal SRL costs (`marginal_tap_costs`);
    - evaluation v1.4 (`V14`, `evaluate_run_v14`): the fixed decision stage, with and without it, and test curves for the figures;
    - the W5d front end (`FE_RAW`, `FE_PHYS`, `envelope_np`, `source_bits_np`, `speed_bit`). The integer reference and the export format carry it. Its hardware cost: the envelope datapath, comparators per used envelope bit, and a free speed bit;
    - the fault-period test (`fault_periods`, `period_alignment` with uniform and local nulls, `period_alignment_pooled`, `period_profile`);
    - the envelope front end without a speed bit (`FE_ENV`), used for ECG.
  - `afdb.py`: the MIT-BIH AF database. It holds:
    - the download;
    - WFDB readers (header, format-212 signals, MIT annotations) and matching writers for the tests;
    - rhythm labels and flat-line masks;
    - record-wise folds and a class-balanced crop sampler;
    - the AF metrics (per-sample with guard bands, EC57-style episodes and durations, onset delay, false alarms per hour, 42-s windows), with record-bootstrap CIs.
  - `models.py`: A′, A, C and E in PyTorch (torch-dwn), training, chunked stream scoring (A: one decision per hop, held in between), integer export, `IntDWN` (re-scores a saved integer model on the GPU, reading each LUT input at its own delay), the W5b kinds (F: flat over a delay subset, trained on windows and streamed per sample; D; C′), `TapDecay`, and the W5d front end in every model (envelope and speed bits for the DWNs, extra input channels for the CNN). A GPU self-check covers all of it.
  - `pu.py`: Paderborn download (official server, Zenodo mirror as an MD5-checked fallback), RAR extraction, `vibration_1` loading and checks, decimation to 16 kHz, bearing-wise folds and PU evaluation streams.
- `notebooks/` holds the exact notebooks that were run on Colab:
  - `paper2_w1_setup_cwru_v1_1.ipynb`: Week 1, first version.
  - `paper2_w1_setup_cwru_v1_1b.ipynb`: Week 1, as run. It works without a GPU and uses protocol v1.1.
  - `paper2_w2_pilot_g0.ipynb`: Week 2, the pilot. It needs a T4 GPU and takes about 1–1.5 h.
  - `paper2_w3_paderborn.ipynb`: Week 3, the Paderborn data. CPU only; 30–60 min, mostly download.
  - `paper2_w4_paderborn_train.ipynb`: Week 4, Paderborn training of A′, A, C and E (24 runs, 4,000 steps each) and gate G0b. It needs a T4 GPU and took 4 h; it can be resumed.
  - `paper2_w5a_rescore.ipynb`: Week 5a, re-scoring of the Week 4 models under evaluation v1.3. T4 GPU, about 1½ h, no training.
  - `paper2_w5b_taps.ipynb`: Week 5b, the tap comparison (27 trained runs + 6 re-scored). T4 GPU, about 4 h, resumable.
  - `paper2_w5c_v14.ipynb`: Week 5c, all 57 model–mode pairs re-scored under v1.4. T4 GPU, about 1 h.
  - `paper2_w5d_physics.ipynb`: Week 5d, the physics front end, artificial-damage training, the fault-period test and learned per-layer taps (27 runs). T4 GPU, about 4–4½ h, resumable.
  - `paper2_w6_afdb.ipynb`: Week 6, AFDB with record-wise 5-fold CV (20 runs). T4 GPU, about 2–2½ h, resumable.
  - `paper2_w6_afdb_local.ipynb`: the same Week 6 notebook for the laptop GPU (JupyterLab in WSL2 Ubuntu; data and results in `~/streamlut_drive`), about 1–1½ h.
  - `paper2_w6b_seeds_local.ipynb`: Week 6b on the laptop GPU (seeds, integer decision stage, no-learning baseline), about 2–3 h, resumable. Needs the Week 3 data and the Week 4 / 5d models copied to `~/streamlut_drive`.
  - `paper2_w6c_diff_local.ipynb`: Week 6c on the laptop GPU (AFDB with the difference channel), about 30 min. Needs Week 6's AFDB download and runs in `~/streamlut_drive`.
  - `paper2_w7_rtl_local.ipynb`: Week 7 on the laptop (no GPU): Verilog for C-S and Cenv, bit-exact simulation against the Python models, and the Vivado script (`C:\streamlut_hw\run_all.tcl`). About 20–40 min.
  - `paper2_w8_board_local.ipynb`: Week 8 on the laptop (no GPU), about 10–20 min. It writes `C:\streamlut_board\`: the board Verilog, the Cmod A7 pins, `build_board.tcl` (6 bitstreams), the test files (`tx.bin`, `rx_expect.bin`, `index.json` per model and fold) and `board_host.py`, after simulating the board at its UART pins.
  - `paper2_w9_cnn_hls_local.ipynb`: Week 9 on the laptop (GPU optional), about 10–20 min, as run: it builds RT and FAST. It writes `C:\streamlut_cnn\` (C++ for Vitis HLS, test vectors, one Tcl script per build, `hls_host.py`). Then `python hls_host.py` on Windows runs the Vitis builds and writes `hls_summary.json`. `build_w9_notebook.py` now regenerates it with RT2 as well (12 builds).
  - `paper2_w9b_cnn_int8_seeds_local.ipynb`: Week 9b on the laptop, about 20–30 min, no training. Needs Weeks 6b and 9 in `~/streamlut_drive`.
  - `paper2_pu_episode_map.ipynb`: exports each Paderborn validation/test episode's bearings, for the two-way bootstrap. Colab CPU, about 1 min.
  - `paper2_local_gpu_check.ipynb`: a one-time check of the user's own GPU (JupyterLab in WSL2 Ubuntu), about 15–20 min.
- `build_notebook.py`, `build_w2_notebook.py` to `build_w4_notebook.py`, `build_w5a_notebook.py` to `build_w5d_notebook.py`, `build_w6_notebook.py` (`--local` for the laptop version), `build_w6b_notebook.py`, `build_w6c_notebook.py`, `build_w7_notebook.py`, `build_w8_notebook.py`, `build_w9_notebook.py`, `build_w9b_notebook.py`, `build_local_check_notebook.py` and `build_pu_map_notebook.py` rebuild the notebooks from `streamlut/`. They write to the repo root; root-level notebooks are ignored by git.
- `tests/`:
  - `run_local_test.py`: end-to-end data and protocol test on synthetic CWRU-shaped files.
  - `test_notebook_glue.py`: runs the Week 1 notebook's non-Colab cells.
  - `fake_torch.py`: a NumPy stand-in for torch and torch-dwn, for tests without a GPU.
  - `test_models_fake.py`: runs `models.py` on the stand-in.
  - `test_w2_glue.py`: runs every Week 2 notebook cell on the stand-in with tiny models.
  - `test_w3_glue.py`: runs every Week 3 notebook cell against a fake download server with synthetic, PU-shaped archives, including the file quirks the checks must catch.
  - `test_w4_glue.py`: runs every Week 4 notebook cell on the stand-in with tiny models, using the Week 3 test output.
  - `test_w5a_glue.py`: runs every Week 5a notebook cell on the Week 4 test output, including the exact reproduction of every Week 4 result.
  - `test_w5b_glue.py`: runs every Week 5b notebook cell on the Week 4 test output with tiny models (33 runs, decision rule, figure, report).
  - `test_w5c_glue.py`: runs every Week 5c notebook cell on the Week 5b test output (57 scorings, both tasks, comparisons, figures, report).
  - `test_w5d_glue.py`: runs every Week 5d notebook cell on the Week 5c test output plus synthetic artificial-damage bearings (27 runs, 9 references, two of them scored by the notebook itself, Q1–Q5, period tests, figures, report).
  - `test_w6_glue.py`: runs every Week 6 notebook cell against a local web server holding a synthetic AFDB in the real WFDB formats (download, reader, folds, 20 runs, resume, A1–A4, figure, Paderborn map, report).
  - `test_local_check_glue.py`: runs the laptop GPU check notebook on the stand-in.
  - `test_w6_local_variant.py`: checks that the laptop version of Week 6 differs from the Colab version only in its setup cells, runs those, and runs the Paderborn map notebook.
  - `test_w6c_glue.py`: runs every Week 6c notebook cell on the Week 6 test output (synthetic AFDB and tiny runs): the difference input and its thresholds, Week 6's models unchanged in the comparisons, resume.
  - `test_w7_glue.py`: runs every Week 7 notebook cell with the simulators replaced by the Python testbench (`rtl.check_files`) on the same stimulus files (generation, wiring check, files, parsing, Vivado script, report), and checks that a wrong expectation is caught.
  - `test_w8_glue.py`: runs every Week 8 notebook cell with the simulators replaced by the board's Python model (`board.emulate`) on the same files, then runs `board_host.py` on the folder it wrote against a fake board.
  - `test_w9_glue.py`: runs every Week 9 notebook cell with the NumPy stand-in for torch and tiny CNNs (float check, fixed point, accuracy, width rule, C++ in all three forms checked with g++, the Tcl files), then `hls_host.py` with a stand-in for Vitis that writes its report formats.
  - `test_w9b_glue.py`: runs every Week 9b notebook cell on the Week 6b and Week 9 test output (seed 0 must reproduce Week 9, resume, the float-CNN comparisons must reproduce Week 6b, H3 against a direct count).
  - `test_w10a_package.py`: the Week 10a package, the LUT-only pragmas (RT, RT2 and FAST unchanged after the preprocessor), the host with stand-ins for Vivado and Vitis.
  - `test_w10b_package.py`: the Week 10b package; the ports and pins of the energy-test design; a cycle model of its control logic against the testbench's checks; the host with stand-ins for Vivado, Vitis and the programmer; the analysis on a synthetic log; the sketch against an Arduino stub.
  - `test_board_host.py`: `board_host.py` against a fake serial port backed by `board.emulate`: all pass, window mode, a corrupted byte (located), a lost byte (flagged), the wrong bitstream (ID check).
  - `test_w6b_glue.py`: runs every Week 6b notebook cell on the Week 5d test output with tiny models (seed-0 re-scoring that must reproduce Weeks 5c/5d exactly, two trained seeds, integer stage, baseline, summary, resume).

- `hardware/`: the designs exactly as built (see `hardware/README.md`): the StreamLUT Verilog of the six models in the letter, and the CNN's C++ and Vitis scripts of the RT2 rebuild.
- `results/`: the reports of every run behind the letter and the Vivado and Vitis reports of its hardware rows (see `results/README.md`).
- `paper_numbers.py`: recomputes every number in the letter's tables and results from `results/` and compares it with the printed value.

## Data
No data set is stored here; the notebooks download them. The one exception is the CNN's test stimulus: `hardware/cnn_hls/*/stim.txt` holds short excerpts of the Paderborn test streams as 12-bit codes, with the CNN's expected outputs in `expect.txt`. They drive the C simulation and, in Week 10b, the samples held on chip. They are derived from the Paderborn data and keep that licence (CC BY-NC 4.0, attribution below), not the MIT licence of the code.

**CWRU (pilot):**
- From engineering.case.edu.
- Every class uses the 48 kHz drive-end files, decimated to 12 kHz with the same filter.
- File 174 is excluded; `cwru.EXCLUDE` gives the reason.
- Each fold holds out one fault size (after Hendriks et al., MSSP 169, 2022).

**Paderborn (main benchmark):**
- KAt-DataCenter, Paderborn University (Lessmeier et al., PHME 2016), licence CC BY-NC 4.0.
- Classes: healthy (K001–K006), inner race (KI04, KI14, KI16, KI17, KI18, KI21) and outer race (KA04, KA15, KA16, KA22, KA30), all real damage from accelerated lifetime tests. The combined-damage bearings KB23, KB24 and KB27 are excluded.
- 3 bearing-wise folds (`pu.FOLD_TEST`): every bearing, healthy ones included, is tested exactly once. Validation uses one other bearing per class.
- The 12 artificially damaged bearings are used only as extra training data (from Week 5d, in the `-art` runs), never for validation or test.
- `vibration_1` is decimated from 64 kHz to 16 kHz with the same filter for every class.
- Each evaluation episode keeps one operating condition, and its control splices join different bearings.

**MIT-BIH AFDB (second dataset, from Week 6):**
- PhysioNet (Moody and Mark, 1983), open access.
- The 23 records with signals, lead 1, 250 Hz. The stored 12-bit ADC codes are used as they are.
- Labels from the reference rhythm annotations: AF = AFIB; non-AF = N, AFL and J. Flat lines of ≥ 1 s are excluded.
- Record-wise 5-fold cross-validation (`afdb.make_folds`): records are sorted by AF share and dealt in a snake order, and every record is tested exactly once.

## Protocol versions
- **v1.1:** frozen for Week 1. It set the episodes, the commit rule, the delay and false-alarm definitions, and the bootstrap.
- **v1.2:** fixed before any model was scored. It makes two changes:
  1. It adds a secondary fault-vs-normal detection delay: the first commit to *any* fault class after the onset that then holds for 0.5 s.
  2. It changes the operating-point fallback. When no validation setting is clean, the rule now takes the highest validation macro-F1. The v1.1 fallback took the fewest false alarms first, which could pick a setting that never commits.

  The stream settings are unchanged, so the Week 1 streams are reused.
- **PU:** `pu.PROTOCOL` is v1.2 with fs = 16 kHz.
- **Evaluation v1.3 (5 Dec 2026), decided after the Week 4 results and applied to every model alike:**
  - the streams, splices, guard bands, θ quantiles, k grid and bootstrap are unchanged;
  - added: a running average of the class scores before the commit rule (length 2^b, b ∈ {0, 8, 10, 12}, chosen on validation with θ and k);
  - healthy vs damaged becomes Paderborn's main task;
  - near-ties within 0.01 of the best validation F1 go to the fewest false alarms per hour;
  - the v1.2 results are kept.
- **Evaluation v1.4 (5 Dec 2026), decided after the Week 5a results from validation data only:**
  - one fixed decision stage for every model and fold, with no per-run tuning: the class at each sample is the argmax of the 256-ms running average of the class scores (b = 12, θ = 0, k = 1);
  - chosen once from the pooled Week 4 validation sweeps;
  - frozen from Week 5c on.
- **AFDB (`afdb.PROTOCOL_AF`, af-v1.0, fixed before any Week 6 run):**
  - the same integer decision stage (b = 12, θ = 0, k = 1), which is 16.4 s at 250 Hz;
  - per-sample metrics after a 60-s warm-up and outside ±5 s of every rhythm or validity change;
  - EC57-style episodes and durations, onset delay with a 5-s hold, and 42-s windows.

## Local tests (no GPU needed)
```
pip install -r requirements.txt
python tests/run_local_test.py
python tests/test_notebook_glue.py
python tests/test_models_fake.py
python tests/test_w2_glue.py
python tests/test_w3_glue.py
python tests/test_w4_glue.py
python tests/test_w5a_glue.py
python tests/test_w5b_glue.py
python tests/test_w5c_glue.py
python tests/test_w5d_glue.py
python tests/test_w6_glue.py
python tests/test_local_check_glue.py
python tests/test_w6_local_variant.py
python tests/test_w6b_glue.py
python tests/test_w6c_glue.py
python tests/test_w7_glue.py
python tests/test_board_host.py
python tests/test_w8_glue.py
python tests/test_w9_glue.py
python tests/test_w9b_glue.py
python tests/test_w10a_package.py
python tests/test_w10b_package.py
python paper_numbers.py
```

`python -c "from streamlut import rtl; rtl.self_test()"` checks the generator's wiring in Python (no simulator needed); the Week 7 notebook then simulates the Verilog itself with Verilator and iverilog. `python -c "from streamlut import board; board.self_test()"` checks the board protocol: the expected bytes against an independent emulation, the CRC, and the packet layouts. `python -c "from streamlut import cnnq, cnn_hls; cnnq.self_test(); cnn_hls.self_test()"` checks the fixed-point CNN and compiles its C++ (RT, RT2 and FAST) with g++. `python paper_numbers.py` recomputes the letter's numbers from `results/` (about 20 s).

## License
Code: MIT (see LICENSE). The data sets keep their own licences (see Data); the Paderborn test excerpts in `hardware/cnn_hls/*/stim.txt` and `expect.txt` are under CC BY-NC 4.0, not MIT.

## Citation
If you use this code, please cite the letter (see `CITATION.cff`). The releases are archived on Zenodo: https://doi.org/10.5281/zenodo.24942101 resolves to the newest release (v1.0: https://doi.org/10.5281/zenodo.24942102).
