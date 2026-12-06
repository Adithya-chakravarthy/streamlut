# StreamLUT (work in progress)

Streaming weightless (LUT-based) neural networks that learn their temporal taps, for
per-sample sensor inference on a low-cost FPGA (Digilent Cmod A7-35T, XC7A35T).
Code for a planned IEEE Embedded Systems Letters submission.

**Status:**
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
- **Laptop GPU check:** a one-time notebook that verifies the code on the user's own GPU (WSL2 Ubuntu): self-tests, speed and memory of every model kind, and integer exactness.

The Verilog generator and the board results come later.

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
  - `paper2_pu_episode_map.ipynb`: exports each Paderborn validation/test episode's bearings, for the two-way bootstrap. Colab CPU, about 1 min.
  - `paper2_local_gpu_check.ipynb`: a one-time check of the user's own GPU (JupyterLab in WSL2 Ubuntu), about 15–20 min.
- `build_notebook.py`, `build_w2_notebook.py` to `build_w4_notebook.py`, `build_w5a_notebook.py` to `build_w5d_notebook.py`, `build_w6_notebook.py` (`--local` for the laptop version), `build_local_check_notebook.py` and `build_pu_map_notebook.py` rebuild the notebooks from `streamlut/`. They write to the repo root; root-level notebooks are ignored by git.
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

## Data
No data set is stored here; the notebooks download them.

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
```

## License
MIT (see LICENSE).
