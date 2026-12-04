# StreamLUT (work in progress)

Streaming weightless (LUT-based) neural networks that learn their temporal taps, for
per-sample sensor inference on a low-cost FPGA (Digilent Cmod A7-35T, XC7A35T).
Code for a planned IEEE Embedded Systems Letters submission.

**Status:**
- **Week 1 (done):** the CWRU data pipeline and the frozen evaluation protocol.
- **Week 2 (running):** the CWRU pilot for gate G0, three model families:
  - A′: a streamed flat DWN with taps at the input only;
  - C: StreamLUT with fixed dilated taps at every layer;
  - E: a causal dilated CNN with the same receptive field (683 samples).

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
    - the LUT+SRL cost model;
    - the G0 evidence, with paired cluster-bootstrap CIs.
  - `models.py`: A′, C and E in PyTorch (torch-dwn), training, chunked stream scoring, integer export and a GPU self-check.
- `notebooks/` holds the exact notebooks that were run on Colab:
  - `paper2_w1_setup_cwru_v1_1.ipynb`: Week 1, first version.
  - `paper2_w1_setup_cwru_v1_1b.ipynb`: Week 1, as run. It works without a GPU and uses protocol v1.1.
  - `paper2_w2_pilot_g0.ipynb`: Week 2, the pilot. It needs a T4 GPU and takes about 1–1.5 h.
- `build_notebook.py` and `build_w2_notebook.py` rebuild the notebooks from `streamlut/`. They write to the repo root; root-level notebooks are ignored by git.
- `tests/`:
  - `run_local_test.py`: end-to-end data and protocol test on synthetic CWRU-shaped files.
  - `test_notebook_glue.py`: runs the Week 1 notebook's non-Colab cells.
  - `fake_torch.py`: a NumPy stand-in for torch and torch-dwn, for tests without a GPU.
  - `test_models_fake.py`: runs `models.py` on the stand-in.
  - `test_w2_glue.py`: runs every Week 2 notebook cell on the stand-in with tiny models.

## Data
- The notebooks download the CWRU bearing data from engineering.case.edu. It is not stored here.
- Every class uses the 48 kHz drive-end files, decimated to 12 kHz with the same filter.
- File 174 is excluded; `cwru.EXCLUDE` gives the reason.
- Each fold holds out one fault size (after Hendriks et al., MSSP 169, 2022).

## Protocol versions
- **v1.1:** frozen for Week 1. It set the episodes, the commit rule, the delay and false-alarm definitions, and the bootstrap.
- **v1.2:** fixed before any model was scored. It makes two changes:
  1. It adds a secondary fault-vs-normal detection delay: the first commit to *any* fault class after the onset that then holds for 0.5 s.
  2. It changes the operating-point fallback. When no validation setting is clean, the rule now takes the highest validation macro-F1. The v1.1 fallback took the fewest false alarms first, which could pick a setting that never commits.

  The stream settings are unchanged, so the Week 1 streams are reused.

## Local tests (no GPU needed)
```
pip install -r requirements.txt
python tests/run_local_test.py
python tests/test_notebook_glue.py
python tests/test_models_fake.py
python tests/test_w2_glue.py
```

## License
MIT (see LICENSE).
