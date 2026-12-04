# StreamLUT (work in progress)

Streaming weightless (LUT-based) neural networks that learn their temporal taps, for
per-sample sensor inference on a low-cost FPGA (Digilent Cmod A7-35T, XC7A35T).
Code for a planned IEEE Embedded Systems Letters submission.

**Status:** Week 1 is done: the data pipeline and the frozen evaluation protocol
(pilot-v1.1). The models, the Verilog generator and the board results come next.

## Layout
- `streamlut/` is the Python package:
  - `cwru.py`: CWRU loading and file checks, leave-one-fault-size-out folds, 12-bit codes
  - `streams.py`: evaluation streams with control splices (N | N | fault | same fault)
  - `protocol.py`: the commit rule, detection delay, false alarms, per-sample macro-F1, cluster bootstrap
  - `sanity.py`: a difficulty check (window features + random forest; not a paper baseline)
- `notebooks/paper2_w1_setup_cwru_v1_1.ipynb`: a Colab notebook (T4 GPU). It checks torch-dwn, writes the
  package to Google Drive, downloads CWRU, and builds the folds and streams.
- `build_notebook.py`: regenerates the notebook from `streamlut/`, so the two always match.
- `tests/`:
  - `run_local_test.py`: end-to-end test on synthetic CWRU-shaped files
  - `test_notebook_glue.py`: runs the notebook's non-Colab cells

## Data
- The notebook downloads the CWRU bearing data from engineering.case.edu; it is not stored here.
- Every class uses the 48 kHz drive-end files, decimated to 12 kHz with the same filter.
- File 174 is excluded; see `cwru.EXCLUDE` for the reason.
- Each fold holds out one fault size (after Hendriks et al., MSSP 169, 2022).

## Local tests
```
pip install -r requirements.txt
python tests/run_local_test.py
python tests/test_notebook_glue.py
```

## License
MIT (see LICENSE).
