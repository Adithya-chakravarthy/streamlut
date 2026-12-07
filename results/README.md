# Results behind the letter

`python paper_numbers.py` (in the repository root) recomputes the letter's numbers from these files.
Each JSON report is the file its notebook saved, unchanged (local paths included).

| File | Written by | Holds |
|---|---|---|
| `w6b_report.json` | Week 6b notebook | StreamLUT (C-S raw, Cenv envelope) and float CNN (E-S, Eenv), 3 folds x 5 seeds, at the float and the integer decision stage; per-episode and per-bearing records; the no-learning baseline; Week 6b's comparisons |
| `w9b_report.json` | Week 9b notebook | the 8-bit CNN, 3 folds x 5 seeds, at the integer stage; H1-H3 (8-bit vs float, StreamLUT vs CNN, healthy bearings) |
| `w9_report.json` | Week 9 notebook | the CNN's fixed point: float check, 8- and 16-bit accuracy, the width rule, the generated C++ |
| `pu_episode_bearings.json` | Paderborn episode-map notebook | the bearings in every validation and test episode |
| `w7_report.json` | Week 7 notebook | the Verilog generator's output per model, the cost model, the Verilator and iverilog simulations of every test episode |
| `vivado_streamlut/` | Vivado 2025.1, Week 7 script (`run_all.tcl`, run in the folder the Week 7 notebook wrote, one subfolder per design with its `.v` from `hardware/streamlut_verilog/`) | utilization, timing and power reports of the out-of-context builds (6 on the XC7A35T, 2 on the XC7S15, and 2 on the XC7S6 in Week 10a with `run_w10a.tcl`) |
| `w10a_summary.json` | `w10a_host.py` (Week 10a) | StreamLUT on the XC7S6 (Vivado) and the LUT-only CNN on the XC7S15 (Vitis HLS): C simulation, resources, timing, power |
| `hls_summary.json` | `hls_host.py` (Week 9 and the RT2 rebuild) | all 12 Vitis HLS builds: C simulation, synthesis and implementation figures |
| `vitis_cnn/` | Vitis HLS 2025.1 | per build (including the two Week 10a `*_rt2lut_s15` builds): `csynth.rpt` and the routed utilization, timing, power and status reports; for the two FAST builds that do not fit the XC7S15, the utilization errors from the log |
| `w10b/` | `w10b_host.py` (xsim check and build) and `w10b_log.py` (measurement), Week 10b | the energy test on the Cmod A7: the xsim check of the mode schedule (`w10b_sim_result.txt`), the build summary and Vivado reports (`w10b_build.json`, `w10b_util.txt`, `w10b_util_hier.txt`, `w10b_timing.txt`, `w10b_power.txt`), the INA219 log of the 22-min run (`w10b_log_20261207_192617.csv`: per 250-ms window and mode, the number of conversions and the sums of the shunt and bus readings) and its analysis (`w10b_energy.json`: the power of each mode against the idle slots around it, and the energy per decision) |
| `w8_report.json` | Week 8 notebook | simulation of the board designs at their UART pins |
| `board_report.json` | `board_host.py` on the Cmod A7 | the board test: every decision byte and every per-stream CRC-32 compared, with the builds' timing |
| `w6_report.json`, `w6c_report.json` | Week 6 and 6c notebooks | ECG (MIT-BIH AFDB): record-wise cross-validation with amplitude, envelope and difference inputs |

Vivado's power figures are vectorless estimates at default switching activity. The energy per decision in the letter was measured on the board (`w10b/`).
