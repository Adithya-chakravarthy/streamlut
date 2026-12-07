RT rebuild of the CNN baseline (6 Dec 2026)

Why: the 4 RT builds crashed inside Vitis HLS 2025.1 (in its own "Range Analysis" pass),
after their C simulation had passed bit-exact. The FAST builds are fine and are not rebuilt.

In this zip (extract into C:\streamlut_cnn and replace the files):
  es_f0\cnn.cpp, eenv_f0\cnn.cpp   the same CNN. FAST is unchanged. RT keeps its tap and output
                                   arrays in memories. RT2 (new, -DRT2) does the same arithmetic as
                                   one flat loop per layer. All three are bit-exact against the
                                   integer model (checked with g++).
  tcl\                             the 12 build scripts (4 new: *_rt2_*)
  components.json                  the 12 builds
  run_rt.bat                       runs only the 8 RT and RT2 builds

Run in a Command Prompt:
    cd C:\streamlut_cnn
    run_rt.bat
About 30-45 minutes. Then send hls_summary.json and hls_reports.zip again.
