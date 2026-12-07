"""Week 10a: the package (build_w10a_package.py) and its runner (streamlut/w10a_host.py).
- The zip holds the Week 7 Verilog unchanged, a Vivado script with Week 7's build procedure for the
  XC7S6, and two Vitis HLS builds of the LUT-only CNN that read Week 9's files from C:/streamlut_cnn.
- The new cnn.cpp equals Week 9's after the preprocessor for RT, RT2 and FAST (needs g++), and adds
  the LUT-only pragmas.
- w10a_host.py runs with Vivado and Vitis replaced by stand-ins that write reports in their formats
  (the StreamLUT reports are the real Week 7 XC7S15 ones, renamed); a failed build is reported.
No Vivado or Vitis is needed."""
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import build_w10a_package as bw  # noqa: E402

tmp = Path(tempfile.mkdtemp())
try:
    zpath = bw.main([str(tmp / "streamlut_w10a.zip")])
    with zipfile.ZipFile(zpath) as z:
        names = set(z.namelist())
        z.extractall(tmp / "x")
    pkg = tmp / "x" / "streamlut_w10a"
    want = {"streamlut_w10a/" + n for n in (
        "README_W10A.txt", "w10a_host.py", "hls_host.py", "vivado/run_w10a.tcl", "vivado/cs_f0/cs_f0.v", "vivado/cenv_f0/cenv_f0.v",
        "es_f0/cnn.cpp", "eenv_f0/cnn.cpp", "tcl/es_f0_rt2lut_s15.tcl", "tcl/eenv_f0_rt2lut_s15.tcl", "components.json",
        "arduino/w10_ina219_logger/w10_ina219_logger.ino")}
    assert names == want, names ^ want
    for d in ("cs_f0", "cenv_f0"):
        assert (pkg / "vivado" / d / f"{d}.v").read_bytes() == (ROOT / "hardware/streamlut_verilog" / f"{d}.v").read_bytes()
    tcl = (pkg / "vivado/run_w10a.tcl").read_text()
    week7 = (ROOT / "results/vivado_streamlut/run_all.tcl").read_text()
    proc = week7[week7.index("proc build"):week7.index("set failed {}")]
    assert proc in tcl and tcl.count("xc7s6csga225-1 10.000") == 2 and "xc7s15" not in tcl and "xc7a35t" not in tcl
    comps = json.loads((pkg / "components.json").read_text())
    assert [c["name"] for c in comps] == ["es_f0_rt2lut_s15", "eenv_f0_rt2lut_s15"] and all(c["csim"] for c in comps)
    for m in ("es_f0", "eenv_f0"):
        t = (pkg / "tcl" / f"{m}_rt2lut_s15.tcl").read_text()
        assert f"add_files C:/streamlut_w10a/{m}/cnn.cpp -cflags \"-IC:/streamlut_cnn/{m} -DRT2 -DLUTONLY\"" in t
        assert f"add_files -tb C:/streamlut_cnn/{m}/cnn_tb.cpp" in t and "{xc7s15csga225-1}" in t and "csim_design" in t

    # the new cnn.cpp = Week 9's after the preprocessor (RT, RT2, FAST), plus the LUT-only lines
    if shutil.which("g++"):
        inc = tmp / "inc"
        inc.mkdir()
        (inc / "cnn_params.h").write_text("// placeholder: only the preprocessor runs\n")
        for m in ("es_f0", "eenv_f0"):
            old, new = ROOT / "hardware/cnn_hls" / m / "cnn.cpp", pkg / m / "cnn.cpp"

            def pp(f, *flags):
                return subprocess.run(["g++", "-E", "-P", "-I", str(inc), *flags, str(f)], capture_output=True, text=True, check=True).stdout

            for flags in ((), ("-DRT2",), ("-DFAST",)):
                assert pp(old, *flags) == pp(new, *flags), (m, flags)
            lut = pp(new, "-DRT2", "-DLUTONLY")
            assert lut.count("bind_storage") == 27 and lut.count("op=mul impl=fabric") == 6, m
            assert "impl=lutram" in lut and "bram" not in lut.lower()
        print("  cnn.cpp: RT, RT2 and FAST unchanged after the preprocessor; LUT-only adds 27 storage and 6 multiplier pragmas")
    else:
        print("  (g++ not found: the preprocessor comparison was skipped)")

    # the runner, with stand-ins for Vivado and Vitis
    cnn = tmp / "streamlut_cnn"
    for m in ("es_f0", "eenv_f0"):
        (cnn / m).mkdir(parents=True)
    sys.path.insert(0, str(pkg))
    import w10a_host  # noqa: E402

    try:                                                            # Week 9's files must be there first
        w10a_host.main(["--folder", str(pkg), "--cnn-dir", str(cnn)], vivado_runner=lambda v: "", hls_runner=lambda c, h: "")
        raise AssertionError("missing Week 9 files were not caught")
    except SystemExit as e:
        assert "cnn_params.h" in str(e)
    for m in ("es_f0", "eenv_f0"):
        for f in w10a_host.CNN_FILES:
            (cnn / m / f).write_text("x\n")

    W7 = ROOT / "results/vivado_streamlut"

    def fake_vivado(vdir):
        """cs_f0 builds (the Week 7 XC7S15 reports, renamed); cenv_f0 fails in placement."""
        for k in ("util", "timing", "power"):
            shutil.copy(W7 / "cs_f0" / f"cs_f0_xc7s15csga225-1_{k}.txt", vdir / "cs_f0" / f"cs_f0_xc7s6csga225-1_{k}.txt")
        return ("INFO: cs_f0 done\nERROR: [Place 30-640] Place Check : This design requires more Slice LUTs cells than are available\n"
                "BUILD FAILED: cenv_f0 xc7s6csga225-1: ERROR: [Common 17-69] Command failed: Placer could not place all instances\n"
                "ALL BUILDS DONE; failed: cenv_f0_s6\n")

    CSYNTH = ("<profile><PerformanceEstimates><SummaryOfTimingAnalysis><EstimatedClockPeriod>7.9</EstimatedClockPeriod></SummaryOfTimingAnalysis>"
              "<SummaryOfOverallLatency><Best-caseLatency>3390</Best-caseLatency><Worst-caseLatency>3390</Worst-caseLatency>"
              "<Interval-min>3391</Interval-min><Interval-max>3391</Interval-max></SummaryOfOverallLatency></PerformanceEstimates>"
              "<AreaEstimates><Resources><BRAM_18K>0</BRAM_18K><DSP>0</DSP><FF>2500</FF><LUT>4100</LUT></Resources></AreaEstimates></profile>")
    IMPL = ("#=== Post-Implementation Resource usage ===\nSLICE:          900\nLUT:            3870\nFF:             2400\n"
            "DSP:              0\nSRL:             40\nBRAM:             0\n#=== Final timing ===\nCP required:                     10.000\n"
            "CP achieved post-synthesis:      8.1\nCP achieved post-implementation: 8.9\nTiming met\n")

    def fake_vitis(c, here):
        cdir = here / c["name"]
        (cdir / "hls/syn/report").mkdir(parents=True, exist_ok=True)
        (cdir / "hls/syn/report/csynth.xml").write_text(CSYNTH)
        (cdir / "hls/impl/report/verilog").mkdir(parents=True, exist_ok=True)
        (cdir / "hls/impl/report/verilog/export_impl.rpt").write_text(IMPL)
        (cdir / "hls/impl/verilog/report").mkdir(parents=True, exist_ok=True)
        (cdir / "hls/impl/verilog/report/cnn_top_power_routed.rpt").write_text("| Total On-Chip Power (W)  | 0.061        |\n")
        return "RESULT: 4896 samples in, 2500 checked, 0 MISMATCHES\nPASS: bit-exact\n"

    s = w10a_host.main(["--folder", str(pkg), "--cnn-dir", str(cnn)], vivado_runner=fake_vivado, hls_runner=fake_vitis)
    v = s["vivado_builds"]
    assert v["cs_f0_s6"]["built"] and v["cs_f0_s6"]["lut"] == 2044 and v["cs_f0_s6"]["dsp"] == 0 and v["cs_f0_s6"]["bram"] == 0
    assert v["cs_f0_s6"]["timing_met"] and v["cs_f0_s6"]["fmax_mhz"] == 117.2 and v["cs_f0_s6"]["lut_avail"] == 8000
    assert not v["cenv_f0_s6"]["built"] and any("Place 30-640" in e for e in v["cenv_f0_s6"]["errors"])
    h = s["hls_builds"]
    assert set(h) == {"es_f0_rt2lut_s15", "eenv_f0_rt2lut_s15"}
    for r in h.values():
        assert r["csim"]["passed"] and r["impl"]["lut"] == 3870 and r["impl"]["dsp"] == 0 and r["impl"]["bram"] == 0
        assert r["synth"]["interval_min"] == 3391 and r["power_w"] == 0.061
    saved = json.loads((pkg / "w10a_summary.json").read_text())
    assert saved["vivado_builds"]["cs_f0_s6"]["lut"] == 2044 and set(saved["hls_builds"]) == set(h)
    with zipfile.ZipFile(pkg / "w10a_reports.zip") as z:
        zn = set(z.namelist())
    assert "w10a_summary.json" in zn and "vivado/cs_f0/cs_f0_xc7s6csga225-1_util.txt" in zn
    assert "logs/vivado_w10a_console.log" in zn and "logs/es_f0_rt2lut_s15.log" in zn
    assert any(n.startswith("eenv_f0_rt2lut_s15/") and n.endswith("power_routed.rpt") for n in zn)
    # --skip-vivado / --skip-hls
    s2 = w10a_host.main(["--folder", str(pkg), "--cnn-dir", str(cnn), "--skip-hls"], vivado_runner=fake_vivado)
    assert s2["hls_builds"] == {} and s2["vivado_builds"]["cs_f0_s6"]["built"]
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("W10A PACKAGE TEST: PASS")
