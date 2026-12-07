"""Week 10b: writes streamlut_w10b.zip. Extract it to C:\\ ; it holds one folder, streamlut_w10b.

The energy test on the Cmod A7 (run on Windows):
  python w10b_host.py              simulation check, then the bitstream (StreamLUT cs_f0 and the RT2 CNN
                                   es_f0 in one design, fed from on-chip test samples, modes every 20 s)
  python w10b_host.py --program    programs the board
  python w10b_log.py               logs the INA219 through the Nano, then the energy per decision
The Arduino sketch for the Nano is in arduino\\w10b_ina219_logger.

Run from the repository root:  python build_w10b_package.py [streamlut_w10b.zip]
"""
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOP = "streamlut_w10b"

README = r"""StreamLUT Week 10b (7 Dec 2026): the energy per decision, measured on the Cmod A7.

Needs: Vivado 2025.1, C:\streamlut_cnn from Week 9 (stim.txt and the RT2 CNN IP of es_f0 on the XC7A35T;
the IP is rebuilt with Vitis HLS if it is missing), the Arduino IDE, the Nano, the INA219 wired as in
paper2-w10b-steps.md, and pyserial (python -m pip install pyserial).

1. Build (about 20-40 minutes, unattended):
       cd C:\streamlut_w10b
       python w10b_host.py
   Send back w10b_build.json and w10b_reports.zip.
2. Upload arduino\w10b_ina219_logger\w10b_ina219_logger.ino to the Nano (Arduino IDE), then close the IDE.
3. Plug in the Cmod A7's USB cable:   python w10b_host.py --program
   Then unplug the Cmod A7's USB cable (the Nano keeps it powered).
4. Log (22 minutes, then the analysis):   python w10b_log.py
   Send back w10b_energy.json and the w10b_log_*.csv file.

Folder:
  w10b_host.py, w10b_log.py           the PC side
  hdl\                                w10b_top.v (the design), cs_f0.v (StreamLUT, Week 7), w10b.xdc
  tcl\                                w10b_build.tcl, w10b_program.tcl (run by w10b_host.py)
  arduino\w10b_ina219_logger\         the Nano's logger
  build\                              made by w10b_host.py
"""


def files():
    return {
        "README.txt": README,
        "w10b_host.py": (HERE / "streamlut" / "w10b_host.py").read_text(),
        "w10b_log.py": (HERE / "streamlut" / "w10b_log.py").read_text(),
        "hdl/w10b_top.v": (HERE / "hardware" / "w10b" / "w10b_top.v").read_text(),
        "hdl/cs_f0.v": (HERE / "hardware" / "streamlut_verilog" / "cs_f0.v").read_text(),
        "hdl/w10b.xdc": (HERE / "hardware" / "w10b" / "w10b.xdc").read_text(),
        "tcl/w10b_build.tcl": (HERE / "hardware" / "w10b" / "w10b_build.tcl").read_text(),
        "tcl/w10b_program.tcl": (HERE / "hardware" / "w10b" / "w10b_program.tcl").read_text(),
        "arduino/w10b_ina219_logger/w10b_ina219_logger.ino": (HERE / "streamlut" / "w10b_ina219_logger.ino").read_text(),
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    dest = Path(argv[0]) if argv else HERE / "streamlut_w10b.zip"
    fs = files()
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in fs.items():
            data = text.replace("\r\n", "\n")
            if name.endswith((".txt", ".tcl", ".xdc", ".ino")):
                data = data.replace("\n", "\r\n")                      # Windows line ends for Notepad and the IDE
            z.writestr(f"{TOP}/{name}", data)
    print(f"wrote {dest} ({len(fs)} files)")
    return dest


if __name__ == "__main__":
    main()
