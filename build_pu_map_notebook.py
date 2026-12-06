"""Builds paper2_pu_episode_map.ipynb: a one-minute Colab notebook (CPU runtime is enough)
that exports each Paderborn validation/test episode's four bearings from the Week 3 streams
in Drive, for the two-way (healthy and fault bearing) bootstrap of the W5c/W5d comparisons.
It uses the project code already in Drive (written there by the earlier notebooks)."""
import json
import sys
from pathlib import Path

from build_notebook import to_ipynb

HERE = Path(__file__).resolve().parent

MD_INTRO = """# StreamLUT — Paderborn episode map (one minute, CPU runtime)

This exports, for every Paderborn validation and test episode, its four bearings (healthy A | healthy B | fault C | fault D) from the Week 3 streams in Drive.

**Why:** our confidence intervals so far resampled only the damaged bearings. With this map they can also resample the healthy ones, which W5c showed drive the biggest differences between models.

- Runtime → Change runtime type → **CPU** is enough → Save. Then Runtime → **Run all**, and allow Drive access.
- The last cell downloads `pu_episode_bearings.json` to your computer. **Send that file back.** It is also saved in Drive as `streamlut/w3/pu_episode_bearings.json`."""

C_MAP = """# 1. Read the Week 3 streams and export each episode's bearings
from google.colab import drive
drive.mount('/content/drive')
import sys, json
from pathlib import Path
ROOT = Path('/content/drive/MyDrive/streamlut')
sys.path.insert(0, str(ROOT / 'code'))
from streamlut import pu
W3 = ROOT / 'w3'
PU_MAP = {}
for f in range(3):
    for split in ('val', 'test'):
        eps = pu.load_streams(W3 / f'pu_streams_fold{f}_{split}.npz')
        PU_MAP[f'{f}:{split}'] = [[pu.parse_rid(rid)[0] for rid, _, _ in e['sources']] for e in eps]
assert all(len(b) == 4 for v in PU_MAP.values() for b in v)
(W3 / 'pu_episode_bearings.json').write_text(json.dumps(PU_MAP))
print('episodes per fold and split:', {k: len(v) for k, v in PU_MAP.items()})
print('first test episode of fold 0:', PU_MAP['0:test'][0])"""

C_DOWNLOAD = """# 2. Download the file to this computer (send it back)
from google.colab import files
files.download(str(W3 / 'pu_episode_bearings.json'))"""


def cells():
    return [("markdown", MD_INTRO, ""), ("code", C_MAP, "colab"), ("code", C_DOWNLOAD, "colab")]


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper2_pu_episode_map.ipynb"
    out.write_text(json.dumps(to_ipynb(cells()), indent=1))
    print("wrote", out)
