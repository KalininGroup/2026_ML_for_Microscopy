"""Hand-label a target in a recorded fixture: writes labels.json (locate truth, optionally measure truth).

    uv run python scripts/label.py fixtures/asic/1 um-asic-m4-width                 # click the target on the stage map
    uv run python scripts/label.py fixtures/asic/1 um-asic-pad --value 7.5e-5      # also record a measured truth value
    uv run python scripts/label.py fixtures/asic/1 um-asic-pad --xy 1.2e-4 -3e-4   # no GUI: stage x y directly

Zoom with the matplotlib toolbar, then press any key to switch to clicking. Two people labelling the same
target and agreeing to within a few px is a good truth check. Values: measure at high mag in the sandbox
with several methods and record the consensus with --value (note how in --note).
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

import numpy as np

from microscopy import challenges
from microscopy.imaging import view8
from microscopy.instrument.fixtures import load_u16


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("fixture", type=Path)
    p.add_argument("challenge", choices=challenges.challenge_ids())
    p.add_argument("--layer", default="L0")
    p.add_argument("--value", type=float, help="truth value in SI (or ratio)")
    p.add_argument("--xy", nargs=2, type=float, help="stage x y [m] instead of clicking")
    p.add_argument("--note", default="")
    a = p.parse_args(argv)

    meta = json.loads((a.fixture / "meta.json").read_text())
    if a.xy:
        x, y = a.xy
    else:
        import matplotlib.pyplot as plt

        lay = next(lay for lay in meta["layers"] if Path(lay["file"]).stem == a.layer)
        img = load_u16(a.fixture / lay["file"])
        pix, (cx, cy) = float(lay["pixel_m"]), lay["center"]
        plt.imshow(view8(img), cmap="gray")
        plt.title(f"{a.challenge}: {challenges.spec(a.challenge).feature}\nzoom, then press a key and click the target")
        plt.waitforbuttonpress()
        (col, row), = plt.ginput(1, timeout=0)
        plt.close()
        wx = cx + (col - (img.shape[1] - 1) / 2) * pix
        wy = cy + (row - (img.shape[0] - 1) / 2) * pix
        x, y = -wx, -wy  # stage that centres world point w (scene.world_to_stage)
    path = a.fixture / "labels.json"
    labels = json.loads(path.read_text()) if path.exists() else {"targets": {}}
    entry = {"x": float(x), "y": float(y), "by": getpass.getuser(), "note": a.note}
    if a.value is not None and np.isfinite(a.value):
        entry["value"] = a.value
    labels["targets"][a.challenge] = entry
    path.write_text(json.dumps(labels, indent=1))
    print(f"{path}: {a.challenge} -> {entry}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
