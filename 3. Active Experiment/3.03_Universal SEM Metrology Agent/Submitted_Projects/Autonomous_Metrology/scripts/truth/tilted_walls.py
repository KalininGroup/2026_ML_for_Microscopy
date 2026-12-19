"""Zoomed tilted views of the cladding window's horizontal walls (photonic seed 1), centred automatically. Sandbox only.

    ROT=0|3.14159 HFW=8 PYTHONPATH=src uv run python scripts/truth/tilted_walls.py <out dir> <tilt> name:world_x_um:world_y_um ...

Tilt is limited to 0..0.785 rad, so walls facing -y are seen by turning the stage half a turn (ROT=pi) instead.

Scan rotated 90 deg (walls run down the image; a fine stripe texture parallel to them is averaged out later).
For each wall: 40 um view at the predicted spot, find the strongest edge nearest the middle, move the stage so it is centred
(image x offset u -> stageY += u / cos(tilt)), then an 8 um view (7.8 nm/px) with autoFocus/autoStig, fixed contrast.
"""
import json
import math
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, "scripts")
from scout import retry_busy

from microscopy.instrument import connect
from microscopy.instrument.fixtures import AUTOS, save_u16

out, tilt = Path(sys.argv[1]), float(sys.argv[2])
HV, CB, SROT = float(os.environ.get("HV", "2500")), os.environ.get("CB", "37,12"), math.pi / 2
ROT, HFW = float(os.environ.get("ROT", "0")), float(os.environ.get("HFW", "8"))
out.mkdir(parents=True, exist_ok=True)
inst = retry_busy(connect, specimen="photonic", seed=1)
inst._call = partial(retry_busy, inst._call)
xc, yc = 250.0, -400.0

def shoot(hfw):
    inst.set(mag=0.127 / (hfw * 1e-6))
    for a in ("autoFocus", "autoStig"):
        inst.act(a)
    inst.set(contrast=float(CB.split(",")[0]), brightness=float(CB.split(",")[1]))
    inst.wait(2 * float(inst.readouts()["frameTime"]) + 0.1)
    return inst.acquire()

try:
    inst.set(hv=HV, detector="etd")
    for a in AUTOS:
        inst.act(a)
    inst.set(srot=SROT, rot=ROT, tilt=tilt, stageX=-xc * 1e-6, stageY=-yc * 1e-6)
    for spec in sys.argv[3:]:
        name, wx, wy = spec.split(":"); wx, wy = float(wx), float(wy)
        sy = -wy  # stage that centres the wall when flat; the 40 um search view finds where it went under tilt
        inst.set(stageX=-wx * 1e-6, stageY=sy * 1e-6)
        img, ro = shoot(40)
        p = gaussian_filter1d(np.median(img[120:].astype(float), 0), 3)
        g = np.abs(np.gradient(p)); g[:40] = g[-40:] = 0
        u = (int(np.argmax(g * np.exp(-((np.arange(1024) - 512) / 300) ** 2))) - 511.5) * ro["pixel"] * 1e6
        img40 = img
        sy += u / math.cos(tilt) * (1 if abs(ROT) < 1 else -1)
        inst.set(stageY=sy * 1e-6)
        img, ro = shoot(HFW)
        n = f"{name}_tilt{tilt:.2f}_rot{ROT:.0f}_hfw{HFW:g}"
        save_u16(out / f"{n}_search40.png", img40)
        save_u16(out / f"{n}.png", img)
        with (out / "walls.jsonl").open("a") as f:
            f.write(json.dumps({"name": n, "world_x": wx, "world_y": wy, "found_um": u, "readouts": ro, "controls": inst.controls()}, default=float) + "\n")
        print(n, f"edge was {u:+.1f} um from the middle of the 40 um view; pixel {ro['pixel'] * 1e9:.2f} nm; charging {ro['charging']}", flush=True)
finally:
    print(f"{inst.ledger.requests} requests, touch alarms {inst.ledger.touch_alarms}")
    inst.s.close()
