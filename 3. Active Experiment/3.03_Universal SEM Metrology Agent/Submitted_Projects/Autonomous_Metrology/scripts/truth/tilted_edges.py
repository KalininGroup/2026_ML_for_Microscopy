"""Zoomed tilted views of the cladding window's horizontal walls (photonic seed 1). Sandbox only, nothing submitted.

    PYTHONPATH=src uv run python scripts/truth/tilted_edges.py <out dir> <tilt> <hfw_um> name:dx_um:offset_um ...

Flat autos at the window centre (world 250, -400), then tilt. Each target: dx = world x offset from the window centre;
offset = where the edge appears in the wide tilted view (um, + = down). The stage is moved by -offset/cos(tilt) so it lands
in the middle, then autoFocus/autoStig at the view.
"""
import json
import math
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, "scripts")
import os

from scout import retry_busy

from microscopy.instrument import connect
from microscopy.instrument.fixtures import AUTOS, save_u16

out, tilt, hfw = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
HV = float(os.environ.get("HV", "5000"))  # 2.5 kV: the oxide charges less
SROT = float(os.environ.get("SROT", "0"))  # pi/2: walls run down the image, so the row-to-row brightness ripple averages out
CB = os.environ.get("CB")  # "contrast,brightness": fixed instead of autoCB (autoCB pushed contrast to ~90 and amplified line noise)
out.mkdir(parents=True, exist_ok=True)
inst = retry_busy(connect, specimen="photonic", seed=1)
inst._call = partial(retry_busy, inst._call)
x0, y0 = 250.0, -400.0
try:
    inst.set(hv=HV, detector="etd")
    for a in AUTOS:
        inst.act(a)
    inst.set(srot=SROT, rot=0.0, tilt=tilt, mag=0.127 / (hfw * 1e-6), stageX=-x0 * 1e-6, stageY=-y0 * 1e-6)
    for spec in sys.argv[4:]:
        name, dx, off = spec.split(":"); dx, off = float(dx), float(off)
        inst.set(stageX=-(x0 + dx) * 1e-6, stageY=(-y0 - off / math.cos(tilt)) * 1e-6)
        for a in ("autoFocus", "autoStig") + (() if CB else ("autoCB",)):
            inst.act(a)
        if CB:
            inst.set(contrast=float(CB.split(",")[0]), brightness=float(CB.split(",")[1]))
        inst.wait(2 * float(inst.readouts()["frameTime"]) + 0.1)
        img, ro = inst.acquire()
        n = f"{name}_tilt{tilt:.2f}_{HV:.0f}V" + ("_srot90" if SROT else "")
        save_u16(out / f"{n}.png", img)
        with (out / "shots.jsonl").open("a") as f:
            f.write(json.dumps({"name": n, "dx_um": dx, "offset_um": off, "hfw_um": hfw, "readouts": ro, "controls": inst.controls()}, default=float) + "\n")
        print(n, "pixel nm", round(ro["pixel"] * 1e9, 2), "stage", ro["stage"], flush=True)
finally:
    print(f"{inst.ledger.requests} requests, touch alarms {inst.ledger.touch_alarms}")
    inst.s.close()
