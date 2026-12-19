"""Take tilted sandbox views of the photonic cladding window (seed 1) for the height ratio. Sandbox only, nothing submitted.

    PYTHONPATH=src uv run python scripts/truth/tilted_views.py <out dir> <name> <x_um> <y_um> <hfw_um> <tilt_rad> [hv]

World coordinates as in our scouting (stage = -world). Autos run flat at the spot, then the stage is tilted and focus redone.
"""
import json
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, "scripts")
from scout import retry_busy

from microscopy.instrument import connect
from microscopy.instrument.fixtures import AUTOS, save_u16

out, name, x, y, hfw, tilt = Path(sys.argv[1]), sys.argv[2], *map(float, sys.argv[3:7])
hv = float(sys.argv[7]) if len(sys.argv) > 7 else 5000
out.mkdir(parents=True, exist_ok=True)
inst = retry_busy(connect, specimen="photonic", seed=1)
inst._call = partial(retry_busy, inst._call)
try:
    inst.set(hv=hv, detector="etd")
    for a in AUTOS:
        inst.act(a)
    inst.set(srot=0.0, rot=0.0, tilt=0.0, mag=0.127 / (hfw * 1e-6), stageX=-x * 1e-6, stageY=-y * 1e-6)
    for t in (0.0, tilt):
        inst.set(tilt=t)
        for a in ("autoFocus", "autoStig", "autoCB"):
            inst.act(a)
        inst.wait(2 * float(inst.readouts()["frameTime"]) + 0.1)
        img, ro = inst.acquire()
        n = f"{name}_tilt{t:.2f}"
        save_u16(out / f"{n}.png", img)
        with (out / "shots.jsonl").open("a") as f:
            f.write(json.dumps({"name": n, "x_um": x, "y_um": y, "hfw_um": hfw, "readouts": ro, "controls": inst.controls()}, default=float) + "\n")
        print(n, "pixel nm", round(ro["pixel"] * 1e9, 2), "stage", ro["stage"], flush=True)
finally:
    print(f"{inst.ledger.requests} requests, touch alarms {inst.ledger.touch_alarms}")
    inst.s.close()
