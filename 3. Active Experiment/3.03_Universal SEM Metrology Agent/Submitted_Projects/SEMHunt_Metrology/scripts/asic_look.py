"""Local page: frames of the asic window with an ideal column, for designing the track detectors.

usage: asic_look.py SEED '[{"tag":..,"x":..,"z":..,"mag":..,"y":4.85, ...controls}]' ['{cfg}']
"""
import sys, json, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from plab import PAGE, setup, frame
from lab import preview
from semhunt.pagesim.page import PageSim
from semhunt import physics as ph

OUT = "scratch/asic/look"
os.makedirs(OUT, exist_ok=True)
seed = int(sys.argv[1])
views = json.loads(sys.argv[2])
cfg = dict(flaws=["track_short", "particle"], dust=1.0)
cfg.update(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})
key = cfg.pop("key", "track-crack")
with PageSim(PAGE) as sim:
    ch = setup(sim, key, seed, hidden={"A0": [0, 0], "P0": [0, 0], "SC0": [0, 0], "G0": [0, 0], "GS0": [0, 0]}, start=False, **cfg)
    m = sim.metrics()
    print(json.dumps({k: v for k, v in m["truth"].items() if k[:2] in ("cr", "sh", "m3", "m4")}))
    print(json.dumps(m["defects"]))
    for v in views:
        v = dict(v)
        tag, x, z, mag, y = v.pop("tag"), v.pop("x"), v.pop("z"), v.pop("mag"), v.pop("y", 4.85)
        c = dict(tilt=0.0, rot=0.0, srot=0.0, detector="bse", spot=3, dwell=3e-6, contrast=22, brightness=-4, wd=0.010)
        c.update(v)
        if "hv" not in c:
            c["hv"] = ph.charge_free_hv(0.5, c["spot"], c["dwell"], mag)
        c.update(stageX=-x * 1e-6, stageY=-z * 1e-6, mag=mag, focus=c["wd"] - (82 + y) * 1e-6)
        sim.set(**c)
        img = frame(sim); img = frame(sim)
        ro = sim.readouts()
        print(tag, {k: c[k] for k in ("detector", "hv", "spot", "dwell", "contrast", "brightness")}, "p1/p50/p99", np.percentile(img, [1, 50, 99]).round(0),
              "charging", ro.get("charging"), "pix", ro.get("pixel"))
        np.save(f"{OUT}/s{seed}_{tag}.npy", img)
        preview(img, f"{OUT}/s{seed}_{tag}.png")
