"""Local page: overview frames of each specimen, ideal alignment, to see what the detectors show."""
import sys, json
import numpy as np
from plab import PAGE, setup, frame
from lab import preview
from semhunt.pagesim.page import PageSim
out = sys.argv[1]
import os; os.makedirs(out, exist_ok=True)
with PageSim(PAGE) as sim:
    print("page", sim.version, sim.gpu)
    for key, specimen in [("pad-crack", "soimems"), ("track-crack", "asic"), ("patch-etched", "metalens"), ("particle-find", "photonic")]:
        ch = setup(sim, key, 7, specimen=specimen, hidden={"A0": [0, 0], "P0": [0, 0], "SC0": [0, 0], "G0": [0, 0], "GS0": [0, 0]}, start=False)
        print(key, specimen, json.dumps(ch["truth"])[:900])
        for det in ("bse", "etd"):
            sim.set(stageX=0.0, stageY=0.0, tilt=0.0, rot=0.0, srot=0.0, mag=100, detector=det, hv=10000, spot=5, dwell=3e-6, contrast=30, brightness=0, wd=0.010, focus=0.010 - 85e-6)
            img = frame(sim); img = frame(sim)
            print("  ", det, "p1/p50/p99", np.percentile(img, [1, 50, 99]).round(0), "state focus", sim.get()["focus"])
            preview(img, f"{out}/{specimen}_{det}_m100.png")
