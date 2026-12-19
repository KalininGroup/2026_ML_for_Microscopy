"""Cone angle: what the renderer encodes. Lattice frames at a few nm per pixel, A0 = 0, for several cone angles;
saves frames and the folded unit cell (all pillars of a frame averaged)."""
import sys, json, os, math
import numpy as np
sys.path.insert(0, "scripts")
from ml_common import msetup, scope, SCR
from lab import preview
from semhunt.pagesim.page import PageSim
from plab import PAGE
out = SCR + "/cone"; os.makedirs(out, exist_ok=True)
cones = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [2, 4, 7, 10, 15]
pitch, fill = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0.5, 0.5)
pixs = json.loads(sys.argv[4]) if len(sys.argv) > 4 else [0.004]
dets = json.loads(sys.argv[5]) if len(sys.argv) > 5 else ["etd", "inlens"]
hv = float(sys.argv[6]) if len(sys.argv) > 6 else 1000.0
with PageSim(PAGE) as sim:
    for cone in cones:
        ch = msetup(sim, "cone-angle", 1, anchors=("lens", "test_lattice"), opts={"cone_deg": cone, "test_pitch": pitch, "test_fill": fill},
                    hidden={"A0": [0, 0]})
        P = ch["points"]; tp = ch["truth"]["params"]
        lx, _, lz = P["test_lattice"]
        sc = scope(sim, ch)
        for pix in pixs:
            mag = 0.127 / (1024 * pix * 1e-6)
            for det in dets:
                sc.prepare(lx, lz, mag, y=0.3, detector=det, spot=1, dwell=3e-6, hv=hv, contrast=25, brightness=0, wd=0.005)
                f = sc.grab()
                tag = f"c{cone}_p{pitch}_f{fill}_x{pix*1000:.0f}nm_{det}_{hv/1000:.0f}kV"
                np.save(f"{out}/{tag}.npy", f.img)
                preview(f.img, f"{out}/{tag}.png")
                print(tag, "pix", round(f.pix, 5), "cone", round(math.degrees(tp["cone_angle"]), 2), "pct", np.percentile(f.img, [1, 50, 99]).round(0),
                      f.meta["charging"], f.meta["stageMeta"], "lattice", [round(v, 2) for v in P["test_lattice"]], "frame center", f.center, flush=True)
