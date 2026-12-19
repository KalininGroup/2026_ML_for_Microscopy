"""Patch close-ups: etched and unetched, ETD/BSE/in-lens at a magnification where the patch fills half the field."""
import sys, json, os
import numpy as np
sys.path.insert(0, "scripts")
from ml_common import msetup, scope, SCR
from lab import preview
from semhunt.pagesim.page import PageSim
from plab import PAGE
out = SCR + "/look"; os.makedirs(out, exist_ok=True)
with PageSim(PAGE) as sim:
    for key, seed in (("patch-etched", 5), ("patch-unetched", 5)):
        ch = msetup(sim, key, seed, flaws=["cone"], dust=1.0, anchors=("lens", "test_lattice", "patch_etched" if key == "patch-etched" else "patch_unetched"))
        P = ch["points"]; tp = ch["truth"]["params"]
        print(key, seed, P, tp["patch_size"], tp["lens_r"])
        px, _, pz = P["patch_etched" if key == "patch-etched" else "patch_unetched"]
        sc = scope(sim, ch)
        sc.prepare(0, 0, 100, y=0.0, detector="etd", spot=5, dwell=3e-6, hv=sc.quiet_hv(100, 5, 3e-6), contrast=25, brightness=0)
        f = sc.grab(); preview(f.img, f"{out}/{key}_{seed}_etd_m100.png")
        mag = 127000 / (tp["patch_size"] * 1e6 / 0.55)
        for det in ("etd", "bse", "inlens"):
            sc.goto(px, pz, mag=mag, y=0.0, detector=det, dwell=1e-5, hv=sc.quiet_hv(mag, 5, 1e-5))
            f = sc.grab()
            np.save(f"{out}/{key}_{seed}_{det}_patch.npy", f.img)
            preview(f.img, f"{out}/{key}_{seed}_{det}_patch.png")
            print(det, mag, f.pix, np.percentile(f.img, [1, 50, 99]).round(0), f.meta["hv"], f.meta["stageMeta"])
