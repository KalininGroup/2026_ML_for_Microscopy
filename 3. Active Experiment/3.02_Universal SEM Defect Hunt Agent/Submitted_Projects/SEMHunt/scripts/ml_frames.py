"""Save survey (mag 100) and lens-wide frames of the metalens for offline detector development."""
import sys, json, os
import numpy as np
sys.path.insert(0, "scripts")
from ml_common import msetup, scope, SCR
from lab import preview
from semhunt.pagesim.page import PageSim
from plab import PAGE
out = SCR + "/frames"; os.makedirs(out, exist_ok=True)
key = sys.argv[1]; lo, hi = map(int, sys.argv[2].split("-")); cfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
anc = "patch_etched" if key == "patch-etched" else "patch_unetched"
with PageSim(PAGE) as sim:
    for seed in range(lo, hi + 1):
        ch = msetup(sim, key, seed, anchors=("lens", "test_lattice", anc), **cfg)
        P = ch["points"]; tp = ch["truth"]["params"]
        sc = scope(sim, ch)
        sc.prepare(0, 0, 100, y=0.3, detector="etd", spot=5, dwell=3e-6, hv=sc.quiet_hv(100, 5, 3e-6), contrast=25, brightness=0)
        f = sc.grab()
        R = tp["lens_r"] * 1e6; lx, _, lz = P["lens"]
        mag = 127000 / (2.15 * R * 4 / 3)
        sc.goto(lx, lz, mag=mag, dwell=1e-5, hv=sc.quiet_hv(mag, 5, 1e-5))
        g = sc.grab()
        np.savez_compressed(f"{out}/{key}_{seed}.npz", s=f.img.astype(np.uint16), s_meta=[f.sx, f.sy, f.pix], l=g.img.astype(np.uint16), l_meta=[g.sx, g.sy, g.pix],
                            truth=json.dumps({"points": P, "params": tp}))
        preview(g.img, f"{out}/{key}_{seed}_lens.png", size=(512, 384))
        print(seed, P[anc], tp["patch_size"], R, round(mag), flush=True)
