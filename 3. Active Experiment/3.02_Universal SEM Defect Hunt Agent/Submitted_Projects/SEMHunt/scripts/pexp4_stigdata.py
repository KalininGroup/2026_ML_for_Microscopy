"""Local page: collect frames at three stigmator settings over several scenes and seeds (ground truth saved)."""
import sys, json, os
import numpy as np
from plab import PAGE, setup
from semhunt.pagesim.page import PageSim
from semhunt.instrument import Limits, Tracked
from semhunt.trace import Trace
from semhunt.scope import Scope
from semhunt import physics as ph
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
h = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
SPOT = float(sys.argv[3]) if len(sys.argv) > 3 else 5
SCENES = [("track-crack", "asic", 468, -50, 4.8, 1000), ("track-short", "asic", 420, -235, 3.0, 1000),
          ("pad-crack", "soimems", -520, 50, 0.0, 600), ("gap-particle", "soimems", 0, 0, 0.0, 1000),
          ("cone-angle", "metalens", 250, 0, 0.6, 1000), ("particle-find", "photonic", None, None, None, 1500)]
with PageSim(PAGE) as sim:
    for task, spec, x, z, y, mag in SCENES:
        for seed in (1, 2, 3, 4):
            ch = setup(sim, task, seed, specimen=spec)
            if x is None:
                d = ch["truth"]["defects"][0]["at"]; x_, z_, y_ = d[0], d[2], d[1]
            else:
                x_, z_, y_ = x, z, y
            t = Tracked(sim, Limits.from_challenge(ch), Trace(None), timing="simulated")
            hv = ph.charge_free_hv(ph.INSULATION[spec], SPOT, 3e-6, mag); sc = Scope(t); sc.prepare(x_, z_, mag, y=y_, spot=SPOT, dwell=3e-6, hv=hv)
            fr = []
            for s in ((0, 0), (h, 0), (0, h)):
                t.set(stigX=float(s[0]), stigY=float(s[1])); fr.append(sc.grab("s").img)
            c = t.controls
            alpha = ph.alpha_rad(float(c["spot"]), float(c["wd"])); pix = ph.DISPLAY_W_M / mag / 1024 * 1e6
            np.savez_compressed(f"{out}/{task}_{seed}.npz", f=np.stack(fr).astype(np.float32), A0=ch["hidden"]["A0"], h=h, alpha=alpha, pix=pix,
                                probe=ph.probe_m(float(c["spot"]), float(c["wd"]), float(c["hv"])) * 1e6, wd=c["wd"], focus=c["focus"], hv=hv)
            print(task, seed, "saved", flush=True)
