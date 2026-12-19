"""Stigmation on the test lattice: residual |A0 + stig| after one or two passes (ground truth from the page)."""
import sys, json, os, math
import numpy as np
sys.path.insert(0, "scripts")
from ml_common import msetup, scope, SCR
from semhunt.pagesim.page import PageSim
from plab import PAGE
kw = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
passes = kw.get("passes", [[0.02, 0.3], [0.005, 0.08]])     # (pixel um, h)
wd = kw.get("wd", 0.02); seeds = kw.get("seeds", [1, 2, 3, 4, 5, 6]); spot = kw.get("spot", 1); dwell = kw.get("dwell", 3e-6)
opts = kw.get("opts", {})
res = []
with PageSim(PAGE) as sim:
    for seed in seeds:
        ch = msetup(sim, "cone-angle", seed, anchors=("lens", "test_lattice"), astig=(0.2, 0.7), opts=opts, dust=1.0)
        lx, _, lz = ch["points"]["test_lattice"]
        tp = ch["truth"]["params"]
        sc = scope(sim, ch)
        line = f"seed {seed} pitch {tp['lattice_period']*1e6:.2f} d {tp['pillar_diameter']*1e6:.3f} |A0| {np.hypot(*ch['hidden']['A0']):.3f}"
        for i, (pix, h) in enumerate(passes):
            mag = 0.127 / (1024 * pix * 1e-6)
            if i == 0:
                sc.prepare(lx, lz, mag, y=0.3, detector=kw.get("det", "inlens"), spot=spot, dwell=dwell, hv=sc.quiet_hv(mag, spot, dwell), contrast=25, brightness=0, wd=wd)
            else:
                sc.goto(mag=mag, hv=sc.quiet_hv(mag, spot, dwell))
            r = sc.stigmate(h=h)
            m = sim.metrics()["residual"]["astig"]
            line += f" | pass {i+1} pix {pix*1000:.0f}nm: {m:.4f} (modes {r.get('modes')}, c_px {r['c_px']:.1f})"
            res.append((i, m))
        print(line, "| charging", sim.readouts().get("charging"), "hv", sc.t.controls["hv"], flush=True)
for i in range(len(passes)):
    v = [m for j, m in res if j == i]
    print(f"pass {i+1}: median {np.median(v):.4f} max {np.max(v):.4f}")
