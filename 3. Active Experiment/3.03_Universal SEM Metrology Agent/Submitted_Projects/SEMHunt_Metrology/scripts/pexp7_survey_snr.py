"""Local page: how visible is the ball in a survey frame, by detector and settings (charge-free voltage each time)?"""
import sys, os
import numpy as np
from scipy import ndimage as ndi
from plab import PAGE, setup
from lab import preview
from semhunt.pagesim.page import PageSim
from semhunt.instrument import Limits, Tracked
from semhunt.trace import Trace
from semhunt.scope import Scope
from semhunt import physics as ph, vision as vi
out = "scratch/snr"; os.makedirs(out, exist_ok=True)
dpart = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
with PageSim(PAGE) as sim:
    for spec, seed in (("metalens", 2), ("soimems", 4), ("asic", 1), ("photonic", 3)):
        ch = setup(sim, "particle-find", seed, specimen=spec, dust=1.0, opts={"particle_d": dpart})
        d = ch["truth"]["defects"][0]["at"]
        t = Tracked(sim, Limits.from_challenge(ch), Trace(None), timing="simulated")
        sc = Scope(t, 1.0)
        first = True
        for det in ("bse", "etd", "inlens"):
            for spot, dwell in ((5, 3e-6), (5, 1e-5), (7, 1e-5), (3, 1e-5)):
                hv = sc.quiet_hv(100, spot, dwell)
                if first:
                    sc.prepare(0, 280, 100, y=8, detector=det, spot=spot, dwell=dwell, hv=hv); first = False
                else:
                    sc.goto(0, 280, mag=100, y=8, detector=det, spot=spot, dwell=dwell, hv=hv)
                f = sc.grab("s")
                u, v = f.uv(d[0], d[2]); u, v = int(round(float(u))), int(round(float(v)))
                r = max(1, int(round(0.5 * dpart / f.pix)))
                yy, xx = np.mgrid[-12:13, -12:13]; w = f.img[v - 12:v + 13, u - 12:u + 13]; dd = np.hypot(xx, yy)
                core = w[dd <= r].mean(); ring = w[(dd > 2 * r + 2) & (dd < 12)]
                med, sig = vi.robust_stats(f.img)
                sp = vi.isolated_spots(f.img, max(0.5 * dpart / f.pix, 1.2))
                rank = next((i for i, b in enumerate(sp) if np.hypot(b["u"] - u, b["v"] - v) < 4), None)
                print(f"{spec:9s} {det:6s} spot {spot} dwell {dwell:.0e} hv {hv:.0f}: ball-ring {core - ring.mean():8.0f} sigma {sig:7.0f} snr/px {(core - ring.mean()) / sig:5.2f} rank {rank} top score {sp[0]['score'] if sp else None:.1f} ball score {sp[rank]['score'] if rank is not None else float('nan'):.1f} p1/p99 {np.percentile(f.img, 1):.0f} {np.percentile(f.img, 99):.0f}", flush=True)
                if spot == 5 and dwell == 1e-5:
                    preview(f.img, f"{out}/{spec}_{det}.png")
