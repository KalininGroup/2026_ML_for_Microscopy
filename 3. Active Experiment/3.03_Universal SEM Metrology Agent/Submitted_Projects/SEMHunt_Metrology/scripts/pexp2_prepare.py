"""Local page: does prepare() align the column, and where exactly does a known point land in the frame?"""
import sys, json, os
import numpy as np
from plab import PAGE, setup
from lab import preview
from semhunt.pagesim.page import PageSim
from semhunt.instrument import Limits, Tracked
from semhunt.trace import Trace
from semhunt.scope import Scope
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
with PageSim(PAGE) as sim:
    for seed in (3, 4, 5):
        ch = setup(sim, "particle-find", seed, specimen="asic", size=5.0)
        t = Tracked(sim, Limits.from_challenge(ch), Trace(None), timing="simulated")
        sc = Scope(t)
        d = ch["truth"]["defects"][0]["at"]
        info = sc.prepare(d[0] + 7.0, d[2] - 4.0, 3000, y=d[1])
        f = sc.grab("check")
        m = sim.metrics()
        print(seed, "hidden", {k: np.round(v, 4).tolist() for k, v in ch["hidden"].items() if k != "gunAligned"})
        print("   found G0", np.round(info["G0"], 4), "GS", np.round(info["GS"], 4), "P", np.round(info["P"], 4), "SC", np.round(info["SC"], 4), "flip", info["flipped"])
        print("   residual", m["residual"], "writes", t.usage.actions, "defect", m["defects"][0])
        # bright particle centroid
        img = f.img; thr = np.percentile(img, 99.5); ys, xs = np.nonzero(img > (np.median(img) + thr) / 2)
        u, v = xs.mean(), ys.mean(); x, z = f.xz(u, v)
        print("   centroid px", round(u, 2), round(v, 2), "-> xz", round(float(x), 3), round(float(z), 3), "truth", round(d[0], 3), round(d[2], 3), "pix", f.pix)
        preview(img, f"{out}/prep_{seed}.png")
