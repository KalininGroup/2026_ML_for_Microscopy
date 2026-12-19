"""Local page: prepare() under hidden misalignments larger than the page's defaults, and odd start states."""
import sys, math, random
import numpy as np
from plab import PAGE, setup, pol
from semhunt.pagesim.page import PageSim
from semhunt.instrument import Limits, Tracked
from semhunt.trace import Trace
from semhunt.scope import Scope
worst = []
with PageSim(PAGE) as sim:
    for seed in range(1, 25):
        rng = random.Random(seed)
        hid = {"P0": pol(rng, 0.0, 0.95), "SC0": pol(rng, 0.0, 0.95), "G0": pol(rng, 0.0, 0.7), "GS0": pol(rng, 0.0, 0.7), "A0": pol(rng, 0, 0.7)}
        ch = setup(sim, "particle-find", seed, hidden=hid)
        # a start that already has alignment controls off zero, as a server start might
        st = {k: rng.uniform(-0.3, 0.3) for k in ("gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY", "stigX", "stigY")}
        sim.js("(v) => semApi.set(v)", st); sim.wait(0.3)
        t = Tracked(sim, Limits.from_challenge(ch), Trace(None), timing="simulated")
        sc = Scope(t)
        d = ch["truth"]["defects"][0]["at"]
        try:
            info = sc.prepare(d[0], d[2], 2000, y=d[1])
            sim.wait(0.2); m = sim.metrics()["residual"]
            c = sim.get() if hasattr(sim, "get") else {}
            row = (seed, m["gunT"], m["aperture"], m["stigCentre"], info["flipped"])
            print("seed %2d gunT %.4f aperture %.4f stigCentre %.4f flipped %s" % row, "T0 %.2e" % info["T0"], flush=True)
            worst.append(row)
        except Exception as e:
            print("seed", seed, "FAILED", type(e).__name__, e, flush=True)
w = np.array([r[1:4] for r in worst], float)
print("min gunT %.4f max aperture %.4f max stigCentre %.4f n %d" % (w[:, 0].min(), w[:, 1].max(), w[:, 2].max(), len(w)))
