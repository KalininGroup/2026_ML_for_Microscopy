"""Experiment: answer errors with the stigmator center set exactly (page truth -SC0) after prepare, against as-is.
usage: asic_sctest.py TASK A-B [exact|asis]"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from plab import PAGE
from semhunt.pagesim.page import PageSim
from semhunt.harness import local_run
from semhunt import scope as S
task, rng_, mode = sys.argv[1], sys.argv[2], sys.argv[3]
lo, _, hi = rng_.partition("-")
cfg = {"dust": 1.0, "astig": [0.2, 0.7], "flaws": ["particle"], "size": 0.3 if task == "track-crack" else 1.2}
orig = S.Scope.prepare
with PageSim(PAGE) as sim:
    def prepare(self, *a, **k):
        info = orig(self, *a, **k)
        if mode == "exact":          # re-center the stigmators from read-outs at mag 100000 (meter step 0.1 px = 0.00017)
            t = self.t; c = t.controls; mag0 = float(c["mag"])
            s0 = np.array([float(c.get("scX", 0)), float(c.get("scY", 0))]); a = 0.05; ds = []
            for dd in ((0, 0), (a, 0), (0, a)):
                t.set(why="test", mag=100000.0, scX=float(s0[0] + dd[0]), scY=float(s0[1] + dd[1]))
                ro = t.wait(S.PANEL_WAIT_S, why="test")["readouts"]
                ds.append(S._meter(ro, "scMeta") * float(ro["pixel"]) * 1e6 / S.SC_K)
            e = np.array(S._trilat(ds[0], ds[1], ds[2], a))
            t.set(why="test: stigmator center refined", mag=mag0, scX=float(s0[0] - e[0]), scY=float(s0[1] - e[1]))
            self.info["sc_refine"] = e.tolist()
            print("   residual stigmator center after prepare", np.round(e, 4), flush=True)
        return info
    S.Scope.prepare = prepare
    d = []
    for seed in range(int(lo), int(hi or lo) + 1):
        r = local_run(sim, task, seed, **cfg)
        m = sim.metrics(); tx, _, tz = m["defects"][0]["at"]
        a = r.get("answer") or {}
        if "x" not in a:
            print(seed, "no answer", r.get("reason")); continue
        dx, dz = a["x"] - tx, a["z"] - tz; d.append((dx, dz))
        print(f"seed {seed} {r.get('reason')} dx {dx:+.4f} dz {dz:+.4f}", flush=True)
d = np.array(d); e = np.hypot(d[:, 0], d[:, 1])
print(f"{mode}: sd dx {d[:, 0].std():.4f} sd dz {d[:, 1].std():.4f} median {np.median(e):.4f} p90 {np.percentile(e, 90):.4f} max {e.max():.4f}")
