"""Local page: Scope.stigmate() end to end; the residual astigmatism comes from the page's ground truth."""
import sys, json
import numpy as np
from plab import PAGE, setup
from semhunt.pagesim.page import PageSim
from semhunt.instrument import Limits, Tracked
from semhunt.trace import Trace
from semhunt.scope import Scope
from semhunt import physics as ph
task, spec, x, z, y, mag = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
kw = json.loads(sys.argv[7]) if len(sys.argv) > 7 else {}
h = kw.pop("h", 0.3); two = kw.pop("two", None); seeds = kw.pop("seeds", 6)
res_all = []
with PageSim(PAGE) as sim:
    for seed in range(1, seeds + 1):
        ch = setup(sim, task, seed, specimen=spec)
        t = Tracked(sim, Limits.from_challenge(ch), Trace(None), timing="simulated")
        sc = Scope(t, ph.INSULATION[spec])
        k2 = dict(spot=5, dwell=3e-6); k2.update(kw)
        k2.setdefault("hv", sc.quiet_hv(mag, k2["spot"], k2["dwell"]))
        sc.prepare(x, z, mag, y=y, **k2)
        r = sc.stigmate(h=h)
        m1 = sim.metrics()["residual"]["astig"]
        line = f"seed {seed} |A0| {np.hypot(*ch['hidden']['A0']):.3f} after pass 1: {m1:.4f} (modes {r.get('modes')}, c {r['c_px']:.2f})"
        if two:
            sc.goto(mag=two["mag"], hv=sc.quiet_hv(two["mag"]))
            r2 = sc.stigmate(h=two.get("h", 0.1))
            m2 = sim.metrics()["residual"]["astig"]; line += f" pass 2: {m2:.4f} (modes {r2.get('modes')}, c {r2['c_px']:.2f})"
            res_all.append(m2)
        else:
            res_all.append(m1)
        print(line, "| sim s", round(t.usage.sim_s, 1), "actions", t.usage.actions, "charging", sim.readouts().get("charging"), flush=True)
print("median", np.median(res_all), "max", np.max(res_all))
