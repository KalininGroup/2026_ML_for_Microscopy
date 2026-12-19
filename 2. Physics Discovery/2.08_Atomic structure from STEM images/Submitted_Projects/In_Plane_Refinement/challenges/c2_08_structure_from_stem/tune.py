"""How to weigh image misfit against chemistry: choose on the first 175 validation crystals, look at the other 175. And what an oracle would pick."""
import json, itertools, sys, numpy as np
from solve import ROOT
D = json.load(open(ROOT / f"outputs/2.08/solve_val{sys.argv[1] if len(sys.argv) > 1 else str()}.json")); Q = []
for i, p, e, t, s in D:
    c = [] if p is None else [dict({k: v for k, v in p.items() if k != "others"}, score=s)] + p["others"]
    Q.append(c)
val = lambda q: 1.5 if q["score"]["rmsA"] is None else q["score"]["rmsA"]
def run(S, w):
    r = [val(min(c, key=lambda q: q["chi"] * 1 + w[0] * q["chem"] + w[1] * q["area"] + w[2] * q["moved"] + w[3] * (len(q["el"])))) if c else 1.5 for c in S]; return np.array(r)
show = lambda r: "mean(capped 1.5) %.3f matched %.3f within .1 A %.3f median %.3f" % (r.mean(), (r < 1.5).mean(), (r < .1).mean(), np.median(r))
for nm, S in (("first", Q[:175]), ("second", Q[175:])):
    print(nm, "now", show(run(S, (.02, .15, .5, 0)))); print(nm, "oracle among kept", show(np.array([min(map(val, c)) if c else 1.5 for c in S])))
G = list(itertools.product((.0, .02, .05, .1, .2, .4), (0, .15, .5, 1.5), (0, .2, .5, 1, 2), (0, .02, .05)))
b = min(G, key=lambda w: run(Q[:175], w).mean()); print("best on first", b, show(run(Q[:175], b)), "| second", show(run(Q[175:], b)))
print("chi floor percentiles", np.percentile([min(q["chi"] for q in c) for c in Q if c], [0, 10, 25, 50, 75, 90]).round(2))
print("rmsA by species", {k: round(float(np.mean(v)), 3) for k, v in {m: [val(c[0]) for c in Q if c and len(c[0]["el"]) == m] for m in (2, 3, 4, 5, 6, 7, 8, 10, 12)}.items() if v})
