"""How far simple ways of using the references go, in heights only (validation). python look_heights.py"""
import pickle, sys, numpy as np
from solve import ROOT, zr, group
def same(o):
    """Groups of atoms of one element that overlap in the projection: their heights can be exchanged."""
    n = len(o["el"]); g = []; left = set(range(n))
    while left:
        i = min(left); f = o["xy"] - o["xy"][i]; f -= f.round(); r = np.hypot(*(f @ o["L"]).T); k = [j for j in left if o["el"][j] == o["el"][i] and r[j] < .35]; left -= set(k); g.append(k)
    return g
def canon(h, g):
    h = np.array(h, float)
    for k in g: h[k] = np.sort(h[k])
    return h
def near(h, t, g): a, b = canon(h, g), canon(-np.asarray(h), g); return a if ((a - t) ** 2).sum() <= ((b - t) ** 2).sum() else b
rms = lambda a: np.sqrt((a ** 2).mean())
if __name__ == "__main__":
    O = pickle.load(open(ROOT / f"outputs/2.08/transfer_{sys.argv[1] if len(sys.argv) > 1 else 'val'}.pkl", "rb"))
    S = {k: [] for k in ("first", "mean5", "vote", "oracle", "flat")}
    for o in O:
        if o["truth"] is None or not o["refs"]: continue
        g = same(o); t = canon(o["truth"], g); H = [(r["h"] * r["scale"], r["chem"], r["dev"]) for r in o["refs"]]; e = [rms(near(h, t, g) - t) for h, *_ in H]
        S["first"].append(e[0]); S["oracle"].append(min(e)); S["flat"].append(rms(t))
        S["mean5"].append(rms(near(np.mean([near(h, canon(H[0][0], g), g) for h, *_ in H[:5]], 0), t, g) - t))
        w = np.array([np.exp(-c / .5 - (d / .1)) for _, c, d in H]); D = np.array([[rms(near(a[0], canon(b[0], g), g) - canon(b[0], g)) for a in H] for b in H]); v = (w[None] * np.exp(-(D / .3) ** 2)).sum(1); b = v.argmax(); c = canon(H[b][0], g)
        k = w * np.exp(-(D[b] / .3) ** 2); S["vote"].append(rms(near((k[:, None] * [near(a[0], c, g) for a in H]).sum(0) / k.sum(), t, g) - t))
    for k, v in S.items(): print(k, len(v), "mean %.3f median %.3f above .25: %d" % (np.mean(v), np.median(v), (np.array(v) > .25).sum()))
