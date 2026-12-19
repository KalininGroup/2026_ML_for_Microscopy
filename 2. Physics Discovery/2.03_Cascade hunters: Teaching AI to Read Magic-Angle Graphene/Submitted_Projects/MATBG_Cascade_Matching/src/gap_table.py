"""Final gap0 table for the figures: 86 IPT maps, 5 QMC sets, 3 real maps. Writes results/gap_final.json"""
import json, csv, numpy as np, qmc_gap as q
from cascade_hunters.io import theory_index, load_theory
from scipy.ndimage import gaussian_filter1d
def gap(d, n, w, s):
    j = np.abs(n) <= .15; j = j if j.any() else np.abs(n) == np.abs(n).min(); c = gaussian_filter1d(d[:, j].mean(1), s/(w[1]-w[0])); k = np.abs(w) <= 39.5; W, c = w[k], c[k]
    return float(W[W > 3][c[W > 3].argmax()]-W[W < -3][c[W < -3].argmax()])
if __name__ == "__main__":
    W = (1.5, 2.5, 4.); out = dict(ipt=[], other=[])
    for r in theory_index():
        t = load_theory(r["name"]); k = np.abs(t.w) <= 80; g = [gap(t.Af.T[k], t.nu, t.w[k], s) for s in W]; out["ipt"].append(dict(theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], gap=g[1], lo=min(g), hi=max(g)))
    for lab, d, n, w in q.sets():
        if not lab.startswith("IPT"): g = [gap(d, n, w, s) for s in W]; out["other"].append(dict(set=lab, gap=g[1], lo=min(g), hi=max(g))); print(out["other"][-1])
    I = out["ipt"]; A = np.array([[1, 1/r["eps"], r["theta"]-1.05, r["w0w1"]-.8] for r in I]); y = np.array([r["gap"] for r in I]); c, *_ = np.linalg.lstsq(A, y, rcond=None); out["fit"] = dict(c=c.tolist(), rms=float(np.std(y-A@c)), r2=float(1-np.var(y-A@c)/np.var(y))); print(out["fit"])
    for e in (4, 6, 8, 10): print(e, [r["gap"] for r in I if r["eps"] == e and r["w0w1"] == .8])
    json.dump(out, open("results/gap_final.json", "w"), indent=1)
