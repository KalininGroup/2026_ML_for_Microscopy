"""Part B by template matching against the twin's own kinematic patterns.
Specimen: highest correlation (log intensity) among au/si/sto templates at the case's camera length.
Lattice parameter: the template's pattern is resampled with a radial scale s (spots move as 1/a), and s is fitted
(golden search on a Poisson-weighted correlation); a = a_nominal / s."""
import csv, json, numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize_scalar
from env import *
A0 = dict(au=4.078, si=5.431, sto=3.905)
DD = TV + "/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth/data"
def lg(a): return np.log(a + 1e-3 * a.mean() + 1e-12)
def corr(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
def scaled(t, s):
    n = t.shape[0]; c = n / 2  # pattern centre (direct beam) at n/2
    y, x = np.mgrid[:n, :n].astype(float)
    return map_coordinates(t, [(y - c) / s + c, (x - c) / s + c], order=3, mode="nearest")
def run(cases, tem):
    cache, out = {}, []
    for c in cases:
        p = np.load(c["file"])["pattern"].astype(float); L = float(c["camera_length_mm"])
        for s in A0:
            if (s, L) not in cache:
                tem.set(mode="diff", specimen=s, kV=200, camera_length_mm=L); cache[(s, L)] = lg(np.asarray(tem.acquire().arrays["pattern"], float))
        lp = lg(p)
        cs = {s: corr(cache[(s, L)], lp) for s in A0}
        sp = max(cs, key=cs.get)
        r = minimize_scalar(lambda sc: -corr(scaled(cache[(sp, L)], sc), lp), bounds=(0.97, 1.03), method="bounded", options=dict(xatol=1e-6))
        out.append(dict(case=c["case"], specimen=sp, a_A=A0[sp] / r.x, scale=r.x, corr=cs, margin=sorted(cs.values())[-1] - sorted(cs.values())[-2]))
    return out
if __name__ == "__main__":
    tem = tk.connect()
    cases = [dict(c, file=f"{DD}/{c['file']}") for c in csv.DictReader(open(f"{DD}/cases.csv")) if c["part"] == "diffraction"]
    out = run(cases, tem)
    for o, c in zip(out, cases): print(o["case"], c["counts_per_px"], c["camera_length_mm"], o["specimen"], "a %.4f" % o["a_A"], "margin %.3f" % o["margin"])
    json.dump(out, open("partb_real.json", "w"), indent=0)
