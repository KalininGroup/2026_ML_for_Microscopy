"""Arbitrate between our fit and the (bias-corrected) reference fit: evaluate both solutions (and their average when
they agree) under our full-resolution objectives, keep the best. Defocus bias +1.11 nm applied to both."""
import json, sys, numpy as np
from ctffit import CTFFit
BIAS = 1.11
def pvec(p, b=0.0):
    t = np.deg2rad(2 * p["astigmatism_deg"]); a = p["astigmatism_nm"]
    return np.array([p["defocus_nm"] + b, a * np.cos(t), a * np.sin(t)])
def tod(x, b):
    return dict(defocus_nm=float(x[0] + b), astigmatism_nm=float(np.hypot(x[1], x[2])), astigmatism_deg=float(np.rad2deg(np.arctan2(x[2], x[1])) / 2 % 180))
def combine(img, ours, ref, mode="corr"):
    f = CTFFit(img); f.mode = mode
    xo, xr = pvec(ours), pvec(ref, -1.10 + 1.11 - 1.11 + 0.0)  # both in raw (uncorrected) fitter coordinates
    xr = pvec(ref)  # the reference's raw output (its own bias ~ -1.06, ours ~ -1.11: same frame within 0.05 nm)
    cands = [("ours", xo), ("ref", xr)]
    if abs(xo[0] - xr[0]) < 4 and np.hypot(*(xo[1:] - xr[1:])) < 4:
        cands.append(("avg", (xo + xr) / 2))
    sc = [(f.resid(x), n, x) for n, x in cands]
    v, n, x = min(sc, key=lambda s: s[0])
    return dict(tod(x, BIAS), pick=n)
if __name__ == "__main__":
    T = json.load(open(sys.argv[1])); O = {p["case"]: p for p in json.load(open(sys.argv[2]))}; R = {p["case"]: p for p in json.load(open(sys.argv[3]))}
    mode = sys.argv[5] if len(sys.argv) > 5 else "corr"
    out = []
    for t in T:
        r = combine(np.load(t["file"])["image"], O[t["case"]], R[t["case"]], mode); r["case"] = t["case"]; out.append(r)
    json.dump(out, open(sys.argv[4], "w"), indent=0)
    from collections import Counter; print(Counter(r["pick"] for r in out))
