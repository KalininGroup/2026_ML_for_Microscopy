"""Part B on cases with known answers: patterns made with TEM-view, counts drawn as in the challenge. Two sets:
same    the simulator's default specimen position, thickness and tilt. The challenge's noise-free patterns have the same total intensity, so it probably used these.
other   another thickness, a tilt up to 2 degrees: does the method hold on patterns it has not been looked at with?
The method is the one of diffraction.py as it was when the predictions were written; nothing is tuned here. python test_diffraction.py SEED"""
import csv, os, sys
from multiprocessing import Pool
import numpy as np
from diffraction import identify, A0
sys.path.insert(0, "../../ext/TEM-view-hackathon-2026/kit")


def one(c):
    try: k, a, m, n = identify(c["p"], c["k"])
    except Exception as e: k, a, m, n = type(e).__name__, 0., 0., 0
    return dict({q: c[q] for q in ("set", "true", "L", "counts", "tilt", "thick")}, found=k, a=a, err=a - A0[c["true"]], margin=m, spots=n, score=50 * (k == c["true"]) + 50 * (k == c["true"]) * float(np.exp(-((a - A0[c["true"]]) / .02) ** 2)))


if __name__ == "__main__":
    import temview_kit as tk
    r = np.random.default_rng(int(sys.argv[1])); m = tk.connect(); C = []
    for name in ("same", "other"):
        for sp in A0:
            for L in (600, 800, 1000, 1500, 2000):
                for rep in range(1 if name == "same" else 3):
                    t = [0, 0] if name == "same" else list(map(float, r.uniform(-1.4, 1.4, 2))); th = 15 if name == "same" else float(r.uniform(8, 30))
                    try: m.set(mode="diff", specimen=sp, kV=200, camera_length_mm=L, dose=200, tilt_x_deg=t[0], tilt_y_deg=t[1], thickness_nm=th)
                    except Exception as e: print("set refused:", e); raise
                    x = m.acquire(); p = np.asarray(x.image, float); k = float(x.calibration["k_per_px_invA"])
                    for c in (50, 200, 1000, "noise-free"): C.append(dict(set=name, true=sp, L=L, counts=c, tilt=float(np.hypot(*t)), thick=th, k=k, p=p if c == "noise-free" else r.poisson(p / p.mean() * c).astype(float)))
    with Pool(int(os.environ.get("WORKERS", 4))) as q: R = q.map(one, C, chunksize=4)
    w = csv.DictWriter(open("../../outputs/1.09/test_diffraction.csv", "w"), list(R[0])); w.writeheader(); w.writerows(R)
    for name in ("same", "other"):
        S = [x for x in R if x["set"] == name]; ok = [x["found"] == x["true"] for x in S]; print(name, "cases", len(S), "crystal right %.3f" % np.mean(ok), "median |error| %.4f A" % np.median([abs(x["err"]) for x, o in zip(S, ok) if o]), "within 0.02 A %.3f" % np.mean([o and abs(x["err"]) < .02 for x, o in zip(S, ok)]), "SCORE %.1f" % np.mean([x["score"] for x in S]))
        for key in ("true", "L", "counts"): print("  ", key, {str(v): round(float(np.mean([x["score"] for x in S if x[key] == v])), 1) for v in dict.fromkeys(x[key] for x in S)})
    print([(x["set"], x["true"], x["L"], x["counts"], x["found"], round(x["err"], 3), x["spots"]) for x in R if x["score"] < 60][:40])
