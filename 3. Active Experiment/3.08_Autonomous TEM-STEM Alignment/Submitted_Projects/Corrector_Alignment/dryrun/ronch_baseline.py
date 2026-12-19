# dry run: TEM-view corrector-ronch, image-only baseline (no LLM)
# metric: gradient energy inside the 30 mrad disc of the Ronchigram. a flat center means
# the aberrations there are small, so push it down with Powell, low orders first on a small disc.
# score() / reveal() are only read after the search finishes.
#   $env:PYTHONUTF8 = "1"; uv run python dryrun/ronch_baseline.py 1 2 3
import sys, json, time
import numpy as np
import temview as tv
from scipy.optimize import minimize

MRAD_PX = 45 / 128   # the 45 mrad aperture fills a 128 px radius
yy, xx = np.mgrid[:256, :256] - 127.5

# knobs in cartesian form so a step can go either way. units: nm, except C3 and A3 in um
# step = first step size; sym = rotational symmetry of the term
P = {"C1": (20, 1), "A1x": (40, 2), "A1y": (40, 2), "B2x": (600, 1), "B2y": (600, 1),
     "A2x": (600, 3), "A2y": (600, 3), "C3": (20, 1), "A3x": (5, 4), "A3y": (5, 4)}
ORDER = [["C1", "A1x", "A1y"], ["B2x", "B2y", "A2x", "A2y"], ["C3", "A3x", "A3y"]]


def polar(x, y, n):
    # vector to (magnitude, angle in degrees) for an n-fold term
    return float(np.hypot(x, y)), float(np.degrees(np.arctan2(y, x)) / n) % (360 / n)


def apply(tem, k):
    tem.set(defocus_nm=k["C1"])
    tem.aberrations(A1=polar(k["A1x"], k["A1y"], 2), B2=polar(k["B2x"], k["B2y"], 1),
                    A2=polar(k["A2x"], k["A2y"], 3), A3=polar(k["A3x"], k["A3y"], 4), Cs_um=k["C3"])


def metric(tem, k, r_mrad=30):
    apply(tem, k)
    a = tem.acquire().image.astype(float)
    gy, gx = np.gradient(a)
    d = np.hypot(xx, yy) < r_mrad / MRAD_PX
    return float(np.mean((gx**2 + gy**2)[d]) / np.mean(a[d])**2)


# low orders dominate near the center (phase goes as angle^(n+1)), so tune them on a small disc first
ALL = ORDER[0] + ORDER[1] + ORDER[2]
STAGES = [(10, ORDER[0]), (20, ORDER[0] + ORDER[1]), (30, ALL), (30, ALL)]   # last one polishes


def run(tem, maxfev=600):
    k = {n: 0.0 for n in P}   # state() reports Cs_um with the hidden C3 in it; the knob itself starts at 0
    n = 0
    for r_mrad, names in STAGES:
        scale = np.array([P[q][0] for q in names])

        def f(z):
            nonlocal n
            n += 1
            return metric(tem, dict(k, **dict(zip(names, z * scale))), r_mrad)

        z0 = np.array([k[q] for q in names]) / scale
        res = minimize(f, z0, method="Powell", options={"maxfev": maxfev, "xtol": 0.01})
        k.update(zip(names, res.x * scale))
    apply(tem, k)
    return k, res.fun, n


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] or list(range(1, 9))
    out = []
    with tv.connect() as tem:
        for seed in seeds:
            tem.challenge("corrector-ronch", seed=seed)
            start = tem.score()["score"]
            t0 = time.time()
            k, m, n = run(tem)
            sc = tem.score()          # only now
            row = {"seed": seed, "start": start, "score": sc["score"], "flat_mrad": sc["flat_mrad"],
                   "phase_error": sc["phase_error"], "acquisitions": n, "seconds": round(time.time() - t0, 1),
                   **{f"{t}": sc[t] for t in ("C1_nm", "A1_nm", "B2_nm", "A2_nm", "C3_um", "A3_um")}}
            print(row, flush=True)
            out.append(row)
            tem.end_challenge()
    json.dump(out, open("dryrun/baseline_scores.json", "w"), indent=1)
