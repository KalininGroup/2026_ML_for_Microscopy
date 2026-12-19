"""What are the returned objects? Nearest true particle of ANY class within the grader tolerance."""
import pickle
import sys
import math
import numpy as np

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
for seed in [int(s) for s in sys.argv[1:]]:
    D = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    res, parts, par = D["res"], D["particles"], D["params"]
    ox, oy = D["offset"]
    found = [(float(v[0]) + ox, float(v[1]) + oy) for v in res["positions_nm"]]
    dia = res.get("diameters_nm", [])
    asp = res.get("aspects", [])
    P = np.array([[p["x_nm"], p["y_nm"]] for p in parts])
    cnt = {}
    for k, (x, y) in enumerate(found):
        dd = np.hypot(P[:, 0] - x, P[:, 1] - y)
        tol = 0.5 * dia[k] + 5 if k < len(dia) else 20
        j = int(np.argmin(dd))
        p = parts[j]
        sh = p["population"]
        a = p["size_nm"]
        inw = par["size_nm"][0] <= p["equivalent_diameter_nm"] <= par["size_nm"][1]
        key = (sh if dd[j] <= tol else "none", "wantedsize" if inw else "othersize") if dd[j] <= tol else ("none", "")
        cnt[key] = cnt.get(key, 0) + 1
    print("seed", seed, par, "returned", len(found))
    for k, v in sorted(cnt.items(), key=lambda t: -t[1]):
        print("   ", k, v)
