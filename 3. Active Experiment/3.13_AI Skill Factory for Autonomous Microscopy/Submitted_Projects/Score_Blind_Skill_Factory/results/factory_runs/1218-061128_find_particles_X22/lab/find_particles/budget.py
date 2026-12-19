"""budget: where do the wanted particles of a saved capture get lost? (offline replay, ground truth used only to explain)"""
import importlib.util
import math
import pickle
import sys

import numpy as np

BASE = "<repo>/results/factory_runs/1218-061128_find_particles_X22/"
OUT = BASE + "lab/find_particles/"
SK = BASE + sys.argv[1]
seeds = [int(s) for s in sys.argv[2:]]
spec = importlib.util.spec_from_file_location("skx", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

for seed in seeds:
    c = pickle.load(open(OUT + "cap_%d.pkl" % seed, "rb"))
    a = c["args"]
    ox, oy = c["offset"]
    P = c["params"]
    T = c["truth"]
    if seed == seeds[0]:
        print("truth keys", list(T[0].keys()), T[0])
    r = mod._analyse(a["tiles"], dict(a["geo"], eqs=[0] * a["nl"]), a["px"], a["n"], a["x0"], a["y0"], a["size_nm"], a["aspect"], a["cov"], True)
    det = np.array(r["detections"])
    want = [p for p in T if P["size_nm"][0] <= p["D"] <= P["size_nm"][1] and P["aspect"][0] <= p["A"] <= P["aspect"][1]]
    pos = r["positions_nm"]
    print("seed", seed, P, "wanted", len(want), "returned", len(pos), "cuts", r["rejected_by_cut"], "kinds", r["n_kinds"])
    # fate of wanted particles
    fate = {"matched_returned": 0, "detected_not_returned": 0, "no_detection": 0}
    rows = []
    for p in want:
        dd = np.hypot(det[:, 0] + ox - p["x"], det[:, 1] + oy - p["y"]) if len(det) else np.array([1e9])
        tol = 0.5 * p["D"] + 5
        near = np.nonzero(dd <= tol)[0]
        ret = any(math.hypot(p["x"] - (x + ox), p["y"] - (y + oy)) <= tol for x, y in pos)
        if ret:
            fate["matched_returned"] += 1
            continue
        if len(near):
            j = near[np.argmin(dd[near])]
            fate["detected_not_returned"] += 1
            rows.append("  DET-CUT trueD %.0f trueA %.1f d %.0f L %.0f | measD %.0f A %.1f l %.0f w %.0f fill %.2f" % (
                p["D"], p["A"], p["size"]["d"], p["size"]["L"], det[j][2], det[j][3], det[j][6], det[j][7], det[j][8]))
        else:
            fate["no_detection"] += 1
            j = int(np.argmin(dd))
            rows.append("  NO-DET  trueD %.0f trueA %.1f d %.0f L %.0f | nearest det dist %.0f (tol %.0f) D %.0f A %.1f l %.0f w %.0f fill %.2f" % (
                p["D"], p["A"], p["size"]["d"], p["size"]["L"], dd[j], tol, det[j][2], det[j][3], det[j][6], det[j][7], det[j][8]))
    print(" fate", fate)
    for s in rows:
        print(s)
    # false positives
    used = set()
    for x, y in pos:
        hit = None
        for i, p in enumerate(want):
            if i not in used and math.hypot(p["x"] - (x + ox), p["y"] - (y + oy)) <= 0.5 * p["D"] + 5:
                hit = i; used.add(i); break
        if hit is None:
            dd = np.array([math.hypot(p["x"] - (x + ox), p["y"] - (y + oy)) for p in T])
            j = int(np.argmin(dd))
            q = T[j]
            dj = int(np.argmin(np.hypot(det[:, 0] - x, det[:, 1] - y)))
            print("  FP nearest truth dist %.0f: D %.0f A %.1f d %.0f L %.0f | meas D %.0f A %.1f l %.0f w %.0f fill %.2f" % (
                dd[j], q["D"], q["A"], q["size"]["d"], q["size"]["L"], det[dj][2], det[dj][3], det[dj][6], det[dj][7], det[dj][8]))
    sys.stdout.flush()
