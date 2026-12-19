import pickle, sys, math, importlib.util
import numpy as np
OUT = "results/factory_runs/1218-024634_find_particles_X3/lab/find_particles/"
SK = "results/factory_runs/1218-024634_find_particles_X3/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("t1", SK)
t1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t1)


def f1_of(pos, allp, params, ox, oy):
    ps = []
    for p in allp:
        s = p["size_nm"]
        asp = s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0
        if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1] and params["aspect"][0] <= asp <= params["aspect"][1]:
            ps.append(p)
    # the grader works in the skill frame: found + o compared with truth + o -> found vs truth - o  (same thing)
    found = [(float(v[0]), float(v[1])) for v in pos]
    used, tp = set(), 0
    for x, y in found:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x_nm"] - ox - x, p["y_nm"] - oy - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(found) if found else 0.0
    rec = tp / len(ps) if ps else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return len(ps), len(found), tp, f1


for seed in (350, 26, 401):
    d = pickle.load(open(OUT + "exp1_seed%d.pkl" % seed, "rb"))
    tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d["tiles"]]
    x0, y0 = d["x0y0"]
    r = t1._analyse(tiles, d["px"], 1024, x0, y0, d["params"]["size_nm"], d["params"]["aspect"], debug=True)
    print(seed, d["params"], "P", r["blur_P_nm"], "ndet", r["n_detected"], "true/found/matched/f1", f1_of(r["positions_nm"], d["allp"], d["params"], d["ox"], d["oy"]))
    # also check the old try0 list for reference
    print("   old:", f1_of(d["pos"], d["allp"], d["params"], d["ox"], d["oy"]))
