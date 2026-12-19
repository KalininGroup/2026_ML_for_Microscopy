import pickle, math, numpy as np
o = pickle.load(open("results/factory_runs/1218-022506_find_particles_D/lab/find_particles/exp1.pkl", "rb"))
for seed, v in o.items():
    prm = v["params"]; ps = v["ps"]
    def asp(p):
        s = p["size_nm"]; return s["L"] / s["d"] if "L" in s else 1.0
    want = [p for p in ps if prm["size_nm"][0] <= p["equivalent_diameter_nm"] <= prm["size_nm"][1] and prm["aspect"][0] <= asp(p) <= prm["aspect"][1]]
    dets = [d for d, b in v["rows"]]
    print("seed", seed, prm, "wanted", len(want), "dets", len(dets))
    # per wanted: nearest detection within tol (ignoring sizes)
    cat = {"nodet": [], "det_wrong": [], "det_ok": []}
    for p in want:
        tol = 0.5 * p["equivalent_diameter_nm"] + 5
        best = None
        for d in dets:
            # detections are in skill frame (absolute stage nm), truth is shifted; use offset-agnostic: rows were built with ox
            pass
    # use rows: match info exists only for matched ones; recompute with offset guess from matched pairs
    pairs = [(d, b[1]) for d, b in v["rows"] if b is not None]
    ox = np.median([p["x_nm"] - d[0] for d, p in pairs]); oy = np.median([p["y_nm"] - d[1] for d, p in pairs])
    print("offset est", ox, oy)
    for p in want:
        tol = 0.5 * p["equivalent_diameter_nm"] + 5
        near = [(math.hypot(p["x_nm"] - d[0] - ox, p["y_nm"] - d[1] - oy), d) for d in dets]
        near = [t for t in near if t[0] <= tol]
        if not near:
            cat["nodet"].append(p)
        else:
            d = min(near, key=lambda t: t[0])[1]
            ok = prm["size_nm"][0] <= d[2] <= prm["size_nm"][1] and prm["aspect"][0] <= d[3] <= prm["aspect"][1]
            (cat["det_ok"] if ok else cat["det_wrong"]).append((p, d))
    print({k: len(x) for k, x in cat.items()})
    from collections import Counter
    print("nodet by material/eqd:", Counter((p["material"], int(p["equivalent_diameter_nm"] // 20 * 20)) for p in cat["nodet"]))
    for p, d in cat["det_wrong"][:40]:
        print("wrong: true eqd %.0f asp %.1f %s | est eqd %.0f asp %.1f dA %.0f L %.0f W %.0f dark %.1f" % (p["equivalent_diameter_nm"], asp(p), p["material"], d[2], d[3], d[5], d[6], d[7], d[8]))
    # false positives among returned
    fp = [d for d in dets if prm["size_nm"][0] <= d[2] <= prm["size_nm"][1] and prm["aspect"][0] <= d[3] <= prm["aspect"][1]]
    print("returned", len(fp))
