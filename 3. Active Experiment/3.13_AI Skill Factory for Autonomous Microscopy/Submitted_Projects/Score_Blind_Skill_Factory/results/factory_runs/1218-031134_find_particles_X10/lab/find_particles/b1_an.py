import pickle, numpy as np
D = pickle.load(open("<repo>/results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/b1_rows.pkl", "rb"))
rows = D["rows"]
for seed in sorted(set(r["seed"] for r in rows)):
    R = [r for r in rows if r["seed"] == seed]
    lo, hi, amin, amax = R[0]["lo"], R[0]["hi"], R[0]["amin"], R[0]["amax"]
    elong = amax >= 2.1
    if elong:
        lf, hf, alf, ahf = 0.95, 1.3, 0.7, 1.3
    else:
        lf, hf, alf, ahf = 0.9, 1.15, 0.85, 1.15
    inwin = [r for r in R if lf * lo <= r["eqd"] <= hf * hi and alf * amin <= r["asp"] <= ahf * amax]
    print("=== seed", seed, "lo/hi", lo, hi, "amin/amax", amin, amax, "objects", len(R), "in window", len(inwin),
          "wanted-matched in window", sum(r["wanted"] for r in inwin), "wanted-matched any size", sum(r["wanted"] for r in R))
    for key in ("depth", "mean_g", "p10", "fringe_frac", "solidity", "area", "eqd", "asp"):
        a = np.array([r[key] for r in inwin if r["wanted"]]); b = np.array([r[key] for r in inwin if not r["wanted"]])
        q = lambda x: np.round(np.percentile(x, [5, 25, 50, 75, 95]), 2) if len(x) else []
        print("%-12s wanted %s | wrong %s" % (key, q(a), q(b)))
    # gate scan on depth
    for key in ("depth", "mean_g", "p10"):
        out = []
        for th in (3, 3.5, 4, 4.5, 5, 6, 7, 8):
            k = [r for r in inwin if r[key] >= th]
            out.append((th, len(k), sum(r["wanted"] for r in k)))
        print(key, "thr,kept,matched:", out)
    # wrong ones in window: do they hit any particle (unwanted)?
    w = [r for r in inwin if not r["wanted"]]
    print("wrong in window:", len(w), "of which touching an unwanted particle:", sum(r["anyp"] for r in w))
    # size histograms of matched wanted objects: measured eqd vs window
    mw = [r for r in R if r["wanted"]]
    print("matched wanted objects (any size): eqd pct", np.round(np.percentile([r["eqd"] for r in mw], [5, 25, 50, 75, 95]), 1),
          "asp pct", np.round(np.percentile([r["asp"] for r in mw], [5, 25, 50, 75, 95]), 2))
    out_w = [r for r in mw if r not in inwin]
    print("wanted-matched but OUTSIDE window:", len(out_w), [(round(r["eqd"], 1), round(r["asp"], 2)) for r in out_w[:12]])
