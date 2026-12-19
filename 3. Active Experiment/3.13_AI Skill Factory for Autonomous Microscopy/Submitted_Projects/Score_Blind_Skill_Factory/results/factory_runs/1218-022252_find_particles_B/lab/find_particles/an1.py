import pickle, numpy as np
out = pickle.load(open("results/factory_runs/1218-022252_find_particles_B/lab/find_particles/exp1.pkl", "rb"))
def asp(p):
    s = p["size_nm"]
    return s["L"] / s["d"] if "L" in s else 1.0
for seed, params, ps, rows in out:
    print("seed", seed, params)
    pops = {}
    for p in ps:
        pops.setdefault(p["population"], []).append(p["equivalent_diameter_nm"])
    for k, v in pops.items():
        print(" pop", k, len(v), "D range", min(v), max(v))
    # detections: d = [x,y,eqd,a,de,dA,L,W,dark]
    for pop in pops:
        sel = [(d, p) for d, p in rows if p is not None and p["population"] == pop]
        if not sel: continue
        a = np.array([[d[5], d[6], d[7], d[8], d[9] if len(d) > 9 else 0, p["equivalent_diameter_nm"], asp(p)] for d, p in sel], float)
        print(" ", pop, len(sel), "cols dA L W dark | trueD trueAsp")
        # correlation of measured with truth
        for lo in range(0, 200, 20):
            pass
        for j, nm in enumerate(["dA", "L", "W"]):
            pass
        print("   median dA %.1f L %.1f W %.1f dark %.2f; trueD med %.1f asp med %.1f" % tuple(np.median(a[:, [0, 1, 2, 3, 5, 6]], 0)))
    # wanted (by params) vs measured features
    want, notw = [], []
    for d, p in rows:
        if p is None: continue
        D = p["equivalent_diameter_nm"]; A = asp(p)
        w = params["size_nm"][0] <= D <= params["size_nm"][1] and params["aspect"][0] <= A <= params["aspect"][1]
        (want if w else notw).append([d[5], d[6], d[7], d[8], D, A, d[2], d[3]])
    want = np.array(want); notw = np.array(notw)
    print(" wanted detected", len(want), "other detected", len(notw), "unmatched", sum(p is None for d, p in rows))
    print(" wanted pct (5,25,50,75,95) of L:", np.percentile(want[:, 1], [5, 25, 50, 75, 95]).round(0), "W:", np.percentile(want[:, 2], [5, 25, 50, 75, 95]).round(0))
    print(" other  pct of L:", np.percentile(notw[:, 1], [5, 25, 50, 75, 95]).round(0), "W:", np.percentile(notw[:, 2], [5, 25, 50, 75, 95]).round(0))
    # best simple discriminant grid on (L, L/W)
    best = None
    allr = np.vstack([np.c_[want, np.ones(len(want))], np.c_[notw, np.zeros(len(notw))]])
    nw_total = len(ps) and sum(1 for p in ps if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1] and params["aspect"][0] <= asp(p) <= params["aspect"][1])
    for Lmin in range(0, 200, 10):
        for amin in np.arange(1.0, 4.0, 0.2):
            for amax in (1.6, 3, 100):
                sel = (allr[:, 1] >= Lmin) & (allr[:, 1] / np.maximum(allr[:, 2], 1) >= amin) & (allr[:, 1] / np.maximum(allr[:, 2], 1) <= amax)
                tp = allr[sel, 8].sum(); n = sel.sum()
                if n == 0: continue
                P = tp / n; R = tp / nw_total; f = 2 * P * R / (P + R + 1e-9)
                if best is None or f > best[0]: best = (f, Lmin, amin, amax, P, R, n)
    print(" best (f1,Lmin,Lw_min,Lw_max,P,R,n):", best, "total wanted", nw_total)
