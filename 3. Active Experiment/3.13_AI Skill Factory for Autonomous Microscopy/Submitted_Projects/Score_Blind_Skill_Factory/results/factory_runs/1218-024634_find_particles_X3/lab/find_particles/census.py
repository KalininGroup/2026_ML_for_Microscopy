import pickle, sys
import numpy as np
OUT = "results/factory_runs/1218-024634_find_particles_X3/lab/find_particles/"
seed = int(sys.argv[1])
d = pickle.load(open(OUT + "exp1_seed%d.pkl" % seed, "rb"))
allp = d["allp"]; params = d["params"]
print("seed", seed, params, "n all", len(allp))
print("sample", allp[0])
kinds = {}
for p in allp:
    kinds.setdefault(p["shape"], []).append(p)
for k, v in kinds.items():
    D = np.array([p["equivalent_diameter_nm"] for p in v])
    print(k, len(v), "D pct 10/50/90", np.percentile(D, [10, 50, 90]).round(1))
    if k in ("rod",) or "L" in v[0]["size_nm"]:
        L = np.array([p["size_nm"]["L"] for p in v]); w = np.array([p["size_nm"]["d"] for p in v])
        print("   L pct", np.percentile(L, [10, 50, 90]).round(1), "d pct", np.percentile(w, [10, 50, 90]).round(1),
              "asp pct", np.percentile(L / w, [10, 50, 90]).round(1))
lo, hi = params["size_nm"]
def asp(p):
    s = p["size_nm"]
    return s["L"] / s["d"] if "L" in s else 1.0
wanted = [p for p in allp if lo <= p["equivalent_diameter_nm"] <= hi and params["aspect"][0] <= asp(p) <= params["aspect"][1]]
print("wanted", len(wanted))
for p in wanted[:40]:
    print(p["shape"], {k: round(v, 1) for k, v in p["size_nm"].items()}, "D", round(p["equivalent_diameter_nm"], 1), "asp", round(asp(p), 1),
          {k: v for k, v in p.items() if k not in ("size_nm", "shape", "equivalent_diameter_nm", "x_nm", "y_nm")})
