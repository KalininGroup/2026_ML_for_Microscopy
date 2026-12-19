import importlib.util, json, math, sys, time
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
SK = "results/factory_runs/1218-031134_find_particles_X10/loop1/find_particles/try3/skill.py"
seeds = [int(s) for s in sys.argv[1:]] or [2]
spec = importlib.util.spec_from_file_location("skill_try3", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
rec = []
orig = mod._grab


def grab(m, n, t):
    a, p = orig(m, n, t)
    if a.shape[0] >= 1024:
        rec.append(a.astype(np.float32))
    return a, p


mod._grab = grab
with twin(slot=33) as port:
    m = sk.connect(port)
    for seed in seeds:
        rec.clear()
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        np.save(LAB + "t3frames_seed%d.npy" % seed, np.array(rec))
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("SEED", seed, params, "ok", ok, "sec", round(dt, 1), det)
        log = {k: v for k, v in out.items() if k != "positions_nm"}
        print("  log", json.dumps(log, default=float)[:1800])
        # diagnosis against truth (development only)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        want = [p for p in allp if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
                and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
        found = np.array([(v[0] + ox, v[1] + oy) for v in out.get("positions_nm", [])]) if out.get("positions_nm") else np.zeros((0, 2))
        for pop in ("MgO cube", "ZnO rod", "Au sphere"):
            w = [p for p in want if p["population"] == pop]
            hit = 0
            for p in w:
                if len(found) and np.min(np.hypot(found[:, 0] - p["x_nm"], found[:, 1] - p["y_nm"])) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                    hit += 1
            print("   wanted", pop, len(w), "recalled", hit)
        # recall by size bin and systematic offset of the matched points
        dd, off = [], []
        for p in want:
            hitp = False
            if len(found):
                dist = np.hypot(found[:, 0] - p["x_nm"], found[:, 1] - p["y_nm"])
                j = int(np.argmin(dist))
                hitp = dist[j] <= 0.5 * p["equivalent_diameter_nm"] + 5
                if hitp:
                    off.append([found[j, 0] - p["x_nm"], found[j, 1] - p["y_nm"]])
            dd.append((p["equivalent_diameter_nm"], hitp))
        lo_, hi_ = params["size_nm"]
        edges = np.linspace(lo_, hi_, 5)
        print("   recall by eqd bin:", [(round(edges[i]), round(edges[i + 1]), sum(1 for d, h in dd if edges[i] <= d <= edges[i + 1]), sum(1 for d, h in dd if edges[i] <= d <= edges[i + 1] and h)) for i in range(4)])
        if off:
            off = np.array(off)
            print("   matched offset mean (nm)", off.mean(axis=0).round(2), "std", off.std(axis=0).round(2))
        # nearest-truth distances of returned points (any particle) -> position error
        if len(found):
            allxy = np.array([[p["x_nm"], p["y_nm"]] for p in allp])
            d = [np.min(np.hypot(allxy[:, 0] - f[0], allxy[:, 1] - f[1])) for f in found]
            print("   returned points: dist to nearest true particle pct10/50/90", np.percentile(d, [10, 50, 90]).round(1))
        json.dump({"positions": out.get("positions_nm", []), "log": log}, open(LAB + "t3run_seed%d.json" % seed, "w"), default=float)
