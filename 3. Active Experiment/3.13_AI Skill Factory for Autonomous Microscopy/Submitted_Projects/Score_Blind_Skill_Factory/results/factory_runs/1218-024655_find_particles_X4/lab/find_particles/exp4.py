"""exp4: run the try1 pipeline (debug) on given seeds; save every merged detection with its matched truth particle."""
import sys, importlib.util, time
import numpy as np
sys.path.insert(0, "external/repo")
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t1", "results/factory_runs/1218-024655_find_particles_X4/loop1/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
from mlm3 import skills as S
seeds = [int(s) for s in sys.argv[1].split(",")]
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        cx, cy = truth["centre_nm"]; ox, oy = truth["offset_nm"]
        cx += ox; cy += oy
        ps = S._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        t1 = time.time()
        res = mod.run(m, debug=True, **params)
        dt = time.time() - t1
        det = np.array(res["detections"])  # x,y,eqd,a,de,dA,L,W,dark
        P = []
        for p in ps:
            s = p["size_nm"]
            P.append([p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"], S._aspect(p), s.get("L", 0), s.get("d", 0), s.get("a", 0),
                      s.get("r", s.get("D", 0)), {"cube": 0, "sphere": 1, "rod": 2}.get(p["shape"], 3)])
        P = np.array(P, float)
        # nearest true particle for each detection (tolerance 0.5 D + 5)
        mj = []
        for r in det:
            x, y = r[0] + ox, r[1] + oy
            dist = np.hypot(P[:, 0] - x, P[:, 1] - y)
            j = int(np.argmin(dist))
            mj.append(j if dist[j] <= 0.5 * P[j, 2] + 5 else -1)
        ok, dd = sk.check(m, "find_particles", params, truth, res)
        print("seed", seed, params, ok, dd, "%.1fs" % dt, "ndet", len(det), "images", res.get("n_images"))
        np.savez(LAB + "exp4_seed%d.npz" % seed, det=det, mj=np.array(mj), P=P, shapes=np.array([p["shape"] for p in ps]),
                 params=np.array([params["size_nm"][0], params["size_nm"][1], params["aspect"][0], params["aspect"][1]]),
                 pos=np.array(res["positions_nm"]) + np.array([ox, oy]))
