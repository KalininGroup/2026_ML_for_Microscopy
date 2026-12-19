import importlib.util, json, sys, time
import numpy as np
from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try1", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
store = {}
orig = mod._detect


def wrapped(a, px, *args, **kw):
    store["a"], store["px"] = a, px
    return orig(a, px, *args, **kw)


mod._detect = wrapped
seeds = [int(s) for s in sys.argv[1].split(",")]
with twin(slot=37) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"][0] + ox, truth["centre_nm"][1] + oy
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        info = {k: v for k, v in out.items() if k not in ("positions_nm", "diameters_nm", "aspects")}
        print("seed", seed, params, "ok", ok, "%.1f s" % dt, det)
        print("   info", json.dumps(info, default=float)[:1500])
        a = store["a"]
        px = store["px"]
        n = a.shape[0]
        np.save(LAB + "t5run_%d.npy" % seed, a.astype(np.float32))
        P = np.array(out["axes_matrix_P"])
        Xc = np.array(out.get("mag_offset_nm", [0, 0]))
        ps = sk._particles("MgO_Au_ZnO_powder", cx - 3600, cy - 3600, cx + 3600, cy + 3600)
        rows = []
        for p in ps:
            X = np.array([p["x_nm"] - cx, p["y_nm"] - cy])
            q = -(P @ (X - Xc)) / px
            s = p["size_nm"]
            L = s.get("L", 0.0)
            dd = s.get("d", 0.0)
            asp = L / max(dd, 1e-6) if "L" in s else 1.0
            want = (params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
                    and params["aspect"][0] <= asp <= params["aspect"][1])
            rows.append([q[0] + (n - 1) / 2.0, q[1] + (n - 1) / 2.0, float(p["equivalent_diameter_nm"]), asp,
                         1.0 if want else 0.0, L, dd, X[0], X[1]])
        rows = np.array(rows)
        np.save(LAB + "t5truth_%d.npy" % seed, rows)
        print("  truth n", len(rows), "wanted", int(rows[:, 4].sum()), "keys", list(ps[0].keys()), ps[0].get("population"),
              ps[0]["size_nm"])
        json.dump({"px": px, "n": n, "P": P.tolist(), "Xc": Xc.tolist(), "params": params, "check": det},
                  open(LAB + "t5meta_%d.json" % seed, "w"), default=float)
