import importlib.util, json, math, sys, time
import numpy as np
from factory.twin import twin, bench

SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop1/find_particles/try3/skill.py"
spec = importlib.util.spec_from_file_location("skill_try3", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
store = {}
orig = mod._detect


def wrapped(a, px, *args, **kw):
    store["a"], store["px"], store["args"] = a, px, args
    return orig(a, px, *args, **kw)


mod._detect = wrapped
seeds = [int(s) for s in sys.argv[1].split(",")]
with twin(slot=37) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        info = {k: v for k, v in out.items() if k not in ("positions_nm", "diameters_nm", "aspects")}
        print("seed", seed, params, "ok", ok, "%.1f s" % dt, det)
        print("   info", json.dumps(info, default=float)[:1200])
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"][0] + ox, truth["centre_nm"][1] + oy
        ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        a, px = store["a"], store["px"]
        n = a.shape[0]
        # all-class dark objects
        dmin = store["args"][1] if False else params["size_nm"][0]
        objs, nall, mad = orig(a, px, dmin, 400.0, False, 1e9)
        print("   all-class objects (round+rod) %d" % len(objs))
        # skill's own returned positions against ALL true particles (any class)
        pos = out.get("positions_nm", [])
        used, tp_all = set(), 0
        dists = []
        for (x, y), dd_ in zip(pos, out.get("diameters_nm", [])):
            best, bi = 1e9, -1
            for i, p in enumerate(ps):
                dd = math.hypot(p["x_nm"] - (x + ox), p["y_nm"] - (y + oy))
                if dd < best:
                    best, bi = dd, i
            dists.append(round(best))
            if bi >= 0 and best <= 0.5 * ps[bi]["equivalent_diameter_nm"] + 5:
                tp_all += 1
        print("   returned %d; within tolerance of ANY true particle: %d; nearest-true distances (nm) %s" % (len(pos), tp_all, sorted(dists)[:40]))
        wanted = [p for p in ps if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
                  and params["aspect"][0] <= ((p["size_nm"]["L"] / max(p["size_nm"].get("d", 1.0), 1e-6)) if "L" in p["size_nm"] else 1.0) <= params["aspect"][1]]
        print("   true wanted diameters", sorted(round(float(p["equivalent_diameter_nm"])) for p in wanted)[:50])
        print("   returned diameters   ", sorted(round(d_) for d_ in out.get("diameters_nm", [])), "aspects", sorted(round(x_, 1) for x_ in out.get("aspects", [])))
        Pm = np.array(out.get("axes_matrix_P", [[1, 0], [0, 1]]))
        cands = {"-P^T q": lambda q: -px * (Pm.T @ q), "+P^T q": lambda q: px * (Pm.T @ q),
                 "-P q": lambda q: -px * (Pm @ q), "+P q": lambda q: px * (Pm @ q),
                 "-P^T q swap": lambda q: -px * (Pm.T @ q[::-1]), "+P^T q swap": lambda q: px * (Pm.T @ q[::-1])}
        for name, fn in cands.items():
            found = []
            for (cr, cc, dn, asp) in objs:
                q0 = np.array([cr - (n - 1) / 2.0, cc - (n - 1) / 2.0])
                X = fn(q0)
                found.append((cx + X[0], cy + X[1], dn))
            used, tp = set(), 0
            for x, y, dn in found:
                best, bi = 1e9, -1
                for i, p in enumerate(ps):
                    if i in used:
                        continue
                    dd = math.hypot(p["x_nm"] - x, p["y_nm"] - y)
                    if dd <= 0.5 * p["equivalent_diameter_nm"] + 5 and dd < best:
                        best, bi = dd, i
                if bi >= 0:
                    used.add(bi); tp += 1
            print("   transform %-14s: matched %d of %d detections (true all-class in view %d)" % (name, tp, len(found), len(ps)))
        print("   P", Pm.tolist())
        # systematic offset: histogram of (true - detection) difference vectors, true frame, within 250 nm
        T = np.array([[p["x_nm"], p["y_nm"]] for p in ps])
        det_xy, det_r = [], []
        for (cr, cc, dn, asp) in objs:
            q0 = np.array([cr - (n - 1) / 2.0, cc - (n - 1) / 2.0])
            X = -px * (Pm.T @ q0)
            det_xy.append([cx + X[0], cy + X[1]]); det_r.append(np.hypot(*X))
        det_xy, det_r = np.array(det_xy), np.array(det_r)
        for lab_, sel in (("all", det_r >= 0), ("r<1500", det_r < 1500), ("r>1500", det_r >= 1500)):
            diffs = []
            for xy in det_xy[sel]:
                dd = T - xy
                k = np.hypot(dd[:, 0], dd[:, 1]) < 250
                diffs.extend(dd[k].tolist())
            diffs = np.array(diffs)
            if len(diffs) == 0:
                continue
            H, xe, ye = np.histogram2d(diffs[:, 0], diffs[:, 1], bins=np.arange(-250, 251, 20))
            i, j = np.unravel_index(np.argmax(H), H.shape)
            print("   offset hist %-7s n_det %d: peak at (%.0f, %.0f) nm, count %d vs median bin %.1f" % (lab_, int(sel.sum()), xe[i] + 10, ye[j] + 10, H[i, j], np.median(H)))
        print("   true centre", cx, cy, "px", px, "n", n)
        np.save("<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/t3diag_%d.npy" % seed, a.astype(np.float32))
