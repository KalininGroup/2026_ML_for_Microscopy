"""Experiment 4: where do the wanted 40-120 nm rods go in try1? Dump every candidate (also those cut by l > 360 nm)
and compare against the true wanted rods (development only)."""
import sys, json, math, importlib.util, pickle
import numpy as np
from scipy.spatial import cKDTree
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-054043_find_particles_X19/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skd", LAB + "skill_dbg.py")
skd = importlib.util.module_from_spec(spec); spec.loader.exec_module(skd)


def qparams(seed):
    rng = np.random.default_rng(seed)
    rng.uniform(-2e-6, 2e-6); rng.uniform(-2e-6, 2e-6)
    lo = float(rng.choice([10, 20, 40])); asp = [1.0, 1.6] if rng.uniform() < 0.5 else [3.0, 50.0]
    return [lo, lo * 3], asp

other = [s for s in range(1, 120) if qparams(s) == ([40.0, 120.0], [3.0, 50.0]) and s != 56][:1]
SEEDS = [56] + other
print("seeds", SEEDS)
sk = bench()
out = {}
with twin(slot=21) as port:
    m = sk.connect(port)
    for SEED in SEEDS:
        params, truth = sk.prepare(m, "find_particles", SEED)
        res = skd.run(m, debug=True, **params)
        ok, chk = sk.check(m, "find_particles", params, truth, res)
        print("SEED", SEED, ok, chk, "images", res["n_images"], "cov", res["coverage"], "seconds", res["seconds"])
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
        ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        print("particle keys", list(ps[0].keys()), ps[0]["size_nm"])
        want = [p for p in ps if 40 <= p["equivalent_diameter_nm"] <= 120 and sk._aspect(p) >= 3]
        det = np.array(res["detections"])  # x, y, eqd, a, de, area, l, w, fill, depth
        dxy = np.stack([det[:, 0] + ox, det[:, 1] + oy], 1)
        tr = cKDTree(dxy)
        P = np.array([[p["x_nm"], p["y_nm"]] for p in ps]); trp = cKDTree(P)
        rows = []
        for p in want:
            tol = 0.5 * p["equivalent_diameter_nm"] + 5
            dd, ii = tr.query([p["x_nm"], p["y_nm"]], k=1)
            nnd = trp.query([p["x_nm"], p["y_nm"]], k=2)[0][1]
            L = p["size_nm"]["L"]; d = p["size_nm"]["d"]; D = p["equivalent_diameter_nm"]
            near = tr.query_ball_point([p["x_nm"], p["y_nm"]], 0.7 * L + 20)
            if dd <= tol:
                r = det[ii]
                rows.append((D, L, d, nnd, 1, r[2], r[3], r[6], r[7], r[4], r[8], dd, len(near)))
            else:
                rows.append((D, L, d, nnd, 0, 0, 0, 0, 0, 0, 0, dd, len(near)))
        R = np.array(rows)
        out[SEED] = dict(R=R, det=det, res_pos=np.array(res["positions_nm"]), off=(ox, oy))
        det_ok = R[:, 4] == 1
        print(" wanted", len(want), "has detection within tol", int(det_ok.sum()))
        a = R[det_ok]
        L_cut = 360
        print(" detected, but l>360 (cut):", int((a[:, 7] > L_cut).sum()))
        inwin = (a[:, 5] >= 40) & (a[:, 5] <= 120) & (a[:, 6] >= 3 / 1.2) & (a[:, 7] <= L_cut)
        print(" detected and passes window:", int(inwin.sum()))
        print(" detected but D<40:", int((a[:, 5] < 40).sum()), "D>120:", int((a[:, 5] > 120).sum()),
              "aspect<2.5:", int((a[:, 6] < 2.5).sum()))
        print(" measured/true D median %.3f p10 %.3f p90 %.3f" % (np.median(a[:, 5] / a[:, 0]), *np.percentile(a[:, 5] / a[:, 0], [10, 90])))
        print(" measured l / true L median %.3f ; w / d median %.3f" % (np.median(a[:, 7] / a[:, 1]), np.median(a[:, 8] / a[:, 2])))
        print(" per matched-wanted: D_true L d | D_meas aspect_meas l w")
        for r in a[np.argsort(a[:, 0])]:
            print("   D %.0f L %.0f d %.1f nn %.0f | meas D %.0f a %.1f l %.0f w %.0f fill %.2f" % (r[0], r[1], r[2], r[3], r[5], r[6], r[7], r[8], r[10]))
        miss = R[~det_ok]
        print(" undetected:", len(miss))
        for r in miss[np.argsort(miss[:, 0])]:
            print("   D %.0f L %.0f d %.1f nn %.0f nearest det %.0f nm, n det within 0.7L+20: %d" % (r[0], r[1], r[2], r[3], r[11], r[12]))
        # false positives
        pos = np.array(res["positions_nm"]) + np.array([ox, oy])
        W = np.array([[p["x_nm"], p["y_nm"]] for p in want]); trw = cKDTree(W)
        fp = []
        for q in pos:
            dd, ii = trw.query(q)
            if dd > 0.5 * want[ii]["equivalent_diameter_nm"] + 5:
                dp, jp = trp.query(q)
                pp = ps[jp]
                fp.append((dp, pp["population"], pp["equivalent_diameter_nm"], sk._aspect(pp), pp["size_nm"].get("L", 0), pp["size_nm"].get("d", 0)))
        print(" false positives", len(fp))
        for f in fp:
            print("    nearest true particle at %.0f nm: %s D %.0f aspect %.1f L %.0f d %.1f" % f)
pickle.dump(out, open(LAB + "exp4.pkl", "wb"))
