"""Experiment 3: thin-rod class (40-120 nm, aspect 3-50). Compare try0 detections with the true wanted rods."""
import sys, json, math, importlib.util, pickle
import numpy as np
from scipy.spatial import cKDTree
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-054043_find_particles_X19/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk0", "results/factory_runs/1218-054043_find_particles_X19/loop1/find_particles/try0/skill.py")
sk0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk0)


def qparams(seed):
    rng = np.random.default_rng(seed)
    rng.uniform(-2e-6, 2e-6); rng.uniform(-2e-6, 2e-6)
    lo = float(rng.choice([10, 20, 40])); asp = [1.0, 1.6] if rng.uniform() < 0.5 else [3.0, 50.0]
    return [lo, lo * 3], asp

other = [s for s in range(1, 120) if qparams(s) == ([40.0, 120.0], [3.0, 50.0]) and s != 56][:1]
SEEDS = [56] + other
print("seeds", SEEDS)
sk = bench()
with twin(slot=21) as port:
    m = sk.connect(port)
    for SEED in SEEDS:
        params, truth = sk.prepare(m, "find_particles", SEED)
        res = sk0.run(m, debug=True, **params)
        ok, chk = sk.check(m, "find_particles", params, truth, res)
        print("SEED", SEED, ok, chk)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
        ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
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
            if dd <= tol:
                r = det[ii]
                rows.append((D, L, d, nnd, 1, r[2], r[3], r[6], r[7], r[4], r[8], dd))
            else:
                # nearest detection within 1.5 L
                near = tr.query_ball_point([p["x_nm"], p["y_nm"]], 0.8 * L)
                rows.append((D, L, d, nnd, 0, len(near), 0, 0, 0, 0, 0, dd))
        R = np.array(rows)
        det_ok = R[:, 4] == 1
        print(" wanted", len(want), "has a detection within tol", int(det_ok.sum()))
        a = R[det_ok]
        inwin = (a[:, 5] >= 40) & (a[:, 5] <= 120) & (a[:, 6] >= 3 / 1.2)
        print(" of those detected: measured D inside window and aspect ok:", int(inwin.sum()))
        print(" measured/true D: median %.3f  p10 %.3f p90 %.3f" % (np.median(a[:, 5] / a[:, 0]), *np.percentile(a[:, 5] / a[:, 0], [10, 90])))
        print(" measured l / true L: median %.3f ; measured w / true d: median %.3f" % (np.median(a[:, 7] / a[:, 1]), np.median(a[:, 8] / a[:, 2])))
        print(" measured aspect median %.2f p10 %.2f p90 %.2f" % (np.median(a[:, 6]), *np.percentile(a[:, 6], [10, 90])))
        lowD = a[:, 5] < 40
        print(" detected but measured D<40:", int(lowD.sum()), " (true D of those:", np.round(a[lowD, 0], 0), ")")
        print(" detected but aspect<2.5:", int((a[:, 6] < 2.5).sum()))
        miss = R[~det_ok]
        print(" undetected:", len(miss), " their nn distance / L:", np.round(miss[:, 3] / miss[:, 1], 2), " n detections near:", miss[:, 5])
        # false positives: returned positions not matching a wanted rod
        pos = np.array(res["positions_nm"]) + np.array([ox, oy])
        W = np.array([[p["x_nm"], p["y_nm"]] for p in want]); trw = cKDTree(W)
        fp = []
        for q in pos:
            dd, ii = trw.query(q)
            if dd > 0.5 * want[ii]["equivalent_diameter_nm"] + 5:
                dp, jp = trp.query(q)
                pp = ps[jp]
                fp.append((dp, pp["population"], pp["equivalent_diameter_nm"], sk._aspect(pp)))
        print(" false positives", len(fp))
        for f in fp:
            print("    nearest true particle at %.0f nm: %s D %.0f aspect %.1f" % f)
