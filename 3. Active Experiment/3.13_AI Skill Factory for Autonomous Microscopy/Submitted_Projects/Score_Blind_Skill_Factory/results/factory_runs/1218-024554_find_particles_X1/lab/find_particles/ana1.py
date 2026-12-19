import pickle
import sys
import math
import numpy as np

LAB = "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
for seed in [int(s) for s in sys.argv[1:]]:
    r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    ox, oy = r["truth"]["offset_nm"]
    ps = r["particles"]
    P = np.array([[p["x_nm"] - ox, p["y_nm"] - oy, float(p["equivalent_diameter_nm"])] for p in ps])
    asp = np.array([(p["size_nm"]["L"] / max(p["size_nm"].get("d", 1), 1e-6)) if "L" in p["size_nm"] else 1.0 for p in ps])
    mat = np.array([p["material"] + "/" + p["shape"] for p in ps])
    cx, cy = r["truth"]["centre_nm"]
    inbox = (np.abs(P[:, 0] - cx) <= 3000) & (np.abs(P[:, 1] - cy) <= 3000)
    wanted = inbox & (P[:, 2] >= 40) & (P[:, 2] <= 120) & (asp >= 1) & (asp <= 1.6)
    print("seed", seed, "n particles", len(ps), "inbox", inbox.sum(), "wanted", wanted.sum())
    import collections
    print(" materials in box:", collections.Counter(mat[inbox]))
    print(" materials wanted:", collections.Counter(mat[wanted]))
    print(" D quantiles of all in box:", np.percentile(P[inbox, 2], [5, 25, 50, 75, 95, 99]))
    det = np.array(r["out"]["detections"])  # x,y,eqd,asp,de,eqlo,eqhi,alo,ahi
    print(" n det", len(det), " found/pos", len(r["out"]["positions_nm"]))
    # match detections to nearest particle in box (any)
    rows = []
    for d in det:
        dist = np.hypot(P[:, 0] - d[0], P[:, 1] - d[1])
        tol = 0.5 * P[:, 2] + 5
        cand = np.where(dist <= tol)[0]
        if len(cand):
            j = cand[np.argmin(dist[cand] / tol[cand])]
            rows.append((d[2], d[3], P[j, 2], asp[j], mat[j], bool(wanted[j])))
        else:
            rows.append((d[2], d[3], None, None, "none", False))
    mats = sorted(set(x[4] for x in rows))
    for mt in mats:
        sel = [x for x in rows if x[4] == mt]
        if mt == "none":
            e = np.array([x[0] for x in sel]); print(" %-14s n=%d est eqd quantiles %s" % (mt, len(sel), np.percentile(e, [10, 50, 90]).round(1)))
            continue
        e = np.array([x[0] for x in sel]); t = np.array([x[2] for x in sel])
        print(" %-14s n=%d  est-true median %.1f  ratio median %.2f  corr %.2f  true D med %.0f" % (mt, len(sel), np.median(e - t), np.median(e / t), np.corrcoef(e, t)[0, 1] if len(sel) > 2 else 0, np.median(t)))
    # how many particles in box detected at all (any detection within tol)
    dd = det
    hit = np.zeros(len(P), bool)
    for i in np.where(inbox)[0]:
        dist = np.hypot(dd[:, 0] - P[i, 0], dd[:, 1] - P[i, 1])
        hit[i] = (dist <= 0.5 * P[i, 2] + 5).any()
    for mt in sorted(set(mat[inbox])):
        s = inbox & (mat == mt)
        print("  detect rate %-14s n=%d hit %.2f   (wanted n=%d hit %.2f)" % (mt, s.sum(), hit[s].mean(), (s & wanted).sum(), hit[s & wanted].mean() if (s & wanted).sum() else 0))
    # wanted: detected but est out of window?
    sel = np.where(wanted)[0]
    est_for = {}
    for i in sel:
        dist = np.hypot(dd[:, 0] - P[i, 0], dd[:, 1] - P[i, 1])
        ok = np.where(dist <= 0.5 * P[i, 2] + 5)[0]
        est_for[i] = (dd[ok[np.argmin(dist[ok])]] if len(ok) else None)
    nd = sum(v is not None for v in est_for.values())
    print(" wanted detected:", nd, "of", len(sel))
    ratio = [(est_for[i][2] / P[i, 2], P[i, 2], est_for[i][3], mat[i]) for i in sel if est_for[i] is not None]
    ratio = np.array([(a, b, c) for a, b, c, _ in ratio])
    print(" est/true for wanted: median %.2f p10 %.2f p90 %.2f ; est asp median %.2f" % (np.median(ratio[:, 0]), np.percentile(ratio[:, 0], 10), np.percentile(ratio[:, 0], 90), np.median(ratio[:, 2])))
    # by true D bin
    for lo, hi in [(40, 55), (55, 75), (75, 120)]:
        s = (ratio[:, 1] >= lo) & (ratio[:, 1] < hi)
        if s.sum():
            print("   true D %d-%d: n=%d est/true median %.2f p10 %.2f p90 %.2f" % (lo, hi, s.sum(), np.median(ratio[s, 0]), np.percentile(ratio[s, 0], 10), np.percentile(ratio[s, 0], 90)))
