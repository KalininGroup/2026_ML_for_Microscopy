import sys
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
for s in sys.argv[1:]:
    z = np.load(LAB + "exp4_seed%s.npz" % s, allow_pickle=True)
    det, mj, P, params, sh = z['det'], z['mj'], z['P'], z['params'], z['shapes']
    lo, hi, alo, ahi = params
    want = (P[:, 2] >= lo) & (P[:, 2] <= hi) & (P[:, 3] >= alo) & (P[:, 3] <= ahi)
    det_of = {}
    for i, j in enumerate(mj):
        if j >= 0:
            det_of.setdefault(j, []).append(i)
    detected = np.array([j in det_of for j in range(len(P))])
    # nearest neighbour distance between true particles centre-to-centre relative to sum of radii
    xy = P[:, :2]
    r = P[:, 2] / 2
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    np.fill_diagonal(d, 1e9)
    gap = d - (r[:, None] + r[None, :])
    ming = gap.min(1)
    nn = d.min(1)
    print("=== seed", s)
    for name, sel in [("wanted detected", want & detected), ("wanted missed", want & ~detected)]:
        print(" %-16s n %3d  min gap to neighbour (nm) p10/50/90 %s   eqd p10/50/90 %s  nn-dist %s" % (
            name, sel.sum(), np.round(np.percentile(ming[sel], [10, 50, 90]), 0),
            np.round(np.percentile(P[sel, 2], [10, 50, 90]), 0), np.round(np.percentile(nn[sel], [10, 50, 90]), 0)))
    # fraction touching/overlapping (gap < 5nm)
    for g in (0, 10, 30, 100):
        sel = ming < g
        print("  gap<%3d: n %4d detected %.2f   (gap>=: n %4d detected %.2f)" % (g, sel.sum(), detected[sel].mean(), (~sel).sum(), detected[~sel].mean()))
    # detection rate vs shape for all
    for k in sorted(set(sh)):
        sel = sh == k
        print("  shape %s all: n %d detected %.2f" % (k, sel.sum(), detected[sel].mean()))
    # position of missed ones: histogram on a 4x4 grid
    x0, x1 = xy[:, 0].min(), xy[:, 0].max(); y0, y1 = xy[:, 1].min(), xy[:, 1].max()
    gx = np.minimum(((xy[:, 0] - x0) / (x1 - x0 + 1e-9) * 6).astype(int), 5)
    gy = np.minimum(((xy[:, 1] - y0) / (y1 - y0 + 1e-9) * 6).astype(int), 5)
    print("  detection rate on 6x6 grid (rows=y, cols=x):")
    for iy in range(6):
        print("   " + " ".join("%.2f(%3d)" % (detected[(gx == ix) & (gy == iy)].mean(), ((gx == ix) & (gy == iy)).sum()) for ix in range(6)))
