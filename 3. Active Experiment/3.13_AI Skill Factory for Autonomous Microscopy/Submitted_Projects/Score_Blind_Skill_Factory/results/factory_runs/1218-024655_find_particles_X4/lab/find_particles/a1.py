import sys
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
np.set_printoptions(linewidth=200, suppress=True, precision=1)
for s in sys.argv[1:]:
    z = np.load(LAB + "e1_seed%s.npz" % s, allow_pickle=True)
    dets, T, shapes, mats, params, pos, cxy = z["dets"], z["truth"], z["shapes"], z["mats"], z["params"], z["pos"], z["cxy"]
    lo, hi, alo, ahi = params
    cx, cy = cxy
    rng = np.random.default_rng(int(s)); sx = rng.uniform(-2e-6, 2e-6) * 1e9; sy = rng.uniform(-2e-6, 2e-6) * 1e9
    off = np.array([cx - sx, cy - sy])
    dets = dets.copy(); dets[:, 0] += off[0]; dets[:, 1] += off[1]
    pos = pos + off
    inbox = (np.abs(T[:, 0] - cx) <= 3000) & (np.abs(T[:, 1] - cy) <= 3000)
    want = inbox & (T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= alo) & (T[:, 3] <= ahi)
    print("=== seed", s, "n true wanted", want.sum(), "dets", len(dets), "returned", len(pos))
    print(" shapes in box:", {k: int((inbox & (shapes == k)).sum()) for k in set(shapes)})
    print(" wanted shapes:", {k: int((want & (shapes == k)).sum()) for k in set(shapes)}, " mats", {k: int((want & (mats == k)).sum()) for k in set(mats)})
    # rod d, L of wanted
    w = np.nonzero(want)[0]
    print(" wanted rods d p10/50/90", np.percentile(T[w, 4], [10, 50, 90]), "L", np.percentile(T[w, 5], [10, 50, 90]), "eqd", np.percentile(T[w, 2], [10, 50, 90]), "asp", np.percentile(T[w, 3], [10, 50, 90]))
    # detection per wanted: nearest detection
    print(" wanted rods: idx x y | d L eqd asp | nearest det: dist, eqd_est, asp_est, dA, L, W, dark")
    nmiss = 0; ndet = 0
    rows = []
    for j in w:
        dd = np.hypot(dets[:, 0] - T[j, 0], dets[:, 1] - T[j, 1])
        i = int(np.argmin(dd))
        tol = 0.5 * T[j, 2] + 5
        hit = dd[i] <= max(tol, 0)
        # also near (within L/2)
        near = dd[i] <= max(tol, 0.5 * T[j, 5] + 5)
        rows.append((j, hit, near, dd[i], dets[i]))
        if hit: ndet += 1
        else: nmiss += 1
    print(" wanted detected(within tol) %d missed %d" % (ndet, nmiss))
    for (j, hit, near, d, det) in rows:
        print("  %3d (%7.0f,%7.0f) d %5.1f L %6.1f eqd %5.1f asp %5.1f | %s dist %6.1f | est eqd %5.1f asp %5.1f dA %5.1f L %6.1f W %5.1f dark %5.1f  %s" % (
            j, T[j, 0] - cx, T[j, 1] - cy, T[j, 4], T[j, 5], T[j, 2], T[j, 3], "HIT " if hit else ("near" if near else "miss"), d, det[2], det[3], det[5], det[6], det[7], det[8], mats[j]))
    # of returned: what truth is nearest
    print(" returned positions: nearest true particle (any) shape / eqd / asp")
    ret_info = []
    for p in pos:
        dd = np.hypot(T[:, 0] - p[0], T[:, 1] - p[1])
        j = int(np.argmin(dd))
        ret_info.append((shapes[j], T[j, 2], T[j, 3], dd[j], want[j]))
    from collections import Counter
    c = Counter()
    for sh, e, a, d, wt in ret_info:
        c[(sh, "wanted" if wt else "other", "close" if d <= 0.5 * e + 5 else "far")] += 1
    for k, v in sorted(c.items()): print("   ", k, v)
