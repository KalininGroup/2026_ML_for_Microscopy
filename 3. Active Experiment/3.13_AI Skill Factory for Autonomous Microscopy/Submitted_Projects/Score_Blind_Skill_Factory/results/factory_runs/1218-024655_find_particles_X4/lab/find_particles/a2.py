import sys
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
np.set_printoptions(linewidth=200, suppress=True, precision=1)
for s in sys.argv[1:]:
    z = np.load(LAB + "e1_seed%s.npz" % s, allow_pickle=True)
    dets, T, shapes, params, pos, cxy = z["dets"], z["truth"], z["shapes"], z["params"], z["pos"], z["cxy"]
    lo, hi, alo, ahi = params
    rng = np.random.default_rng(int(s)); sx = rng.uniform(-2e-6, 2e-6) * 1e9; sy = rng.uniform(-2e-6, 2e-6) * 1e9
    off = np.array([cxy[0] - sx, cxy[1] - sy])
    D = dets.copy(); D[:, :2] += off
    want = (T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= alo) & (T[:, 3] <= ahi)
    print("=== seed", s)
    # passing detections = those with est eqd in window and asp in window
    ok = (D[:, 2] >= lo) & (D[:, 2] <= hi) & (D[:, 3] >= alo) & (D[:, 3] <= ahi) & (np.abs(dets[:, 0]) < 3000)
    print(" passing dets", ok.sum())
    for i in np.nonzero(ok)[0]:
        dd = np.hypot(T[:, 0] - D[i, 0], T[:, 1] - D[i, 1])
        j = int(np.argmin(dd))
        tp = dd[j] <= 0.5 * T[j, 2] + 5 and want[j]
        if tp:
            continue
        print("  FP at (%6.0f,%6.0f) est eqd %5.1f asp %4.1f dA %5.1f L %6.1f W %5.1f dark %5.1f | nearest true %s eqd %5.1f asp %4.1f d %5.1f L %5.1f dist %5.1f" % (
            dets[i, 0], dets[i, 1], D[i, 2], D[i, 3], D[i, 5], D[i, 6], D[i, 7], D[i, 8], shapes[j], T[j, 2], T[j, 3], T[j, 4], T[j, 5], dd[j]))
