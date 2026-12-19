"""offline sweep on saved tile 0 (seeds 48, 201): neck cut, solidity gate and size margin."""
import sys, importlib.util, itertools
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t1", "results/factory_runs/1218-024655_find_particles_X4/loop2/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
M = np.array([[0.9941, -0.1085], [0.1085, 0.9941]])
pxn = 2.936


def build(neck):
    mod.NECK_H_PX = neck
    data = []
    for s in (48, 201):
        z = np.load(LAB + "e1_seed%d.npz" % s, allow_pickle=True)
        T, shapes, params, cxy, tiles = z["truth"], z["shapes"], z["params"], z["cxy"], z["tiles"]
        rng = np.random.default_rng(s); sx = rng.uniform(-2e-6, 2e-6) * 1e9; sy = rng.uniform(-2e-6, 2e-6) * 1e9
        off = np.array([cxy[0] - sx, cxy[1] - sy])
        lo, hi, alo, ahi = params
        want = (T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= alo) & (T[:, 3] <= ahi)
        tin = (np.stack([T[:, 0] - sx - off[0], T[:, 1] - sy - off[1]], 1) / pxn) @ np.linalg.inv(M) + 511.5
        inside = (tin[:, 0] > 10) & (tin[:, 0] < 1013) & (tin[:, 1] > 10) & (tin[:, 1] < 1013)
        nw = int((want & inside).sum())
        dets = mod._detect(tiles[0].astype(float), 2.93603e-9)
        rec = []
        for d in dets:
            r, c = d[0], d[1]
            if min(r, c, 1023 - r, 1023 - c) < 10:
                continue
            X = np.array([sx, sy]) + off + (np.array([r, c]) - 511.5) @ M * pxn
            dd = np.hypot(T[:, 0] - X[0], T[:, 1] - X[1])
            j = int(np.argmin(dd))
            istp = bool(dd[j] <= 0.5 * T[j, 2] + 5 and want[j])
            rec.append((d, istp, j))
        data.append((lo, hi, alo, ahi, nw, rec))
    return data


for neck in (1.5, 3.0, 1000.0):
    data = build(neck)
    for sol_min, scat in itertools.product([0.0, 0.85, 0.93], [1.0, 1.1, 1.2]):
        mod.SOL_MIN = sol_min
        tot = np.zeros(3)
        for (lo, hi, alo, ahi, nw, rec) in data:
            ret = tp = 0
            used = set()
            for d, istp, j in rec:
                ca = mod._classify(*d[2:])
                if ca is None:
                    continue
                eqd, a = ca
                if lo / scat <= eqd <= hi * scat and alo <= a <= ahi:
                    ret += 1
                    if istp and j not in used:
                        tp += 1; used.add(j)
            tot += [ret, tp, nw]
        ret, tp, nw = tot
        p = tp / max(ret, 1); r = tp / max(nw, 1)
        print("neck %6.1f SOL_MIN %.2f scatter %.1f: returned %3d TP %3d of wanted %3d  P %.2f R %.2f F1 %.2f" % (neck, sol_min, scat, ret, tp, nw, p, r, 2 * p * r / max(p + r, 1e-9)))
