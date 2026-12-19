"""offline: run try1 _detect + _classify on saved tile 0 and compare with truth."""
import sys, importlib.util
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t1", "results/factory_runs/1218-024655_find_particles_X4/loop2/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
M = np.array([[0.9941, -0.1085], [0.1085, 0.9941]])
pxn = 2.936
allrows = []
for s in [int(a) for a in sys.argv[1:]]:
    z = np.load(LAB + "e1_seed%d.npz" % s, allow_pickle=True)
    T, shapes, params, cxy, tiles = z["truth"], z["shapes"], z["params"], z["cxy"], z["tiles"]
    rng = np.random.default_rng(s); sx = rng.uniform(-2e-6, 2e-6) * 1e9; sy = rng.uniform(-2e-6, 2e-6) * 1e9
    off = np.array([cxy[0] - sx, cxy[1] - sy])
    lo, hi, alo, ahi = params
    want = (T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= alo) & (T[:, 3] <= ahi)
    dets = mod._detect(tiles[0].astype(float), 2.93603e-9)
    n = 1024
    # wanted truth inside tile 0 (with 10 px margin)
    tin = []
    for j in range(len(T)):
        v = np.array([T[j, 0] - sx - off[0], T[j, 1] - sy - off[1]]) / pxn
        p = v @ np.linalg.inv(M)
        r, c = p[0] + 511.5, p[1] + 511.5
        tin.append((r, c))
    tin = np.array(tin)
    inside = (tin[:, 0] > 10) & (tin[:, 0] < n - 11) & (tin[:, 1] > 10) & (tin[:, 1] < n - 11)
    nw = (want & inside).sum()
    tp = 0; ret = 0; fp = 0
    rows = []
    for d in dets:
        r, c = d[0], d[1]
        if min(r, c, n - 1 - r, n - 1 - c) < 10:
            continue
        ca = mod._classify(*d[2:])
        pos = np.array([r - 511.5, c - 511.5]) * pxn @ M.T
        # true coords in the stage frame of tile 0
        X = np.array([sx, sy]) + off + (np.array([r, c]) - 511.5) @ M * pxn
        dd = np.hypot(T[:, 0] - X[0], T[:, 1] - X[1])
        j = int(np.argmin(dd))
        istp = bool(dd[j] <= 0.5 * T[j, 2] + 5 and want[j])
        if ca is None:
            passed = False
            eqd = a = np.nan
        else:
            eqd, a = ca
            passed = (lo / mod.SIZE_SCATTER <= eqd <= hi * mod.SIZE_SCATTER) and (alo <= a <= ahi)
        rows.append((s, d[2], d[3], d[4], d[5], d[6], eqd, a, passed, istp, shapes[j], T[j, 2], ca is None))
    rows = np.array(rows, dtype=object)
    allrows.append(rows)
    P = rows[:, 8].astype(bool); TPm = rows[:, 9].astype(bool)
    print("seed", s, "wanted in tile0", nw, "dets", len(rows), "returned", P.sum(), "TP", (P & TPm).sum(), "matched wanted (any det)", (TPm).sum())
    # elongated raw detections: aspect L/W > 1.6 by solidity: TP vs not
    el = np.array([r[1] / max(r[3], 1e-6) > 1.6 for r in rows]) if False else np.array([r[2] / max(r[3], 1e-6) > 1.6 for r in rows])
    sol = rows[:, 5].astype(float)
    print("  elongated dets", el.sum(), " solidity of TP-wanted:", np.round(np.sort(sol[el & TPm]), 2))
    print("  solidity of non-TP elongated returned-or-not (est eqd>=36):", np.round(np.sort(sol[el & ~TPm & (rows[:, 6].astype(float) >= 36)]), 2))
