import numpy as np, importlib.util, sys
spec = importlib.util.spec_from_file_location("s", "<repo>/results/factory_runs/1218-022232_find_particles_A/loop3/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
d = np.load(LAB + "e10_d.npy"); T = np.load(LAB + "e10_T.npy"); c = np.load(LAB + "e10_c.npy")
px = 3.4904
g = S._prep(d)
th = np.radians(-6)
A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
q = ((T[:, :2] - c)[:, ::-1] / px) @ A.T + 1024   # (col,row)
size = [20.0, 60.0]
for sigma in (3.0, 3.5, 4.0):
    S.DET_SIGMA = sigma
    bl, raw = S._detect(g, px, size, [1, 1.6])
    B = np.array([[b[0], b[1], b[2], b[3], b[4]] for b in bl])
    inT = T[:, 2] > 0
    tol = 0.5 * T[:, 2] / px + 5 / px
    hit = np.zeros(len(B), bool); ted = np.zeros(len(B));
    for i, b in enumerate(B):
        dd = np.hypot(q[:, 0] - b[0], q[:, 1] - b[1])
        j = np.argmin(dd)
        if dd[j] <= tol[j]:
            hit[i] = True; ted[i] = T[j, 2]
    print("sigma", sigma, "blobs", len(B), "hit", hit.sum(), "hit frac", hit.mean())
    print("  hit: meas ed pct", np.percentile(B[hit, 2], [10, 50, 90]), "true ed pct", np.percentile(ted[hit], [10, 50, 90]))
    print("  miss: meas ed pct", np.percentile(B[~hit, 2], [10, 50, 90]), " asp med hit/miss", np.median(B[hit, 3]), np.median(B[~hit, 3]))
    for lo, hi in ((0, 15), (15, 20), (20, 30), (30, 45), (45, 70), (70, 200)):
        k = (B[:, 2] >= lo) & (B[:, 2] < hi)
        print("   meas", lo, hi, k.sum(), "hit frac", hit[k].mean() if k.any() else None)
