import sys, math, importlib.util, itertools, numpy as np
D = "results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
P = "results/factory_runs/1218-022232_find_particles_A/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk1", P); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
cfgs = {403: ([40, 120], [3, 50]), 79: ([40, 120], [1, 1.6])}
pxw = 3.49041504
for s, (size, asp) in cfgs.items():
    W = np.load(D + "W_%d.npy" % s); T = np.load(D + "T_%d.npy" % s); C = np.load(D + "C_%d.npy" % s)
    sel = T[(T[:, 2] >= size[0]) & (T[:, 2] <= size[1]) & (T[:, 3] >= asp[0]) & (T[:, 3] <= asp[1])]
    keep, n = S._detect(W, pxw, size, asp)
    print(s, "wanted", len(sel), "detected", len(keep), "all blobs", n)
    ks = np.array([[k[0], k[1]] for k in keep]); q = (ks - 1024) * pxw
    best = (0,)
    for fl in (1, -1):
        for th in np.arange(0, 360, 0.5):
            t = np.deg2rad(th)
            R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.diag([1, fl])
            X = C + q @ R.T
            d = np.hypot(X[:, None, 0] - sel[None, :, 0], X[:, None, 1] - sel[None, :, 1])
            tp = (d <= 0.5 * sel[None, :, 2] + 5).any(1).sum()
            if tp > best[0]: best = (tp, fl, th, R)
    print(" best", best[:3])
    R = best[3]; X = C + q @ R.T
    d = np.hypot(X[:, None, 0] - sel[None, :, 0], X[:, None, 1] - sel[None, :, 1])
    print(" nearest dist stats for detections", np.round(np.sort(d.min(1)), 0)[:40])
    # recall: unmatched wanted
    dm = d.min(0); print(" wanted missed", (dm > 0.5 * sel[:, 2] + 5).sum(), "sizes of missed", np.round(sel[dm > 0.5 * sel[:, 2] + 5][:, 2:], 0)[:15].tolist())
