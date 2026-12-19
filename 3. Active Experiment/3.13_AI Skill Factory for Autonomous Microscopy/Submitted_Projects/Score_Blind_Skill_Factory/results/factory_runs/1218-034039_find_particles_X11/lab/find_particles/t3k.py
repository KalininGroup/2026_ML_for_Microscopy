import numpy as np, json, sys, math
L = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
for seed in (2, 135, 392):
    z = np.load(L + 'h2_seed%d.npz' % seed, allow_pickle=True)
    tr = json.loads(str(z['truth'])); out = json.loads(str(z['out']))
    det = np.array(out['all_detections'])      # x, y, d, asp, z
    T = np.array([[t['x'], t['y'], t['d']] for t in tr])
    big = det[(det[:, 4] > 12) & (det[:, 2] > 25)]
    print('seed', seed, 'strong detections', len(big), 'truth', len(T))
    # nearest truth within 80 nm
    pairs = []
    for d_ in big:
        dd = np.hypot(T[:, 0] - d_[0], T[:, 1] - d_[1])
        i = int(np.argmin(dd))
        if dd[i] < 80:
            pairs.append((d_[0], d_[1], T[i, 0], T[i, 1]))
    P = np.array(pairs)
    print('  pairs within 80 nm', len(P))
    if len(P) > 10:
        # robust affine fit truth = A det + b
        X = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
        for it in range(4):
            sol, *_ = np.linalg.lstsq(X, P[:, 2:4], rcond=None)
            res = P[:, 2:4] - X @ sol
            r = np.hypot(res[:, 0], res[:, 1])
            keep = r < max(3 * np.median(r), 15)
            X, P = X[keep], P[keep]
        A = sol[:2].T; b = sol[2]
        print('  n used', len(P), 'A', np.round(A, 4).tolist(), 'b', np.round(b, 1), 'residual median %.1f nm' % np.median(r[keep]))
        th = math.degrees(math.atan2(A[1, 0], A[0, 0]))
        print('  rotation of correction %.2f deg, scales %.3f %.3f' % (th, np.linalg.norm(A[:, 0]), np.linalg.norm(A[:, 1])))
        # spatial pattern of residual vs position (identity)
        r0 = P[:, 2:4] - P[:, 0:2]
        print('  identity residual mean', np.round(r0.mean(axis=0), 1), 'std', np.round(r0.std(axis=0), 1))
