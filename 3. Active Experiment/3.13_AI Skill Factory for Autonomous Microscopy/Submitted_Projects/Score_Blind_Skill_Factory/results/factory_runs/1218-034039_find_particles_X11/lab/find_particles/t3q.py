import numpy as np, json, sys, math
L = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
seed = int(sys.argv[1])
z = np.load(L + 'h3_seed%d.npz' % seed, allow_pickle=True)
tr = json.loads(str(z['truth'])); out = json.loads(str(z['out'])); params = json.loads(str(z['params']))
lo, hi = params['size_nm']; alo, ahi = params['aspect']
T = [t for t in tr if lo <= t['d'] <= hi and alo <= t['asp'] <= ahi]
Ta = np.array([[t['x'], t['y'], t['d']] for t in T])
poses = np.array(out['tile_poses_nm'])
sel = np.array(out['positions_nm'])
tile_idx = np.array([int(np.argmin(np.hypot(poses[:, 0] - x, poses[:, 1] - y))) for x, y in sel])
R = 700; B = 12
for k in range(len(poses)):
    P = sel[tile_idx == k]
    Tk = Ta[np.hypot(Ta[:, 0] - poses[k, 0], Ta[:, 1] - poses[k, 1]) < 2600]
    H = np.zeros((2 * R // B + 2, 2 * R // B + 2))
    for x, y in P:
        dx = Tk[:, 0] - x; dy = Tk[:, 1] - y
        m = (np.abs(dx) < R) & (np.abs(dy) < R)
        ix = ((dx[m] + R) // B).astype(int); iy = ((dy[m] + R) // B).astype(int)
        np.add.at(H, (iy, ix), 1)
    from scipy import ndimage as ndi
    Hs = ndi.uniform_filter(H, 2) * 4
    i = np.unravel_index(np.argmax(Hs), Hs.shape)
    print('tile %d: n_sel %d, peak offset (truth-det) dx=%d dy=%d, peak count %.1f vs median %.2f, p99 %.1f' % (k, len(P), i[1] * B - R + B / 2, i[0] * B - R + B / 2, Hs[i], np.median(Hs), np.percentile(Hs, 99)))
