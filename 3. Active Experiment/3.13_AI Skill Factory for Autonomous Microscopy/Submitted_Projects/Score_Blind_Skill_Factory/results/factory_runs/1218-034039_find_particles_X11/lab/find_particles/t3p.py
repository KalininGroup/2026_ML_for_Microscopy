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
def count(P, sx, sy):
    used = set(); tp = 0
    for x, y in P:
        dd = np.hypot(Ta[:, 0] - (x + sx), Ta[:, 1] - (y + sy)); i = int(np.argmin(dd))
        if dd[i] <= 0.5 * Ta[i, 2] + 5 and i not in used:
            used.add(i); tp += 1
    return tp
for k in range(len(poses)):
    P = sel[tile_idx == k]
    c0 = count(P, 0, 0)
    best = (c0, 0, 0)
    for sx in range(-240, 241, 8):
        for sy in range(-240, 241, 8):
            c = count(P, sx, sy)
            if c > best[0]:
                best = (c, sx, sy)
    print('tile %d n=%d zero-shift matches %d  best %d at shift (%d,%d) nm' % (k, len(P), c0, *best))
