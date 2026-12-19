import numpy as np, json, sys, math
L = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
seed = int(sys.argv[1])
z = np.load(L + 'h3_seed%d.npz' % seed, allow_pickle=True)
tr = json.loads(str(z['truth'])); out = json.loads(str(z['out'])); params = json.loads(str(z['params']))
lo, hi = params['size_nm']; alo, ahi = params['aspect']
T = [t for t in tr if lo <= t['d'] <= hi and alo <= t['asp'] <= ahi]
Ta = np.array([[t['x'], t['y'], t['d']] for t in T])
print('seed', seed, params, 'wanted', len(T), 'tile poses', out['tile_poses_nm'])
det = np.array(out['all_detections'])   # x, y, d, asp, z
sel = np.array(out['positions_nm'])
print('selected', len(sel), 'kept', len(det))
# displacement from selected detections to nearest wanted truth within 80 nm
vec = []
for s in sel:
    dd = np.hypot(Ta[:, 0] - s[0], Ta[:, 1] - s[1]); i = int(np.argmin(dd))
    if dd[i] < 80:
        vec.append((s[0], s[1], Ta[i, 0] - s[0], Ta[i, 1] - s[1], dd[i], Ta[i, 2]))
V = np.array(vec)
print('within 80 nm:', len(V), 'median dist %.1f' % np.median(V[:, 4]))
print('median displacement (dx,dy)', np.median(V[:, 2]), np.median(V[:, 3]))
# displacement by region (3x3 blocks in x,y)
xs = np.percentile(sel[:, 0], [33, 67]); ys = np.percentile(sel[:, 1], [33, 67])
for iy in range(3):
    row = []
    for ix in range(3):
        m_ = np.ones(len(V), bool)
        m_ &= (V[:, 0] < xs[0]) if ix == 0 else ((V[:, 0] >= xs[0]) & (V[:, 0] < xs[1]) if ix == 1 else (V[:, 0] >= xs[1]))
        m_ &= (V[:, 1] < ys[0]) if iy == 0 else ((V[:, 1] >= ys[0]) & (V[:, 1] < ys[1]) if iy == 1 else (V[:, 1] >= ys[1]))
        if m_.sum() > 3:
            row.append('(%5.0f,%5.0f) n=%2d' % (np.median(V[m_, 2]), np.median(V[m_, 3]), m_.sum()))
        else:
            row.append('   -   ')
    print('  y-block', iy, ' | '.join(row))
# also search for the best global shift / rotation: brute force on selected vs wanted
best = None
for dth in np.arange(-6, 6.01, 0.5):
    t = math.radians(dth); c, s_ = math.cos(t), math.sin(t)
    cx, cy = np.mean(sel[:, 0]), np.mean(sel[:, 1])
    rx = c * (sel[:, 0] - cx) - s_ * (sel[:, 1] - cy) + cx
    ry = s_ * (sel[:, 0] - cx) + c * (sel[:, 1] - cy) + cy
    for sx in range(-60, 61, 10):
        for sy in range(-60, 61, 10):
            tp = 0; used = set()
            for x, y in zip(rx + sx, ry + sy):
                dd = np.hypot(Ta[:, 0] - x, Ta[:, 1] - y); i = int(np.argmin(dd))
                if dd[i] <= 0.5 * Ta[i, 2] + 5 and i not in used:
                    used.add(i); tp += 1
            if best is None or tp > best[0]:
                best = (tp, dth, sx, sy)
print('best rotation/shift of selected set: matches %d at rot %.1f deg shift (%d,%d); identity matches see summary' % best)
