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
print('seed', seed, 'wanted', len(T), 'selected', len(sel))
tile_of = lambda x, y: int(np.argmin(np.hypot(poses[:, 0] - x, poses[:, 1] - y)))
used = set(); matched_by_tile = np.zeros(len(poses), int); sel_by_tile = np.zeros(len(poses), int); want_by_tile = np.zeros(len(poses), int)
for x, y in sel:
    sel_by_tile[tile_of(x, y)] += 1
    for i, q in enumerate(Ta):
        if i not in used and math.hypot(q[0] - x, q[1] - y) <= 0.5 * q[2] + 5:
            used.add(i); matched_by_tile[tile_of(x, y)] += 1; break
for q in Ta:
    want_by_tile[tile_of(q[0], q[1])] += 1
for k in range(len(poses)):
    # median displacement of nearest-wanted within 60 nm for selections of this tile
    v = []
    for x, y in sel:
        if tile_of(x, y) != k: continue
        dd = np.hypot(Ta[:, 0] - x, Ta[:, 1] - y); i = int(np.argmin(dd))
        if dd[i] < 70: v.append((Ta[i, 0] - x, Ta[i, 1] - y))
    v = np.array(v)
    print('tile', k, 'pose (%.0f,%.0f)' % tuple(poses[k]), 'wanted', want_by_tile[k], 'selected', sel_by_tile[k], 'matched', matched_by_tile[k],
          'nearby-disp median', (np.round(np.median(v, axis=0), 1).tolist() if len(v) > 2 else None), 'n', len(v))
det = np.array(out['all_detections'])
print('selected d/aspect hist: d', np.percentile(det[:, 2], [10, 50, 90]).round(1))
