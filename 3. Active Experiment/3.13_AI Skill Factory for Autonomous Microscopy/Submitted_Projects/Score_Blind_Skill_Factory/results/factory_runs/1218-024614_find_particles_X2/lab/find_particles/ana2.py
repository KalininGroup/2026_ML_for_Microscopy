import pickle, numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
for seed in (273, 189):
    D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); P = D['params']; tr = D['truth']
    det = np.array(D['res']['detections'])
    want = [t for t in tr if P['size_nm'][0] <= t['d'] <= P['size_nm'][1] and P['aspect'][0] <= t['a'] <= P['aspect'][1]]
    dist = []; pos = []
    for t in want:
        dd = np.hypot(det[:, 0] - t['x'], det[:, 1] - t['y']); dist.append(dd.min()); pos.append((t['x'], t['y']))
    dist = np.array(dist); pos = np.array(pos)
    print(seed, 'hist of nearest det distance (nm):', np.histogram(dist, bins=[0, 5, 10, 16, 25, 35, 50, 80, 200, 1e4])[0])
    miss = dist > 35
    bx = np.linspace(pos[:, 0].min(), pos[:, 0].max() + 1, 5); by = np.linspace(pos[:, 1].min(), pos[:, 1].max() + 1, 5)
    H1, _, _ = np.histogram2d(pos[miss, 0], pos[miss, 1], bins=[bx, by])
    H2, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=[bx, by])
    print(' missed fraction by region (rows x bins, cols y bins):')
    print((H1 / np.maximum(H2, 1)).round(2))
    print(' links', D['res']['links'], 'n_tiles', D['res']['n_tiles'])
    print(' x range', pos[:, 0].min(), pos[:, 0].max(), 'y range', pos[:, 1].min(), pos[:, 1].max(), 'det x', det[:, 0].min(), det[:, 0].max(), 'det y', det[:, 1].min(), det[:, 1].max())
