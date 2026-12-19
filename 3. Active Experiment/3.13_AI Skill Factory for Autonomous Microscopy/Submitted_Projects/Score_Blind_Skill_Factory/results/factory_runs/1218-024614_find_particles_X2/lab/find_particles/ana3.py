"""Coverage analysis: where are the tiles in the stage frame and are the missed wanted rods outside the tiles?"""
import sys, pickle, math, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', 'results/factory_runs/1218-024614_find_particles_X2/loop1/find_particles/try1/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
for seed in (273, 189):
    D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); P = D['params']; tr = D['truth']
    tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
    x0, y0 = D['x0y0']; px = D['px']; pxn = px * 1e9; n = 1024
    res = D['res']
    R = np.array(res['image_to_stage']).T  # Rimg
    # recompute offsets as in _analyse
    idx = {t["ij"]: k for k, t in enumerate(tiles)}
    eqs = []
    for k, t in enumerate(tiles):
        i, j = t["ij"]
        for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
            if nb in idx:
                s, pk, ncc = mod._shift(t["x"], tiles[idx[nb]]["x"])
                if pk > 8 and ncc > 0.1:
                    eqs.append((k, idx[nb], -s, ncc))
    N = len(tiles)
    A = np.zeros((len(eqs) * 2 + 2, N * 2)); b = np.zeros(len(eqs) * 2 + 2)
    for e, (k, l, s, wt) in enumerate(eqs):
        for c in range(2):
            A[2 * e + c, 2 * l + c] = wt; A[2 * e + c, 2 * k + c] = -wt; b[2 * e + c] = wt * s[c]
    A[-2, 0] = 1; A[-1, 1] = 1
    off, *_ = np.linalg.lstsq(A, b, rcond=None); off = off.reshape(N, 2)
    cen = []
    c0 = (off[0] + (n - 1) / 2.0) * pxn @ R.T
    for k, t in enumerate(tiles):
        v = (off[k] + 0.0) * pxn @ R.T   # offset of tile origin (row, col)=(0,0)... centre = origin + (n-1)/2
        c = (off[k] + (n - 1) / 2.0) * pxn @ R.T
        c = c - c0
        cen.append(c)
        print(seed, t['ij'], 'centre (stage nm rel. to tile0 centre): (%.0f, %.0f)' % (c[0], c[1]))
    # coverage of wanted rods
    want = [t for t in tr if P['size_nm'][0] <= t['d'] <= P['size_nm'][1] and P['aspect'][0] <= t['a'] <= P['aspect'][1]]
    det = np.array(res['detections'])
    xs = np.array([w['x'] for w in want]); ys = np.array([w['y'] for w in want])
    # rel. position to tile0 centre
    rel = np.stack([xs - x0 * 1e9, ys - y0 * 1e9], 1)
    inside = np.zeros(len(want), bool)
    for k, c in enumerate(cen):
        # pixel coordinates in tile k
        # stage vector v -> image vector (row, col) = v @ Rimg^-1 ; here Rimg.T used above as v = pix @ R.T => pix = v @ inv(R.T)
        pix = (rel - c) @ np.linalg.inv(R.T) / pxn + (n - 1) / 2.0
        ok = (pix[:, 0] > 10) & (pix[:, 0] < n - 11) & (pix[:, 1] > 10) & (pix[:, 1] < n - 11)
        inside |= ok
    dist = np.array([np.hypot(det[:, 0] - w['x'], det[:, 1] - w['y']).min() for w in want])
    miss = dist > 0.5 * np.array([w['d'] for w in want]) + 5
    print(seed, 'wanted', len(want), 'inside any tile', int(inside.sum()), 'missed total', int(miss.sum()), 'missed & outside', int((miss & ~inside).sum()))
    print('  rel x range of wanted', rel[:, 0].min(), rel[:, 0].max(), ' y', rel[:, 1].min(), rel[:, 1].max())
    # left/right/bottom/top strip miss rates
    for name, sel in (('x<-2500', rel[:, 0] < -2500), ('x>2500', rel[:, 0] > 2500), ('y<-2500', rel[:, 1] < -2500), ('y>2500', rel[:, 1] > 2500), ('central', (np.abs(rel) < 2500).all(1))):
        print('  ', name, 'n', int(sel.sum()), 'miss rate', round(float(miss[sel].mean()), 2) if sel.sum() else None, 'outside', int((~inside[sel]).sum()))
