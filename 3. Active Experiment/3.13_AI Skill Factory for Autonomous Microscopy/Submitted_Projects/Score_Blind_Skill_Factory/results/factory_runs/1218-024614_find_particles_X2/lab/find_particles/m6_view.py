"""Loop6/try1: crops of wanted cubes (detected / not detected) from stored tiles (development only)."""
import sys, pickle, math, importlib.util
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
D = pickle.load(open(LAB + 'l4seed355.pkl', 'rb')); tr = D['truth']; par = D['params']
tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
x0, y0 = D['x0y0']; px = D['px']; pxn = px * 1e9; n = 1024
res = mod._analyse(tiles, px, n, x0, y0, par['size_nm'], par['aspect'], True)
M = np.array(res['image_to_stage'])
idx = {t['ij']: k for k, t in enumerate(tiles)}
eqs = []
for k, t in enumerate(tiles):
    i, j = t['ij']
    for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
        if nb in idx:
            s, pk, ncc = mod._shift(t['x'], tiles[idx[nb]]['x'])
            if pk > 8 and ncc > 0.1:
                eqs.append((k, idx[nb], -s, ncc))
off, _, _, _ = mod._solve_links(eqs, len(tiles))
det = np.array(res['detections'])
want = [p for p in tr if par['size_nm'][0] <= p['d'] <= par['size_nm'][1] and par['aspect'][0] <= p['a'] <= par['aspect'][1]
        and abs(p['x'] - x0 * 1e9) < 3000 and abs(p['y'] - y0 * 1e9) < 3000]
sel_nd, sel_hollow = [], []
for p in want:
    dd = np.hypot(det[:, 0] - p['x'], det[:, 1] - p['y'])
    ok = np.where(dd <= 0.5 * p['d'] + 5)[0]
    pv = np.array([p['x'] - x0 * 1e9, p['y'] - y0 * 1e9])
    pp = pv @ M.T / pxn
    best = None
    for k in range(len(tiles)):
        rc = pp + (n - 1) / 2.0 - off[k]
        if 60 < rc[0] < n - 60 and 60 < rc[1] < n - 60:
            de = min(rc[0], rc[1], n - 1 - rc[0], n - 1 - rc[1])
            if best is None or de > best[0]:
                best = (de, k, rc)
    if best is None:
        continue
    if len(ok) == 0 or det[ok[np.argmin(dd[ok])], 9] < 20:
        sel_nd.append((p, best))
    else:
        d = det[ok[np.argmin(dd[ok])]]
        if d[9] > 35 and d[14] > 0.2 and d[2] < 40:
            sel_hollow.append((p, best, d))
print(len(sel_nd), len(sel_hollow))
fig, axs = plt.subplots(4, 8, figsize=(24, 12))
for a in axs.ravel():
    a.axis('off')
def crop(a, p, best, title):
    de, k, rc = best
    r, c = int(round(rc[0])), int(round(rc[1]))
    img = tiles[k]['x'][r - 40:r + 40, c - 40:c + 40]
    a.imshow(img, cmap='gray', vmin=-0.06, vmax=0.06)
    a.set_title(title, fontsize=9)
for i, (p, best) in enumerate(sel_nd[:16]):
    crop(axs.ravel()[i], p, best, 'NOTDET d%.0f' % p['d'])
for i, (p, best, d) in enumerate(sel_hollow[:16]):
    crop(axs.ravel()[16 + i], p, best, 'HOLLOW d%.0f dA%.0f' % (p['d'], d[9]))
plt.tight_layout(); plt.savefig(LAB + 'm6_view.png', dpi=55)
