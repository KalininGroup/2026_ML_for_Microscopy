"""overlay wanted truth rods on the centre tile of seed 273 (stored), crop a region, mark matched/missed."""
import pickle, math, importlib.util
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('sk2', 'results/factory_runs/1218-024614_find_particles_X2/loop2/find_particles/try2/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = 273
D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); P = D['params']; tr = D['truth']
print(D.keys(), P, len(tr), tr[0])
res = D['res']; print({k: v for k, v in res.items() if k not in ('detections', 'positions_nm')})
x0, y0 = D['x0y0']; px = D['px']; pxn = px * 1e9; n = 1024
R = np.array(res['image_to_stage']).T
img = np.asarray(D['tiles'][0][1], dtype=np.float64)
want = [t for t in tr if P['size_nm'][0] <= t['d'] <= P['size_nm'][1] and P['aspect'][0] <= t['a'] <= P['aspect'][1]]
rel = np.array([[w['x'] - x0 * 1e9, w['y'] - y0 * 1e9] for w in want])
pix = rel @ np.linalg.inv(R.T) / pxn + (n - 1) / 2.0
dets = mod._detect(img, px)
print('tile0 detections', len(dets))
dd = np.array([[d[0], d[1]] for d in dets])
fig, ax = plt.subplots(1, 2, figsize=(18, 9))
for a_, (r0, r1, c0, c1) in zip(ax, [(100, 600, 100, 600), (400, 900, 400, 900)]):
    a_.imshow(img, cmap='gray', vmin=-0.05, vmax=0.05)
    a_.set_xlim(c0, c1); a_.set_ylim(r1, r0)
    for p, w in zip(pix, want):
        a_.add_patch(plt.Circle((p[1], p[0]), 0.5 * w['d'] / pxn + 6, fill=False, color='lime', lw=0.8))
    a_.plot(dd[:, 1], dd[:, 0], 'r+', ms=7)
plt.tight_layout(); plt.savefig(LAB + 't3_view.png', dpi=70)
