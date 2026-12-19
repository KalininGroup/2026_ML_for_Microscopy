import pickle, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
seed = 273
D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); P = D['params']; tr = D['truth']
det = np.array(D['res']['detections'])
I2S = np.array(D['res']['image_to_stage']); px = D['px'] * 1e9
x0, y0 = [v * 1e9 for v in D['x0y0']]
ij, img = D['tiles'][0]
want = [t for t in tr if P['size_nm'][0] <= t['d'] <= P['size_nm'][1] and P['aspect'][0] <= t['a'] <= P['aspect'][1]]
inv = np.linalg.inv(I2S)
def topix(x, y):
    v = np.array([x - x0, y - y0]); p = v @ inv / px
    return p[0] + 511.5, p[1] + 511.5
fig, axs = plt.subplots(1, 2, figsize=(16, 8))
r0, c0 = 150, 150; S = 400
for ax in axs:
    ax.imshow(img[r0:r0 + S, c0:c0 + S], cmap='gray', vmin=-0.15, vmax=0.15, extent=(c0, c0 + S, r0 + S, r0))
for t in tr:
    r, c = topix(t['x'], t['y'])
    if r0 <= r < r0 + S and c0 <= c < c0 + S:
        isw = t in want
        axs[0].plot(c, r, 'o', mfc='none', mec='lime' if isw else 'cyan', ms=14 if isw else 8, mew=1.2)
for d in det:
    r, c = topix(d[0], d[1])
    if r0 <= r < r0 + S and c0 <= c < c0 + S:
        axs[1].plot(c, r, 'x', color='red', ms=8)
axs[0].set_title('truth: green wanted, cyan other (seed %d, tile 0)' % seed)
axs[1].set_title('skill detections (all, before window)')
plt.tight_layout(); plt.savefig(LAB + 'view1.png', dpi=70)
print('px nm', px, 'I2S', I2S)
