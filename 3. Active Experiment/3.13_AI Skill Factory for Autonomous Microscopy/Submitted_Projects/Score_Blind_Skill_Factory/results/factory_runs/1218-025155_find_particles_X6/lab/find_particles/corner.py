import numpy as np
LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
t = np.load(LAB + 'e3_seed354_tiles.npz')['tiles'].astype(float)
a = t[0]
med = np.median(a)
print('median', med)
for name, sl in (('tl', (slice(0, 40), slice(0, 40))), ('tr', (slice(0, 40), slice(-40, None))), ('bl', (slice(-40, None), slice(0, 40))),
                 ('br', (slice(-40, None), slice(-40, None))), ('centre', (slice(500, 540), slice(500, 540)))):
    print(name, a[sl].mean() / med)
n = a.shape[0]
yy, xx = np.indices(a.shape)
r = np.hypot(yy - (n - 1) / 2, xx - (n - 1) / 2)
for r0 in (0, 300, 450, 500, 550, 600, 650, 700, 724):
    m = (r >= r0) & (r < r0 + 25)
    print('r', r0, a[m].mean() / med if m.any() else None)
