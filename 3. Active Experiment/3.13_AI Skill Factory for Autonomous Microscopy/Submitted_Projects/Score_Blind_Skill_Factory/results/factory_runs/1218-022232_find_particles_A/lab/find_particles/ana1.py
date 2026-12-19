import numpy as np
from scipy import ndimage as ndi
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
seed = 55
d = np.load(LAB + "img_%d_0.7.npy" % seed)
P = np.load(LAB + "truthP_%d.npy" % seed)
D = np.load(LAB + "truthD_%d.npy" % seed)
px = 2.936
g = ndi.gaussian_filter(d, 2) / ndi.gaussian_filter(d, 40)
print("noise", g.std(), np.percentile(g, [0.1, 1, 50]))
sel = D > 25
print("n D>25:", sel.sum(), "of", len(D))
res = []
for sw in (0, 1):
    for sx in (1, -1):
        for sy in (1, -1):
            u = P[sel, 0] if not sw else P[sel, 1]
            v = P[sel, 1] if not sw else P[sel, 0]
            c = 512 + sx * u / px
            r = 512 + sy * v / px
            ok = (c > 5) & (c < 1018) & (r > 5) & (r < 1018)
            val = ndi.map_coordinates(g, [r[ok], c[ok]], order=1).mean()
            res.append((round(val, 4), sw, sx, sy, int(ok.sum())))
for r in sorted(res):
    print(r)
