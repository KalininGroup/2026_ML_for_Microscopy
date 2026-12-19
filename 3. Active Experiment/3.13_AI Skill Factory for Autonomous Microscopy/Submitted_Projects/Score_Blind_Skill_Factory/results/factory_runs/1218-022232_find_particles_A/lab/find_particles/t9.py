import numpy as np
from scipy import ndimage as ndi
D = "results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
px = 3.49041504
cfgs = {403: ([40, 120], [3, 50], -1, 83.5), 79: ([40, 120], [1, 1.6], -1, 83.5)}
for s, (size, asp, fl, th) in cfgs.items():
    W = np.load(D + "W_%d.npy" % s); T = np.load(D + "T_%d.npy" % s); C = np.load(D + "C_%d.npy" % s)
    sel = T[(T[:, 2] >= size[0]) & (T[:, 2] <= size[1]) & (T[:, 3] >= asp[0]) & (T[:, 3] <= asp[1])]
    t = np.deg2rad(th); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.diag([1, fl])
    q = (sel[:, :2] - C) @ np.linalg.inv(R).T / px + 1024   # pixel (col,row)
    for sg in (2.5, 4.0, 6.0):
        g = ndi.gaussian_filter(W, sg) - ndi.gaussian_filter(W, 40)
        mad = np.median(np.abs(g - np.median(g))) * 1.4826
        z = g / mad
        zm = ndi.minimum_filter(z, 7)
        vals = []
        for (cx, cy), d in zip(q, sel[:, 2]):
            ix, iy = int(round(cx)), int(round(cy))
            if abs(ix-1024)<450 and abs(iy-1024)<450: vals.append((zm[iy, ix], d))
        v = np.array(vals)
        print(s, "sigma", sg, "n in field", len(v), "z at wanted: pct10/50/90", np.percentile(v[:, 0], [10, 50, 90]).round(1), "bg min-z pct", np.percentile(zm, [1, 5, 50]).round(1))
    print(" first wanted (px, size, z@1.5):", np.round(q[:5], 0).tolist(), sel[:5, 2].round(0).tolist())
