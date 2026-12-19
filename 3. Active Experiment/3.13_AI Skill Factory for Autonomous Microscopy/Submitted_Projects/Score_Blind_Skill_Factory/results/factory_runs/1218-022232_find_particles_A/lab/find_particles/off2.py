import numpy as np, math, itertools
from scipy import ndimage as ndi
from skimage import measure
D = "results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
for seed in (403, 79):
    z = np.load(D + f"tile_{seed}.npz"); d = z["d"]; px = float(z["px"]); P = z["P"]
    g = ndi.gaussian_filter(d, 1.5); r = g - ndi.gaussian_filter(d, 30)
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    lab = measure.label(ndi.binary_opening(r < -4 * mad))
    B = np.array([[rp.centroid[1] - 512, rp.centroid[0] - 512] for rp in measure.regionprops(lab) if rp.area >= 8]) * px
    T = P[(P[:, 2] > 25)][:, :2]
    T = T[(abs(T[:, 0]) < 1500) & (abs(T[:, 1]) < 1500)]
    print("seed", seed, "blobs", len(B), "truth(>25nm) in tile", len(T))
    best = []
    for sw in (0, 1):
        for sx in (1, -1):
            for sy in (1, -1):
                Bt = B[:, ::-1] if sw else B
                Bt = Bt * [sx, sy]
                # offset histogram
                dv = (T[None, :, :] - Bt[:, None, :]).reshape(-1, 2)
                H, xe, ye = np.histogram2d(dv[:, 0], dv[:, 1], bins=[np.arange(-3000, 3001, 25)] * 2)
                i = np.unravel_index(np.argmax(H), H.shape)
                best.append((H.max(), sw, sx, sy, xe[i[0]], ye[i[1]]))
    for b in sorted(best, reverse=True)[:4]:
        print("  peak", b)
