import numpy as np
from scipy import ndimage as ndi
import imageio.v3 as iio
LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
d = np.load(LAB + "t3rec_seed270.npz")
imgs = d["imgs"].astype(float)
print(imgs.shape, [round(float(i.mean())) for i in imgs])
rel = [i / ndi.gaussian_filter(i, 60, mode="nearest") for i in imgs]
med = np.median(np.array(rel), axis=0)
sm = ndi.gaussian_filter(med, 1.5)
print("median-image smoothed: std %.5f  min %.4f max %.4f" % (sm.std(), sm.min(), sm.max()))
# per-tile smoothed image std for comparison
for i in range(3):
    s = ndi.gaussian_filter(rel[i], 1.5)
    print("tile", i, "smoothed std %.5f" % s.std(), "raw std %.5f" % rel[i].std())
def norm(a):
    lo, hi = np.percentile(a, [0.5, 99.5]); return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
iio.imwrite(LAB + "t3b2_fixed.png", np.concatenate([norm(sm), norm(ndi.gaussian_filter(rel[0], 1.5)), norm(ndi.gaussian_filter(rel[1], 1.5))], axis=1))
# row/col structure of the median image
print("col profile ptp", np.ptp(med.mean(axis=0)), "row profile ptp", np.ptp(med.mean(axis=1)))
