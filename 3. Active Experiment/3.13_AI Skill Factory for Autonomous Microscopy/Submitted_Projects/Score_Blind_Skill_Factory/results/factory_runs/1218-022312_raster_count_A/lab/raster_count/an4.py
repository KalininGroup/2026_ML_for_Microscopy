import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "<repo>/results/factory_runs/1218-022312_raster_count_A/lab/raster_count/"
seed = 140
d = np.load(OUT + "e3_%d_img.npy" % seed).astype(float)
pts = np.load(OUT + "e3_%d_truth.npy" % seed)
fig, ax = plt.subplots(1, 2, figsize=(20, 10))
c = ndi.gaussian_filter(d, 0.7)[400:650, 400:650]
for a in ax:
    a.imshow(c, cmap="gray", extent=(400, 650, 650, 400), vmin=np.percentile(c, 1), vmax=np.percentile(c, 99))
ax[1].scatter(pts[:, 0], pts[:, 1], s=pts[:, 2] ** 2 * 3, facecolors="none", edgecolors="lime")
ax[1].set_xlim(400, 650); ax[1].set_ylim(650, 400)
plt.savefig(OUT + "an4.png", dpi=50)
