import sys, json
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = int(sys.argv[1])
n = 1024
fig, axs = plt.subplots(2, 3, figsize=(15, 10))
for ax, d in zip(axs.ravel(), [int(v) for v in sys.argv[2].split(",")]):
    img = np.load(LAB + "exp6_s%d_d%d.npy" % (seed, d)).astype(float)
    b = 8
    small = img.reshape(n // b, b, n // b, b).mean(axis=(1, 3))
    bg = ndi.zoom(ndi.gaussian_filter(ndi.median_filter(small, size=15, mode="nearest"), 2.0), b, order=1)
    c = ndi.gaussian_filter(img / bg - 1, 1.0)
    ax.imshow(c, cmap="gray", vmin=-0.02, vmax=0.02)
    ax.set_title("delta %d" % d)
plt.tight_layout()
plt.savefig(LAB + "off10_s%d.png" % seed, dpi=70)
