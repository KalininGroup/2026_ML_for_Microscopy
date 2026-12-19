import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
fig, ax = plt.subplots(2, 3, figsize=(15, 10))
for r, name in enumerate(["f2_89_start.npy", "f2_370_start.npy"]):
    d = np.load(LAB + name).astype(float)
    n = d.shape[0]; f = 8
    small = d[:n // f * f, :n // f * f].reshape(n // f, f, n // f, f).mean(axis=(1, 3))
    bg = ndi.zoom(ndi.median_filter(small, size=9, mode="nearest"), f, order=1)
    rel = d / np.maximum(bg, 1e-3 * bg.max()) - 1.0
    hp = rel - ndi.gaussian_filter(rel, 4.0)
    e = np.sqrt(ndi.gaussian_filter(hp ** 2, 20.0))
    print(name, d.shape, "e pct 1/10/30/50/70/90/99:", np.round(np.percentile(e, [1, 10, 30, 50, 70, 90, 99]), 4))
    ax[r, 0].imshow(np.clip(rel, -0.1, 0.1), cmap="gray"); ax[r, 0].set_title(name)
    ax[r, 1].imshow(e, cmap="viridis"); ax[r, 1].set_title("local rms sigma 20")
    ax[r, 2].hist(e.ravel(), bins=100)
plt.savefig(LAB + "h2_hole.png", dpi=60)
