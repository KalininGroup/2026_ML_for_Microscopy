import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
LAB = "<repo>/results/factory_runs/1218-024655_find_printcles_X4/lab/find_particles/".replace("printcles", "particles")
fig, axs = plt.subplots(2, 4, figsize=(20, 10))
for row, name in enumerate(("g2_s48_df3.3_ex4.npy", "g2_s201_df3.3_ex4.npy")):
    d = np.load(LAB + name).astype(np.float64)
    print(name, d.shape, d.mean())
    bg = ndi.gaussian_filter(d, 40)
    x = d / np.maximum(bg, 1e-9) - 1.0
    s = ndi.gaussian_filter(x, 1.0)
    r = s - ndi.gaussian_filter(s, 12)
    res = {}
    for lag in (2, 3, 5):
        cr = r[:, :-lag] * r[:, lag:]
        cc = r[:-lag, :] * r[lag:, :]
        c = np.zeros_like(r)
        c[:, :-lag] += cr; c[:-lag, :] += cc
        # robust: clip heavy tails from particles
        lim = 3 * np.median(np.abs(c))
        c = np.clip(c, -lim * 4, lim * 4)
        res[lag] = ndi.gaussian_filter(c, 10)
        print("  lag", lag, "percentiles 1,10,50,90,99:", np.percentile(res[lag], [1, 10, 50, 90, 99]))
    # variance of the low-passed image (sigma 2) in the window: film grain is correlated at 2-6 px
    s2 = ndi.gaussian_filter(x, 2.0) - ndi.gaussian_filter(x, 12)
    v2 = ndi.gaussian_filter(np.clip(s2 * s2, 0, 9 * np.median(s2 * s2)), 10)
    print("  v2 percentiles 1,10,50,90,99:", np.percentile(v2, [1, 10, 50, 90, 99]))
    axs[row, 0].imshow(x, cmap="gray", vmin=-0.02, vmax=0.02); axs[row, 0].set_title(name)
    axs[row, 1].imshow(res[2], cmap="viridis"); axs[row, 1].set_title("lag2 cov")
    axs[row, 2].imshow(res[3], cmap="viridis"); axs[row, 2].set_title("lag3 cov")
    axs[row, 3].imshow(v2, cmap="viridis"); axs[row, 3].set_title("var of sigma2 band")
plt.tight_layout(); plt.savefig(LAB + "b4.png", dpi=50)
