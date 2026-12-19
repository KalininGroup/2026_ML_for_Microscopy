import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from spheres import fuse, segment, disks, render
from dff import depth
from pathlib import Path
SP = str(Path(__file__).resolve().parent / "scratch")   # stacks written by collect.py
fig, ax = plt.subplots(2, 4, figsize=(20, 8.5))
for row, (t, sd, mag) in enumerate([("S2-a", 5, 40000), ("S2-b", 3, 80000)]):
    d = np.load(f"{SP}/stack_{t}_{sd}_r3.npz"); st, wds, WD0 = d["stack"], d["wds"], float(d["WD0"])
    ht = -(d["wd_true"] - d["wd_offset"] - WD0) * 1e6; px = 1003.4e-3 / mag / 2048 * 1e6
    o = np.argsort(wds); st, wds = st[o], wds[o]
    img, k = fuse(st); m, th = segment(img); m, _ = segment(img, thr=0.85 * th); ds = disks(m)
    wd, _, _ = depth(st, wds, 1.0, 63, "gauss"); hdff = -(wd - WD0) * 1e6
    H = render(ht.shape, ds, px, lambda y, x: np.percentile(ht, 30) + 0 * y)
    e_dff = hdff - ht; e_dff -= e_dff.mean(); e = H - ht; e -= e.mean()
    vmin, vmax = np.percentile(ht, 1), np.percentile(ht, 99.9)
    ax[row, 0].imshow(img, cmap="gray"); ax[row, 0].set_title(f"{t} seed {sd}: all-in-focus (fused)")
    ax[row, 1].imshow(ht, vmin=vmin, vmax=vmax); ax[row, 1].set_title("true height (um)")
    ax[row, 2].imshow(hdff, vmin=vmin, vmax=vmax); ax[row, 2].set_title("depth from focus, 63 px windows\nRMS %.0f nm" % (np.sqrt((e_dff ** 2).mean()) * 1e3))
    im = ax[row, 3].imshow(H, vmin=vmin, vmax=vmax); ax[row, 3].set_title("ours: segmentation + resting spheres\nRMS %.0f nm" % (np.sqrt((e ** 2).mean()) * 1e3))
    plt.colorbar(im, ax=ax[row, 3])
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig("s2_heights.png", dpi=80)
