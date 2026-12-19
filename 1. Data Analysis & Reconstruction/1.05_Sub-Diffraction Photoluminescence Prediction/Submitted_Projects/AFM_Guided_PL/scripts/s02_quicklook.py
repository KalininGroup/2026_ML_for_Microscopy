import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import igor2.binarywave as bw

# --- settings ---
D = "data/"
OUT = "fig/f01_quicklook.png"

# --- load ---
topo = np.load(D + "topo.npy")
tfp = np.load(D + "tfp.npy")
shift = np.load(D + "shift.npy")
pl = np.load(D + "PL_brightness_ROI.npy")
raw = np.loadtxt(D + "PL_brightness_raw.txt")
w705 = bw.load(D + "wrinkle705.ibw")["wave"]["wData"]
kp = bw.load(D + "wrinkle_region_kpfm.ibw")["wave"]["wData"]

# --- flatten topo with a plane fit so wrinkles are visible ---
yy, xx = np.mgrid[0:topo.shape[0], 0:topo.shape[1]]
A = np.c_[xx.ravel(), yy.ravel(), np.ones(xx.size)]
coef = np.linalg.lstsq(A, topo.ravel(), rcond=None)[0]
topo_f = (topo - (A @ coef).reshape(topo.shape)) * 1e9

# --- panels: (title, image) ---
panels = [
    ("topo.npy (plane-flattened, nm)", topo_f),
    ("tfp.npy (s)", tfp),
    ("shift.npy (Hz)", shift),
    ("PL_brightness_ROI (22x40)", pl),
    ("PL_brightness_raw (90x90, 45 um)", raw),
    ("wrinkle705 ch0 (Height)", w705[:, :, 0].T),
    ("wrinkle705 ch1", w705[:, :, 1].T),
    ("wrinkle705 ch2", w705[:, :, 2].T),
    ("wrinkle705 ch3", w705[:, :, 3].T),
    ("KPFM Height 20x20 um", kp[:, :, 0].T),
    ("KPFM Phase", kp[:, :, 2].T),
    ("KPFM Potential", kp[:, :, 3].T),
]

# --- plot ---
fig, axs = plt.subplots(3, 4, figsize=(18, 11))
for ax, (title, img) in zip(axs.ravel(), panels):
    lo, hi = np.percentile(img, [1, 99])
    im = ax.imshow(img, origin="lower", vmin=lo, vmax=hi, cmap="viridis")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.7)
fig.tight_layout()
fig.savefig(OUT, dpi=80)
print("saved", OUT)
