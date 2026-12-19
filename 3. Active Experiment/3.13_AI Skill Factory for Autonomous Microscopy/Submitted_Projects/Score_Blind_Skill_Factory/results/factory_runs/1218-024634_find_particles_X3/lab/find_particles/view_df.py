import sys, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
OUT = "results/factory_runs/1218-024634_find_particles_X3/lab/find_particles/"
seed = int(sys.argv[1])
offs = [float(v) for v in sys.argv[2].split(",")]
r0, c0, sz = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
d = pickle.load(open(OUT + "df_seed%d.pkl" % seed, "rb"))
ser = {s["off"]: s for s in d["series"]}
fig, axs = plt.subplots(2, (len(offs) + 1) // 2, figsize=(5 * ((len(offs) + 1) // 2), 10))
for ax, o in zip(axs.ravel(), offs):
    s = ser[o]
    img = s["img"].astype(np.float64)
    x = img / np.maximum(ndi.gaussian_filter(img, 40), 1e-9) - 1
    cr = x[r0:r0 + sz, c0:c0 + sz]
    sd = cr.std()
    ax.imshow(cr, cmap="gray", vmin=-3 * sd, vmax=3 * sd)
    ax.set_title("off %.1f true_df %.0f sd %.4f" % (o, s["true_df"], sd), fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUT + "view_df_seed%d.png" % seed, dpi=70)
