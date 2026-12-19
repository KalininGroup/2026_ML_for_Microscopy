import importlib.util, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
exec(open("results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/l4_focana.py").read().split("for r in D[\"res\"]:")[0])
k = int(sys.argv[3]) if len(sys.argv) > 3 else 3
r = D["res"][k]
d, px = r["img"].astype(float), r["px"]
fl = mod._flat(d, px)
found = mod._detect(d, px, lo, hi, asp, {}, flat=fl)
cnt, lab, nw, nm = classify(found, r["centre"], px)
cen = np.array(r["centre"]); n = 1024
rel = (A @ (T[:, :2] - cen).T).T / px + (n - 1) / 2.0
rr = fl[0]
col = {"match": "lime"}
fig, axs = plt.subplots(1, 2, figsize=(16, 8))
x0, y0, w = int(sys.argv[4]) if len(sys.argv) > 4 else 100, int(sys.argv[5]) if len(sys.argv) > 5 else 100, 300
for ax, show in zip(axs, (False, True)):
    ax.imshow(rr[y0:y0 + w, x0:x0 + w], cmap="gray", vmin=-0.08, vmax=0.08, extent=(x0, x0 + w, y0 + w, y0))
    if show:
        for j in range(len(T)):
            if x0 < rel[j, 0] < x0 + w and y0 < rel[j, 1] < y0 + w:
                c = "cyan" if want[j] else ("yellow" if P[j]["shape"] == "cube" else "magenta")
                ax.add_patch(plt.Circle((rel[j, 0], rel[j, 1]), 0.5 * T[j, 2] / px, fill=False, ec=c, lw=1))
        for f, l in zip(found, lab):
            if x0 < f[0] < x0 + w and y0 < f[1] < y0 + w:
                ax.plot(f[0], f[1], "x", color="lime" if l == "match" else "red", ms=8)
    ax.set_title("%s defocus off %d; cyan=wanted rod, yellow=cube, magenta=other; x=det (green match)" % ("truth" if show else "image", r["off"]))
plt.tight_layout()
plt.savefig(LAB + "l4_view_%d_%d_%d_%d.png" % (seed, k, x0, y0), dpi=60)
