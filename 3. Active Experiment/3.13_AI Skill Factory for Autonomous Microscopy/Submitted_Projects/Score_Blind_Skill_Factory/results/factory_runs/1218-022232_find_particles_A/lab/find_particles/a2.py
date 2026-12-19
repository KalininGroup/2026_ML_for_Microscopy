import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
seed = sys.argv[1]
a = np.load(LAB + "img_%s_0.6.npy" % seed)
T = np.load(LAB + "truth_%s.npy" % seed)
px = 2.936
fig, ax = plt.subplots(figsize=(10, 10))
ax.imshow(a, cmap="gray", vmin=np.percentile(a, 0.5), vmax=np.percentile(a, 99.5), extent=(-1503, 1503, 1503, -1503))
ax.plot(T[:, 0], T[:, 1], "go", mfc="none", ms=8)
plt.savefig(LAB + "ov_%s.png" % seed, dpi=80)
