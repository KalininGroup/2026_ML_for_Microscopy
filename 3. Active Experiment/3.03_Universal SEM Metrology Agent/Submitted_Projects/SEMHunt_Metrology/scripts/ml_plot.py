"""Plot the curves of an npz file (name -> (n, 2) array) into a PNG. Run with: uv run --with matplotlib."""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = np.load(sys.argv[1])
fig, ax = plt.subplots(1, 1, figsize=(11, 6))
for k in d.files:
    a = d[k]; ax.plot(a[:, 0], a[:, 1], label=k, lw=1)
ax.legend(fontsize=7); ax.grid(alpha=0.3)
if len(sys.argv) > 3: ax.set_xlim(*map(float, sys.argv[3].split(",")))
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=85)
