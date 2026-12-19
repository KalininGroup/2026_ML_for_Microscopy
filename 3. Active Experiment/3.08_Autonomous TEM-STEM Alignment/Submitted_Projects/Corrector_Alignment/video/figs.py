# turn run outputs into one-panel figures for the video: assets/fig_NAME.png
# rerun after new results. sizes are ~1:1 so they fill one column of a scene
import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mickit.scope import AFM

A = Path(__file__).resolve().parent / "assets"
A.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 16, "font.family": "Calibri"})

afm = AFM()
lines = [-1.5e-6, 0.0, 1.5e-6]


def mismatch(I):
    e = [np.mean(np.abs(afm.line(c, I=I, trace="forward")[0] - afm.line(c, I=I, trace="backward")[0]))
         for c in lines]
    return np.mean(e) * 1e9


# mismatch vs gain
I = np.logspace(np.log10(0.2), np.log10(60), 20)
m = [mismatch(i) for i in I]
fig, ax = plt.subplots(figsize=(6, 5))
ax.semilogx(I, m, "o-", color="#1f6f8b")
ax.axvline(21.8, color="#d9822b", ls="--")
ax.set_xlabel("integral gain I")
ax.set_ylabel("trace/retrace mismatch (nm)")
ax.text(23, max(m) * 0.9, "BO pick\nI = 21.8", color="#d9822b")
fig.tight_layout()
fig.savefig(A / "fig_gain_curve.png", dpi=150)
plt.close(fig)

# low gain vs tuned gain images
fig, ax = plt.subplots(1, 2, figsize=(8, 4.3))
for a, g in zip(ax, [0.2, 21.8]):
    a.imshow(afm.scan(I=g)[0].T * 1e9, cmap="cividis", origin="lower", extent=[0, 5, 0, 5])
    a.set_title(f"I = {g}")
    a.set_xlabel("x (µm)")
ax[0].set_ylabel("y (µm)")
fig.tight_layout()
fig.savefig(A / "fig_scans.png", dpi=150)
plt.close(fig)

# one line, trace vs retrace, at low and tuned gain
fig, ax = plt.subplots(figsize=(6, 5))
x = np.linspace(0, 5, 256)
for g, c in [(0.5, "#b03a2e"), (21.8, "#1f6f8b")]:
    f = afm.line(0.0, I=g, trace="forward")[0].ravel() * 1e9
    b = afm.line(0.0, I=g, trace="backward")[0].ravel() * 1e9
    ax.plot(x, f, color=c, label=f"I = {g}, trace")
    ax.plot(x, b, color=c, ls=":", label=f"I = {g}, retrace")
ax.set_xlabel("x (µm)")
ax.set_ylabel("height (nm)")
ax.legend(fontsize=12)
fig.tight_layout()
fig.savefig(A / "fig_trace.png", dpi=150)
plt.close(fig)
print("figures in", A)
