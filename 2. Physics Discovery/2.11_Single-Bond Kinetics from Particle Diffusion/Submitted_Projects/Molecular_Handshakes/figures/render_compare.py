"""Side-by-side movie: true bond counts (organiser labels) vs bond counts our model reads from motion alone.
    python -I figures/render_compare.py
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection
ROOT = Path(__file__).resolve().parents[1]; OUT = Path(__file__).resolve().parent
DATA_ROOT = Path(__import__("os").environ.get("BONDKIN_DATA", ROOT / "data/public"))  # organiser data (Zenodo 24957323)
PUB = DATA_ROOT
M = "8PXAOX"; NMAX, STEP, TRAIL = 6, 4, 40
cmap = plt.get_cmap("viridis_r", NMAX)
d = pd.read_parquet(PUB / f"examples_bonds/tracks/{M}.parquet")
# improved decoder (D and rate mixture, posterior median; integer bond counts), as in summary/make_figure.py
m = pd.read_parquet(ROOT / f"results/decoded_v2/{M}_N6_hmm.parquet")[["track_id", "frame", "median"]].rename(columns={"median": "model"})
d = d.merge(m, on=["track_id", "frame"], how="left").sort_values(["track_id", "frame"])
print("unmatched rows:", int(d.model.isna().sum()))
d["model"] = d.model.fillna(1).astype(int)
WHOLE = np.mean(np.abs(d.bonds - d.model) <= 1); EXACT = np.mean(d.bonds == d.model)
print(f"{M}: exact {EXACT:.4f}, within1 {WHOLE:.4f}")
fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="black")
axs = [fig.add_axes([0.03, 0.08, 0.44, 0.78]), fig.add_axes([0.53, 0.08, 0.44, 0.78])]
heads = ["TRUTH  (hidden in the experiment)", "OUR MODEL  (from motion alone)"]
arts = []
for ax, h in zip(axs, heads):
    ax.set_facecolor("black"); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#444444")
    ax.set_title(h, color="white", fontsize=16, weight="bold")
    lc = LineCollection([], linewidths=1.2); ax.add_collection(lc)
    sc = ax.scatter([], [], s=14, c=[], cmap=cmap, vmin=0.5, vmax=NMAX + 0.5)
    arts.append((lc, sc))
txt = fig.text(0.5, 0.94, "", color="white", ha="center", fontsize=15)
for k in range(1, NMAX + 1):
    fig.text(0.36 + 0.05 * k, 0.025, f"■ {k}", color=cmap((k - 0.5) / NMAX), fontsize=15, ha="center")
fig.text(0.36, 0.025, "bonds:", color="white", fontsize=15, ha="right")
w = FFMpegWriter(fps=25, bitrate=3000)
byf = {f: g for f, g in d.groupby("frame")}
with w.saving(fig, OUT / "truth_vs_model.mp4", dpi=100):
    for f in range(0, int(d.frame.max()) + 1, STEP):
        win = d[(d.frame > f - TRAIL) & (d.frame <= f)]
        for (lc, sc), colname in zip(arts, ["bonds", "model"]):
            segs, cols = [], []
            for _, g in win.groupby("track_id"):
                if len(g) > 1:
                    p = g[["x_um", "y_um"]].to_numpy(); segs += list(np.stack([p[:-1], p[1:]], 1)); cols += list(g[colname].to_numpy()[1:])
            lc.set_segments(segs); lc.set_color(cmap((np.array(cols) - 0.5) / NMAX) if cols else [])
            now = byf.get(f)
            if now is not None: sc.set_offsets(now[["x_um", "y_um"]].to_numpy()); sc.set_array(now[colname].to_numpy())
        now = byf.get(f)
        if now is not None and len(now):
            agree = np.mean(np.abs(now.bonds - now.model) <= 1)
            txt.set_text(f"t = {f:4d} s    phages: {len(now)}    within ±1 bond: {100*agree:.0f} % now, {100*WHOLE:.1f} % whole movie {M}")
        if f == 2000: fig.savefig(OUT / "truth_vs_model_still.png", facecolor="black")
        w.grab_frame()
print("ok")
