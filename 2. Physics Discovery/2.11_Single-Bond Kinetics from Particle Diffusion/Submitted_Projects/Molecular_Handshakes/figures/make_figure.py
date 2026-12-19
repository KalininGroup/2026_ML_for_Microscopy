"""Figure for the 2-page summary: (a) mobility ladder, (b) one track truth vs model, (c) fluctuation memory."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"
DATA_ROOT = Path(__import__("os").environ.get("BONDKIN_DATA", ROOT / "data/public"))  # organiser data (Zenodo 24957323)
PUB = DATA_ROOT
plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"], "mathtext.fontset": "cm", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titlesize": 9.5, "axes.titleweight": "normal", "axes.titlelocation": "left"})
cm = plt.get_cmap("viridis_r", 6); bc = lambda n: cm((np.asarray(n) - 0.5) / 6)
TDN = pd.read_csv(RES / "examples_true_Dn.csv"); KR = pd.read_csv(RES / "examples_kinetics_recovery.csv")
ACF = pd.read_csv(RES / "fcs_acf_examples.csv"); FK = pd.read_csv(RES / "fcs_examples_kinetics.csv")
A = float(KR.alpha_fit.mean())
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.25), gridspec_kw=dict(width_ratios=[1, 1.5, 1.1]))
n = np.arange(1, 7); nn = np.linspace(1, 6, 100)
ax[0].plot(nn, 1 / nn, "--", color="0.6", lw=1, label=r"$1/n$")
ax[0].plot(nn, 1 / (1 + A * (nn - 1)), color="#257de0", lw=1.8, label=rf"$1/(1+\alpha(n-1))$")
for _, r in TDN.iterrows(): ax[0].scatter(n, [r[f"D{k}/D1"] for k in n], s=22, c=bc(n), zorder=3, edgecolors="white", linewidths=0.4)
ax[0].set(xlabel=r"bond number $n$", ylabel=r"$D_n/D_1$", ylim=(0, 1.05), title="(a)"); ax[0].legend(fontsize=8)
d = pd.read_parquet(PUB / "examples_bonds/tracks/8PXAOX.parquet"); tr = d[d.track_id == 63]
dec = RES / "decoded_v2/8PXAOX_N6_hmm.parquet"
m = pd.read_parquet(dec); m = m[m.track_id == 63].set_index("frame")
w = tr[(tr.t_s >= 300) & (tr.t_s < 900)]
ax[1].step(w.t_s, w.bonds, where="post", color="0.45", lw=0.9, label="truth")
ax[1].step(w.t_s, m.reindex(w.frame.values)["median"].values + 0.06, where="post", color="#257de0", lw=1.3, label="model (from motion)")
ax[1].set(xlabel="time (s)", ylabel="bonds", ylim=(0.5, 7.4), yticks=range(1, 7), title="(b)"); ax[1].legend(fontsize=8, loc="upper left", ncol=2)
for c3, (mv, g) in zip(["#257de0", "#f47230", "#00b894"], ACF.groupby("movie_id", sort=False)):
    g = g[g.lag >= 1]; ax[2].plot(g.lag, g.acf, ".", ms=1.2, color=c3, alpha=0.5); ax[2].plot(g.lag, g.fit, color=c3, lw=1.5)
ax[2].set(xlim=(0, 300), xlabel=r"lag $\tau$ (s)", ylabel=r"$C_{r^2}(\tau)$", title="(c)")
fig.tight_layout(pad=0.4); fig.savefig(Path(__file__).parent / "figure_paper.png", dpi=300)
print("decoded file:", dec)
