"""UMAP figures and the numbers behind them: umap_plot.py FEATURES.npz OUTDIR"""
import sys, warnings
from pathlib import Path
import numpy as np, umap, matplotlib
matplotlib.use("Agg"); warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
z = dict(np.load(sys.argv[1])); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
ok = z["signal"] > 2e-3; print("patches", len(ok), "dropped as empty vacuum:", int((~ok).sum()), dict(zip(*np.unique(z["specimen"][~ok], return_counts=True))))
z = {k: v[ok] for k, v in z.items()}; S, C, FR = z["specimen"], z["source"], z["frame"]; names = sorted(set(S))
FAM = {"aC_nanocrystalline": 2, "aSiN_membrane": 2, "metallic_glass": 2, "nanotubes_on_lacey": 1, "needles_on_holey": 1}
fam = np.array([FAM.get(s, 0) for s in S]); FN = ["Particles", "Nanotubes / needles", "Amorphous films"]; COL = ["#257de0", "#f47230", "#00b894"]; INK, SUB, GREY = "#191919", "#666666", "#d4d4d4"
X = PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(z["h"]))

def knn(X, k=15):
    """k nearest patches that come from another frame (patches of one frame resemble each other anyway)."""
    _, i = NearestNeighbors(n_neighbors=min(200, len(X))).fit(X).kneighbors(X); return [[j for j in r if FR[j] != FR[a]][:k] for a, r in enumerate(i)]
N = knn(X); pur = np.array([np.mean(S[n] == S[a]) for a, n in enumerate(N)])
print("\n-- bottleneck space: share of the 15 nearest patches (other frames) that are the same specimen; chance %.2f" % (1 / len(names)))
for c in ("own", "NOMAD train", "NOMAD test"): print("  %-12s %.3f" % (c, pur[C == c].mean()))
for s in names:
    m = np.flatnonzero(S == s); o = [S[j] for a in m for j in N[a] if S[j] != s]; v = sorted(zip(*np.unique(o, return_counts=True)), key=lambda t: -t[1])[:2] if o else []
    print("  %-22s %.3f  mixed up with %s" % (s, pur[m].mean(), ", ".join("%s %.0f%%" % (a, 100 * b / (15 * len(m))) for a, b in v)))
print("\n-- own data against NOMAD (training realisations) inside one specimen: AUC of a linear classifier, 0.5 = cannot be told apart")
print("-- and NOMAD train against NOMAD test, the control")
for s in names:
    r = []
    for a, b in (("own", "NOMAD train"), ("NOMAD train", "NOMAD test")):
        m = (S == s) & ((C == a) | (C == b)); y = (C[m] == b).astype(int)
        try: p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)), X[m], y, groups=FR[m], cv=StratifiedGroupKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]; r.append(roc_auc_score(y, p))
        except Exception as e: r.append(np.nan)
    print("  %-22s own/NOMAD %.2f   NOMAD train/test %.2f" % (s, *r))
t = C == "NOMAD test"; print("\n-- NOMAD test image error (rms / signal), median: physics base -> with network")
for s in names: m = t & (S == s); print("  %-22s %.3f -> %.3f  (n=%d)" % (s, np.median(z["err_base"][m]), np.median(z["err_net"][m]), m.sum()))
_, i = NearestNeighbors(n_neighbors=15).fit(X[~t]).kneighbors(X[t]); dist = np.linalg.norm(X[t][:, None] - X[~t][i], axis=2).mean(1); print("  distance to training patches against error: Spearman %.2f over all, inside one specimen: %s" % (spearmanr(dist, z["err_net"][t])[0], " ".join("%s %.2f" % (s[:8], spearmanr(dist[S[t] == s], z["err_net"][t][S[t] == s])[0]) for s in names)))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.edgecolor": GREY, "savefig.facecolor": "white"})
def panel(a, title, sub):
    a.set_xticks([]); a.set_yticks([]); a.spines[["top", "right"]].set_visible(False); a.set_xlabel("UMAP 1", color=SUB, fontsize=9); a.set_ylabel("UMAP 2", color=SUB, fontsize=9)
    a.set_title(title + "\n", loc="left", fontsize=12, fontweight="bold"); a.text(0, 1.015, sub, transform=a.transAxes, color=SUB, fontsize=9.5)
def dots(a, U, m, c, s=13, **k): return a.scatter(*U[m].T, s=s, c=c, linewidths=0.3, edgecolors="white", **k)
def legend(a, h, l, **k): a.legend(h, l, frameon=False, fontsize=9, markerscale=2, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, handletextpad=0.1, columnspacing=1.2, **k)

U = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(X)
for nn, seed in ((10, 1), (30, 1), (80, 2)):                              # does the picture depend on the settings?
    V = umap.UMAP(n_neighbors=nn, min_dist=0.3, random_state=seed).fit_transform(X); n2 = knn(V); print("  map with n_neighbors %d seed %d: same-specimen share %.3f" % (nn, seed, np.mean([np.mean(S[n] == S[a]) for a, n in enumerate(n2)])))
o = np.random.default_rng(0).permutation(len(U)); fig, ax = plt.subplots(1, 3, figsize=(18, 6.6), gridspec_kw=dict(wspace=0.08))
panel(ax[0], "What the network sees", "each dot is one image patch, colored by type of specimen")
h = [dots(ax[0], U, fam == k, COL[k]) for k in range(3)]; legend(ax[0], h, FN)
for s, side in (("metallic_glass", 1), ("aSiN_membrane", 1), ("aC_nanocrystalline", -1)):
    u = U[S == s]; u = u[np.linalg.norm(u - np.median(u, 0), axis=1) < 4]; c = np.median(u, 0); x = u[np.abs(u[:, 1] - c[1]) < 0.5, 0]
    ax[0].annotate(s.replace("_", " "), (x.max() if side > 0 else x.min(), c[1]), xytext=(8 * side, 0), textcoords="offset points", ha="left" if side > 0 else "right", va="center", fontsize=9.5)
panel(ax[1], "Our data and NOMAD", "same map, colored by where the patch comes from")
SC = {"own": COL[0], "NOMAD train": COL[1], "NOMAD test": COL[2]}; ax[1].scatter(*U[o].T, s=13, c=[SC[c] for c in C[o]], linewidths=0.3, edgecolors="white")
legend(ax[1], [ax[1].scatter([], [], s=13, c=v) for v in SC.values()], ["Our simulations", "NOMAD, training", "NOMAD, held out"])
panel(ax[2], "Where the error is", "held-out NOMAD patches: image error after the correction")
dots(ax[2], U, ~t, "#e6e6e6", 13); cm = LinearSegmentedColormap.from_list("b", ["#cde2fb", "#257de0", "#0b2a52"]); hi = np.percentile(z["err_net"][t], 97); q = np.flatnonzero(t)[np.argsort(z["err_net"][t])]
p = ax[2].scatter(*U[q].T, s=16, c=z["err_net"][q], cmap=cm, vmin=0, vmax=hi, linewidths=0.3, edgecolors="white"); cb = fig.colorbar(p, cax=ax[2].inset_axes([0.2, -0.1, 0.6, 0.025]), orientation="horizontal", extend="max"); cb.ax.tick_params(labelsize=9, length=0); cb.set_label("rms error / signal", color=SUB, fontsize=9); cb.outline.set_visible(False)
fig.savefig(out / "umap_network.png", dpi=170, bbox_inches="tight"); plt.close(fig)
fig, ax = plt.subplots(3, 4, figsize=(14, 11.5), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.05, hspace=0.22)); ax = ax.ravel()
for a, s in zip(ax, names):
    m = S == s; a.scatter(*U[~m].T, s=6, c="#e3e3e3", linewidths=0); dots(a, U, m, COL[FAM.get(s, 0)], 12); a.set_xticks([]); a.set_yticks([]); a.spines[["top", "right"]].set_visible(False)
    a.set_title(s.replace("_", " "), loc="left", fontsize=10.5, fontweight="bold", pad=16); a.text(0, 1.02, "same specimen among neighbors: %.0f%%" % (100 * pur[m].mean()), transform=a.transAxes, color=SUB, fontsize=8.5)
ax[-1].axis("off"); ax[-1].legend([ax[-1].scatter([], [], s=40, c=c) for c in COL + ["#cfcfcf"]], FN + ["All other specimens"], frameon=False, loc="center left", fontsize=10)
fig.savefig(out / "umap_specimens.png", dpi=160, bbox_inches="tight"); plt.close(fig)

P = [z[k][t] for k in ("p_true", "p_meso", "p_base", "p_net")]; m0, s0 = P[0].mean(0), P[0].std(0) + 1e-6; P = [(v - m0) / s0 for v in P]; n = len(P[0]); VN = ["Mesoscale image (input)", "Physics base", "Physics + network"]
d = [np.linalg.norm(v - P[0], axis=1) / np.sqrt(P[0].shape[1]) for v in P[1:]]; s = S[t]
print("\n-- power spectra of held-out patches, distance to the reference of the same patch (in standard deviations per ring), median"); print("  %-22s %8s %8s %8s" % ("", "meso", "base", "network")); [print("  %-22s %8.3f %8.3f %8.3f" % (u, *[np.median(e[s == u]) for e in d])) for u in names]; print("  %-22s %8.3f %8.3f %8.3f" % ("all", *[np.median(e) for e in d]))
near = NearestNeighbors(n_neighbors=1).fit(P[0]); [print("  nearest reference patch is the right one: %-26s %.1f%%" % (a, 100 * np.mean(near.kneighbors(v)[1][:, 0] == np.arange(n)))) for a, v in zip(VN, P[1:])]
W = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(np.concatenate(P)); W = [W[i * n:(i + 1) * n] for i in range(4)]
VC = [COL[1], COL[2], COL[0]]; fig, ax = plt.subplots(1, 3, figsize=(18, 6.2), gridspec_kw=dict(wspace=0.08, width_ratios=[1, 1, 0.8]))
for a, v, name, e, c in ((ax[0], W[1], VN[0], d[0], VC[0]), (ax[1], W[3], VN[2], d[2], VC[2])):
    panel(a, name, "held-out NOMAD patches; gray: reference image of the same patches")
    g = a.scatter(*W[0].T, s=34, c="#bdbdbd", linewidths=0); b = a.scatter(*v.T, s=9, c=c, linewidths=0); legend(a, [g, b], ["Reference image", name])
ax[1].set_xlim(ax[0].get_xlim()); ax[1].set_ylim(ax[0].get_ylim()); a = ax[2]; a.set_position([*(np.array(a.get_position().bounds) + [0.075, 0, -0.04, 0])])
M = np.array([[np.median(e[s == u]) for e in d] for u in names]); q = np.argsort(M[:, 2]); a.hlines(range(len(q)), M[q].min(1), M[q].max(1), color=GREY, lw=1, zorder=1)
h = [a.scatter(M[q, k], range(len(q)), s=52, c=VC[k], edgecolors="white", linewidths=1, zorder=3) for k in range(3)]; a.set_yticks(range(len(q)), [names[k].replace("_", " ") for k in q], fontsize=9.5); a.set_xscale("log"); a.grid(axis="x", color="#eeeeee"); a.set_axisbelow(True)
a.set_xticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"]); a.minorticks_off(); a.tick_params(length=0, colors=SUB); a.spines[["top", "right", "left"]].set_visible(False); a.set_xlabel("distance to the reference (log scale, lower is better)", color=SUB, fontsize=9)
a.set_title("Distance in the original space\n", loc="left", fontsize=12, fontweight="bold"); a.text(0, 1.015, "power spectra, median of each specimen", transform=a.transAxes, color=SUB, fontsize=9.5); a.legend(h, VN, frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.35, -0.1), ncol=3, handletextpad=0.1, columnspacing=1)
fig.savefig(out / "umap_images.png", dpi=170, bbox_inches="tight"); print("figures written")
