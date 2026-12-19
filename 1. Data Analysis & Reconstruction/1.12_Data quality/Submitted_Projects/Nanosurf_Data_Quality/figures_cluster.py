"""Figures 12 and 13: the Fourier mark of each fault, and the map of scan states found without labels. Run after cluster_real.py."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import afmq, cluster_real as cr, fingerprint as fp
INK, SUB, GRID, AX = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"], "font.size": 10, "text.color": INK, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "axes.edgecolor": AX, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titleweight": "bold", "savefig.dpi": 170})
J = json.load(open("results/cluster_real.json")); R, X, ST = J["runs"], np.array(J["X"]), J["states"]; k = np.array([r["k"] for r in R]); u = np.array([r["u"] for r in R]); u[k == 0] = .3; seed = J.get("seed", 1)

# Fig 12: image on top, spectrum against the untouched scan below. For each fault, the strongest case on a probe with little blur
def P(a): a = afmq.flatten(a); w = np.hanning(a.shape[0])[:, None] * np.hanning(a.shape[1]); return gaussian_filter(np.fft.fftshift(np.abs(np.fft.fft2(a * w)) ** 2), 1.2)
fig, axs = plt.subplots(2, 7, figsize=(16, 5.6), layout="constrained")
for s in range(7):
    i = max((r["u"], r["i"]) for r in R if r["k"] == s and cr.NM[r["i"]] in ("Clara", "Diana"))[1]; a, b, _ = cr.fault(i, s, seed); j = next(q for q in range(i + 1, 80) if cr.NM[q % 40] == cr.NM[i]) % 40; z = cr.fault(j, 0, seed)[0]
    ax = axs[0, s]; ax.imshow(afmq.flatten(a)[100:210, 100:210], cmap="gray", vmin=-.6, vmax=.6); ax.set_title(ST[s].capitalize()); ax.axis("off"); e = .15 * 500; L = 10 * np.log10(P(a) / P(z)); c = slice(250 - 72, 250 + 73)
    im = axs[1, s].imshow(L[c, c], cmap="RdBu_r", vmin=-15, vmax=15, extent=(-.145, .145, .145, -.145)); axs[1, s].set(xticks=[-.1, 0, .1], yticks=[-.1, 0, .1] if s == 0 else [], xlabel="Along lines (1/nm)")
axs[1, 0].set_ylabel("Across lines (1/nm)"); cb = fig.colorbar(im, ax=axs[1, :], shrink=.85, pad=.01); cb.set_label("Power vs untouched scan (dB)", color=SUB); cb.outline.set_visible(False)
fig.suptitle("Real silicon scans with faults added by computer. Top: 220 nm crop, ±0.6 nm. Bottom: 2D Fourier spectrum against another untouched scan of the same probe", x=.005, ha="left", fontsize=10, color=SUB); fig.savefig("figures/12_fourier_marks.png"); plt.close()

# Fig 13: map and table. The groups are found without labels; colours show what was really done
o = J["out"]["with reference, all"]; T = np.array(o["table"]); order = sorted(range(T.shape[1]), key=lambda c: (T[:, c].argmax(), -T[:, c].max())); Z = (X - X.mean(0)) / X.std(0); U, S, V = np.linalg.svd(Z - Z.mean(0), full_matrices=False); Y = U * S; col = ["#191919", "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7", "#e34948"]; mk = "osD^P*X"
fig, (a0, a1) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw=dict(width_ratios=(1.25, 1)), layout="constrained")
for s in range(7): m = k == s; a0.scatter(Y[m, 0], Y[m, 1], s=22 + 60 * u[m], c=col[s], marker=mk[s], edgecolor="white", lw=.6, label=ST[s].capitalize(), zorder=3)
a0.legend(frameon=False, fontsize=9, ncol=2); a0.grid(color=GRID, lw=.7); a0.set_axisbelow(True); a0.set(title="Map of 280 scans (larger mark: stronger fault)", xlabel=f"Map axis 1 ({100 * S[0] ** 2 / (S ** 2).sum():.0f}% of variation)", ylabel=f"Map axis 2 ({100 * S[1] ** 2 / (S ** 2).sum():.0f}% of variation)")
T = T[:, order]; a1.imshow(T, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f7f7f5", "#257de0"]), aspect="auto", vmin=0, vmax=40)
for i in range(7):
    for j in range(T.shape[1]):
        if T[i, j]: a1.text(j, i, T[i, j], ha="center", va="center", color="white" if T[i, j] > 20 else INK)
a1.set_yticks(range(7), [s.capitalize() for s in ST]); a1.set_xticks(range(T.shape[1]), range(1, T.shape[1] + 1)); a1.tick_params(length=0); a1.spines[:].set_visible(False); a1.set(title="Groups found without labels", xlabel="Group (number of scans in each cell)"); fig.savefig("figures/13_scan_state_map.png"); plt.close(); print(o["ari"])
