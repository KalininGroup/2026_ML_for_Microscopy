"""Figures for the summary, from results/*.json. Run after validate.py and wear.py."""
import json, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import shift, uniform_filter1d
from scipy.stats import spearmanr
import afmq, afmq_v1, validate
INK, SUB, GRID, AX = "#191919", "#666666", "#e7e7e7", "#c2c2c2"; OURS, OTHER = "#257de0", "#f47230"; C = dict(Albert="#257de0", Bob="#f47230", Clara="#00b894", Diana="#f2a600"); MK = dict(Albert="o", Bob="s", Clara="^", Diana="D")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"], "font.size": 10, "text.color": INK, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "axes.edgecolor": AX, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titleweight": "bold", "savefig.dpi": 200})
V = json.load(open("results/validation.json")); d = np.load("data/silicon.npz"); M = json.loads(str(d["meta"])); F = [afmq.flatten(x) for x in d["topo_for"]]; B = [afmq.flatten(x) for x in d["topo_bac"]]; SC = V["real"]["scans"]; os.makedirs("figures", exist_ok=True)

# Fig 1: surface detail against noise, real scan: forward, backward, what both share, what differs; and the same by feature size
pr = max((p for p in V["real"]["pairs"] if p["probe"] == "Diana"), key=lambda p: p["seen"]); i, j = pr["i"], pr["j"]; s = afmq.spectra(F[i], B[i], 1000); n = 500
bb = np.fft.irfft(np.fft.rfft(B[i], axis=1) * np.exp(1j * s["phase"]), n, axis=1); (dy, dx), _ = validate.register(F[i], F[j]); y0 = 200; x0 = 200; (ey, ex), _ = validate.register(F[i][y0 - 40:y0 + 140, x0 - 40:x0 + 140], shift(F[j], (dy, dx), order=3)[y0 - 40:y0 + 140, x0 - 40:x0 + 140]); rp = shift(F[j], (dy + ey, dx + ex), order=3)
fig = plt.figure(figsize=(11, 6.2)); gs = fig.add_gridspec(2, 4, height_ratios=(1, .95)); crop = (slice(y0, y0 + 100), slice(x0, x0 + 100))
for k, (im, t) in enumerate(((F[i], "Forward pass"), (bb, "Backward pass"), (rp, "Separate later scan"), (F[i] - bb, "Forward minus backward"))):
    a = fig.add_subplot(gs[0, k]); a.imshow(im[crop], cmap="gray", vmin=-.6, vmax=.6); a.axis("off"); a.set_title(t, fontsize=10)
a = fig.add_subplot(gs[1, :]); lam = 1 / s["f"][1:]
for p in C:
    k = [q for q, m in enumerate(M) if m["name"].startswith(p)]; c = np.mean([uniform_filter1d(afmq.spectra(F[q], B[q], 1000)["coh"], 5)[1:] for q in k], 0); m = (lam > 4.2) & (lam < 120); a.plot(lam[m], c[m], color=C[p], lw=2, label=p)
a.axhline(.5, color=INK, lw=1, ls="--"); a.text(118, .52, "half surface, half noise", fontsize=9, color=SUB); a.set_xscale("log"); a.set_xlim(120, 4.2); a.set_xticks([100, 50, 20, 10, 5], ["100", "50", "20", "10", "5"]); a.minorticks_off(); a.set(ylim=(0, 1), xlabel="Feature size (nm)", ylabel="Share that repeats in both passes", title="Large features are surface; below about 6 nm, most contrast is noise"); a.legend(frameon=False, ncol=4, loc="lower left", title="Probe", alignment="left")
fig.suptitle("Real silicon, 200 nm crops from probe Diana, same height scale (±0.6 nm)", x=.01, ha="left", fontsize=10, color=SUB); fig.tight_layout(); fig.savefig("figures/1_surface_or_noise.png"); plt.close()

# Fig 2: real repeat scans, predicted from the earlier scan only
fig, ax = plt.subplots(figsize=(5.6, 5))
for p in C: q = [(x["pred"], x["seen"]) for x in V["real"]["pairs"] if x["probe"] == p]; ax.scatter(*zip(*q), s=46, c=C[p], marker=MK[p], edgecolor="white", lw=1, label=f"Probe {p} ({len(q)} pairs)", zorder=3)
ax.plot([.76, .91], [.76, .91], color=SUB, lw=1, ls="--"); ax.text(.775, .785, "perfect agreement", rotation=45, color=SUB, fontsize=9)
ax.set(xlim=(.76, .91), ylim=(.76, .91), xlabel="Repeatable detail predicted from the first scan alone", ylabel="Repeatable detail found in a later scan", title="One real scan predicts the next"); ax.set_aspect("equal"); ax.legend(frameon=False, loc="lower right"); fig.tight_layout(); fig.savefig("figures/2_repeat_scans.png"); plt.close()

# Fig 3: tricks at full strength
G = V["gaming"]; names = [k for k in G[0] if k != "honest"]; L = {"smooth along lines": "Smooth along lines", "smooth across lines": "Smooth across lines", "smooth in 2D": "Smooth in 2D", "interference fringes": "Interference fringes", "same profile on every line": "Same profile on every line *", "copy forward to backward": "Copy one pass, add faint noise", "mix the two passes": "Mix the two passes", "damaged lines": "60% damaged lines", "slow feedback": "Very slow feedback", "double tip": "Double tip *"}
val = lambda k, f, w: np.mean([g[k][w][f] for g in G]); W_ = {k: -1 for k in names}; W_["double tip"] = 0; names.sort(key=lambda k: val(k, "Q (ours)", W_[k])); names = ["honest"] + names; W_["honest"] = 0; L["honest"] = "Honest scan"
fig, ax = plt.subplots(figsize=(8, 5.2)); y = np.arange(len(names))[::-1]
for f, c, m, lab, sz in (("detail", INK, "|", "True quality", 260), ("Fwd/bwd correlation", OTHER, "s", "Plain forward/backward correlation", 60), ("Q (ours)", OURS, "o", "Q (ours)", 64)): ax.scatter([val(k, f, W_[k]) for k in names], y, s=sz, c=c, marker=m, lw=2 if m == "|" else 1, edgecolor=None if m == "|" else "white", label=lab, zorder=3)
ax.set_yticks(y, [L[k] for k in names]); ax.set(xlim=(-.03, 1.03), xlabel="Score, or true quality (0 to 1)", title="Tricks at full strength: does the score follow the truth?"); ax.grid(axis="x", visible=False); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.38, -.12), ncol=3); fig.text(.01, .01, "* Q stays high, but the program prints a warning", fontsize=9, color=SUB); fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig("figures/3_tricks.png"); plt.close()

# Fig 4: four probes, three answers
pick = ["Albert_A_1", "Bob_B_2", "Clara_A_1", "Diana_A_1"]; fig, axs = plt.subplots(1, 4, figsize=(11, 3.6))
for ax, q in zip(axs, pick): k = [m["name"] for m in M].index(q); r = SC[k]; ax.imshow(F[k][100:250, 100:250], cmap="gray", vmin=-.6, vmax=.6); ax.axis("off"); ax.set_title(f"{q.split('_')[0]}   Q = {r['Q']:.2f}"); ax.text(0, -.04, f"feedback blur {r['blur_nm']:.0f} nm\ntip sharpness {r['tip_y']:.1f} dB across, {r['tip_x']:.1f} dB along", transform=ax.transAxes, va="top", fontsize=9, color=SUB)
fig.suptitle("Real silicon, 300 nm crops, same height scale (±0.6 nm)", x=.01, ha="left", fontsize=10, color=SUB); fig.tight_layout(); fig.savefig("figures/4_four_probes.png"); plt.close()

# Fig 5: ranking against the known surface
fig, axs = plt.subplots(1, 2, figsize=(9, 4.3), sharey=True); t = [r["t"]["detail"] for r in V["random"]]; art = np.array([r["art"] for r in V["random"]])
for ax, k, c in zip(axs, ("Q (ours)", "Fwd/bwd correlation"), (OURS, OTHER)):
    x = np.array([q["s"][k] for q in V["random"]])
    for m, mk, lab in ((art, "x", "with artifacts"), (~art, "o", "without artifacts")): ax.scatter(x[m], np.array(t)[m], s=22, c=c, marker=mk, alpha=.65, lw=1 if mk == "x" else 0, label=lab)
    ax.set(title=f"{k}: rank correlation {spearmanr(x, t)[0]:.2f}", xlabel="Score", xlim=(0, 1)); ax.legend(frameon=False, loc="upper left")
axs[0].set_ylabel("True quality of fine detail"); fig.tight_layout(); fig.savefig("figures/5_ranking.png"); plt.close()

# Fig 6: what the program says when something changes
if os.path.exists("results/wear.json"):
    W = json.load(open("results/wear.json")); kinds = ["stable", "noise", "drift slower", "drift faster", "wear", "wear + noise", "wear + slower", "wear + faster", "double tip"]; lab = ["Nothing changes", "Noise rises", "Feedback slows", "Feedback speeds up", "Tip wears", "Tip wears, noise rises", "Tip wears, feedback slows", "Tip wears, feedback speeds up", "Double tip appears"]; cols = [("verdict: tip", "Replace tip"), ("verdict: feedback", "Feedback\nchanged"), ("verdict: double tip", "Double tip"), ("sharp_raw alone", "First version's\ntip alarm"), ("rq alone", "Roughness\nalarm")]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    for ax, l, t in zip(axs, ("first", "second"), ("Simple feedback, as in the real scans", "Feedback that can overshoot")):
        Z = np.array([[sum(a is not None for a in W[l][k][c]) / len(W[l][k][c]) for c, _ in cols] for k in kinds]); ax.imshow(Z, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f7f7f5", "#257de0"]), vmin=0, vmax=1, aspect="auto"); ax.grid(False); ax.axvline(2.5, color="white", lw=6)
        for r in range(len(kinds)):
            for c in range(len(cols)): ax.text(c, r, f"{int(round(Z[r, c] * 12))}/12", ha="center", va="center", color="white" if Z[r, c] > .55 else INK, fontsize=9)
        ax.set_xticks(range(len(cols)), [c[1] for c in cols], fontsize=8.5); ax.set_yticks(range(len(kinds)), lab); ax.set_title(t); ax.tick_params(length=0); ax.spines[:].set_visible(False)
    fig.text(.01, .01, "Simulated runs of 30 scans, 12 runs per row. Numbers: runs in which each alarm went off.", fontsize=9, color=SUB); fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig("figures/6_verdicts.png"); plt.close()
