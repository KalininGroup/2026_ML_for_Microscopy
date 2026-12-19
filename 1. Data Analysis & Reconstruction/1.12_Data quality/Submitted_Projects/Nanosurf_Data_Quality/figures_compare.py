"""Figures that show good and bad AFM images and what each metric makes of them. Run after compare.py."""
import json, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.stats import norm, spearmanr
import afmq, metrics, twin
INK, SUB, GRID, AX = "#191919", "#666666", "#e7e7e7", "#c2c2c2"; OURS, OTHER, GREEN = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"], "font.size": 10, "text.color": INK, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "axes.edgecolor": AX, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titleweight": "bold", "savefig.dpi": 170})
R = json.load(open("results/compare.json")); MODEL = tuple(map(np.array, R["niqe_model"])); d = np.load("data/silicon.npz"); names = [m["name"] for m in json.loads(str(d["meta"]))]
z = twin.surface(77); k = dict(noise=.05, pink=.04, seed=77, hyst=0); sc = lambda **q: twin.scan(z, **{**dict(R=8, blur=10), **k, **q})
good = sc(); rng = np.random.default_rng(3); dm = [x.copy() for x in good]
for i in np.where(rng.random(500) < .12)[0]: q = rng.normal(0, 1.2, 11).repeat(50)[:500]; dm[0][i] += q; dm[1][i] += q
CASES = [("Good scan", good), ("Too much noise", sc(noise=.3)), ("Slow feedback", sc(blur=80)), ("Ringing feedback", sc(blur=None, gain=2.3)), ("Blunt tip (60 nm)", sc(R=60)), ("Double tip", sc(double=(24, 10, .05))), ("Interference", sc(fringe=.35)), ("Damaged lines", dm), ("Smoothed by software", [gaussian_filter(x, 2) for x in good])]
c = (slice(150, 260), slice(150, 260)); T = afmq.flatten(z[::2, ::2])

# Fig 7: gallery. One surface, nine ways to image it
fig, axs = plt.subplots(2, 5, figsize=(13, 7.1)); axs = axs.ravel(); axs[0].imshow(T[c], cmap="gray", vmin=-.8, vmax=.8); axs[0].set_title("True surface"); axs[0].text(0, -.04, "what a perfect AFM would show", transform=axs[0].transAxes, va="top", fontsize=9, color=SUB)
for ax, (n, (f, b)) in zip(axs[1:], CASES):
    r = afmq.score(f, b, 1000); p = metrics.panel(f, b, 1000, MODEL); t = twin.truth(f, z)["detail"]; a = afmq.flatten(f); l = max(range(-12, 13), key=lambda l: (np.roll(a, l, 1) * T).mean()); ax.imshow(np.roll(a, l, 1)[c], cmap="gray", vmin=-.8, vmax=.8)
    ax.set_title(n, color=INK); ax.text(0, -.04, f"true quality {t:.2f}\nQ {r['Q']:.2f}   SSIM {p['SSIM']:.2f}   PSNR {p['PSNR']:.0f} dB\nunlike good scans: {-p['NIQE-style']:.0f}", transform=ax.transAxes, va="top", fontsize=9, color=SUB, linespacing=1.35); print(n, round(t, 2), round(r["Q"], 2), {q: round(v, 2) for q, v in p.items()}, r["warnings"])
for ax in axs: ax.axis("off")
fig.suptitle("One simulated surface, nine ways to image it (220 nm crops, same height scale ±0.8 nm)", x=.01, ha="left", fontsize=10, color=SUB); fig.tight_layout(h_pad=2.2); fig.savefig("figures/7_good_and_bad.png"); plt.close()

# Fig 8: how to tell them apart
pick = [0, 1, 2, 4, 7]; fig, axs = plt.subplots(4, len(pick), figsize=(13, 10.2), layout="constrained", gridspec_kw=dict(height_ratios=(1.25, 1.25, .7, .8))); w = np.hanning(500)
def spec(u, ax): return (np.abs(np.fft.rfft(u * (w if ax else w[:, None]), axis=1 if ax else 0)) ** 2).mean(0 if ax else 1)
fr = np.fft.rfftfreq(500, 2.0)[1:]; lam = 1 / fr; m = (lam < 110) & (lam > 4.1); sm = lambda y: np.exp(np.convolve(np.log(y + 1e-12), np.ones(7) / 7, "same")); g = [sm(spec(afmq.flatten(good[0]), x)[1:]) for x in (1, 0)]
for j, i in enumerate(pick):
    n, (f, b) = CASES[i]; a, e = metrics.align(afmq.flatten(f), afmq.flatten(b)); full = afmq.flatten(f)
    axs[0, j].imshow(a[c], cmap="gray", vmin=-.8, vmax=.8); axs[0, j].set_title(n); axs[1, j].imshow((a - e)[c], cmap="gray", vmin=-.8, vmax=.8)
    u = (full - full.mean()) / full.std(); axs[2, j].hist(u.ravel(), np.linspace(-5, 5, 61), density=True, color=OURS, alpha=.55); x = np.linspace(-5, 5, 200); axs[2, j].plot(x, norm.pdf(x), color=INK, lw=1.2, ls="--"); axs[2, j].set_yscale("log"); axs[2, j].set(ylim=(1e-5, 20), xlabel="Height / its spread"); axs[2, j].text(.03, .95, f"excess kurtosis {abs((u ** 4).mean() - 3):.1f}", transform=axs[2, j].transAxes, va="top", fontsize=9, color=SUB)
    for x, col, lab in ((1, OTHER, "along the lines"), (0, OURS, "across the lines")): axs[3, j].plot(lam[m], 10 * np.log10(sm(spec(full, x)[1:]) / g[1 - x])[m], color=col, lw=2, label=lab)
    axs[3, j].axhline(0, color=INK, lw=1, ls="--"); axs[3, j].set_xscale("log"); axs[3, j].set_xlim(110, 4.1); axs[3, j].set_xticks([100, 30, 10, 5], ["100", "30", "10", "5"]); axs[3, j].minorticks_off(); axs[3, j].set(ylim=(-22, 22), xlabel="Feature size (nm)")
for r_, t in enumerate(("Image", "Forward minus\nbackward", "Share of pixels\n(dashed: bell curve)", "Power vs good\nscan (dB)")): axs[r_, 0].set_ylabel(t, fontsize=10, color=INK)
for ax in axs[:2].ravel(): ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.spines[:].set_visible(False)
axs[3, 0].legend(frameon=False, fontsize=9, loc="lower left"); fig.align_ylabels(axs[:, 0]); fig.savefig("figures/8_how_to_tell.png"); plt.close()

# Fig 9: every metric, every problem
ren = {"mix the two passes": "Passes mixed", "copy forward to backward": "Pass copied", "same profile on every line": "Same profile\nevery line", "smooth in 2D": "Smoothed", "smooth along lines": "Smoothed\nalong", "smooth across lines": "Smoothed\nacross", "interference fringes": "Interference", "damaged lines": "Damaged\nlines", "more noise": "More noise", "slow feedback": "Slow\nfeedback", "ringing feedback": "Ringing\nfeedback", "blunt tip": "Blunt tip", "double tip": "Double tip"}
cols = [q for q in ("more noise", "slow feedback", "ringing feedback", "blunt tip", "double tip", "interference fringes", "same profile on every line", "damaged lines", "smooth in 2D", "smooth along lines", "smooth across lines")]; X = R["random"]; V = lambda q: np.array([x[q] for x in X], float); td = V("true detail"); art = V("art") > 0
fam = [("ours", ["Q (ours)"]), ("two passes", ["SSIM", "PSNR", "Correlation", "Ring correlation (FRC)"]), ("distribution", ["NIQE-style", "Kurtosis", "Entropy", "Skewness"]), ("spectrum", ["Spectrum slope", "Low-frequency share"]), ("noise", ["SNR, wavelet", "SNR, Immerkaer"]), ("sharpness", ["Laplacian variance", "Gradient energy"])]; rows = [(f, q) for f, v in fam for q in v]
fig, (a0, a1) = plt.subplots(1, 2, figsize=(14, 6.6), gridspec_kw=dict(width_ratios=(3, len(cols)), wspace=.03)); Z = np.array([[spearmanr(V(q)[s], td[s])[0] for s in (slice(None), ~art, art)] for _, q in rows]); cm = matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#e34948", "#f4f3f0", "#257de0"])
a0.imshow(Z, cmap=cm, vmin=-1, vmax=1, aspect="auto"); S_ = np.zeros((len(rows), len(cols)))
for i in range(len(rows)):
    for j in range(3): a0.text(j, i, f"{Z[i, j]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=9, color="white" if abs(Z[i, j]) > .6 else INK)
    q = rows[i][1]; s0 = np.std([t["honest"][q] for t in R["tricks"]]) + 1e-9
    for j, h in enumerate(cols):
        dl = np.array([t[h][q] - t["honest"][q] for t in R["tricks"]]); rg = np.subtract(*np.percentile(V(q), [95, 5])); e = dl.mean() / rg; st = 0 if abs(e) < .02 or abs(dl.mean()) < 2 * s0 else np.sign(e) * (1 if abs(e) > .1 else .4); S_[i, j] = -st
        a1.text(j, i, {1: "fooled", .4: "rises a little", 0: "no change", -.4: "falls a little", -1: "caught"}[st], ha="center", va="center", fontsize=8 if abs(st) == .4 else 8.5, color="white" if abs(st) == 1 else INK if st else SUB)
a1.imshow(S_, cmap=cm, vmin=-1, vmax=1, aspect="auto"); a0.set_yticks(range(len(rows)), [q for _, q in rows]); a1.set_yticks([]); a0.set_xticks(range(3), ["All\nscans", "No\nartifacts", "With\nartifacts"], fontsize=9); a1.set_xticks(range(len(cols)), [ren[h] for h in cols], fontsize=8.5)
a0.set_title("Agreement with true quality"); a1.set_title("Does the score fall when the image gets worse?"); y = -.5
for f, v in fam:
    y += len(v)
    for a in (a0, a1): a.axhline(y, color="white", lw=4)
for a in (a0, a1): a.grid(False); a.tick_params(length=0); a.spines[:].set_visible(False)
fig.text(.13, .0, "Caught or fooled: the score moves by more than a tenth of its usual range. Simulated scans. A double tip barely changes Q, so the program warns about it separately.", fontsize=9, color=SUB); fig.savefig("figures/9_metric_table.png", bbox_inches="tight"); plt.close()

# Fig 10: the same on real scans, best and weakest, and a real scan damaged on purpose
i, j = names.index("Diana_A_1"), names.index("Albert_A_1"); F, B = [d[q][i].astype(float) for q in ("topo_for", "topo_bac")]; r_ = np.random.default_rng(0); N = lambda s: r_.normal(0, s, F.shape); dm = [F.copy(), B.copy()]
for q in np.where(r_.random(500) < .12)[0]: u = r_.normal(0, .8, 11).repeat(50)[:500]; dm[0][q] += u; dm[1][q] += u
fig, axs = plt.subplots(1, 6, figsize=(15, 3.6))
for ax, (n, f, b) in zip(axs, (("Diana, as measured", F, B), ("Albert, as measured", d["topo_for"][j], d["topo_bac"][j]), ("Diana + noise 0.1 nm", F + N(.1), B + N(.1)), ("Diana + noise 0.3 nm", F + N(.3), B + N(.3)), ("Diana + damaged lines", *dm), ("Diana, smoothed", gaussian_filter(F, 2), gaussian_filter(B, 2)))):
    r = afmq.score(f, b, 1000); p = metrics.panel(f, b, 1000, MODEL); ax.imshow(afmq.flatten(f)[100:210, 100:210], cmap="gray", vmin=-.6, vmax=.6); ax.axis("off"); ax.set_title(n, fontsize=10); ax.text(0, -.04, f"Q {r['Q']:.2f}   SSIM {p['SSIM']:.2f}\nfeedback blur {r['blur_nm']:.0f} nm\n" + (r["warnings"][0].split(":")[-1].strip() if r["warnings"] else "no warning"), transform=ax.transAxes, va="top", fontsize=9, color=SUB, linespacing=1.35)
fig.suptitle("Real silicon (220 nm crops, same height scale ±0.6 nm). The last four are one real scan, changed on purpose", x=.01, ha="left", fontsize=10, color=SUB); fig.tight_layout(rect=(0, 0, 1, 1.04)); fig.savefig("figures/10_real_good_and_bad.png"); plt.close()

# Fig 11: real scans with a blunter or doubled tip applied by computer. Run real_tip.py first
import real_tip
J = json.load(open("results/real_tip.json")); G = np.array(J["grid"]); nm = np.array(J["names"]); i = names.index("Clara_A_1"); m, na, nb, L, ph = real_tip.split(d["topo_for"][i], d["topo_bac"][i])
fig, axs = plt.subplots(1, 6, figsize=(16, 3.7), gridspec_kw=dict(width_ratios=(1, 1, 1, 1, 1.25, 1.25)), layout="constrained")
for ax, (n, kw) in zip(axs, (("Real scan (Clara)", {}), ("Tip 20 nm blunter", dict(R=20)), ("Tip 40 nm blunter", dict(R=40)), ("Double tip", dict(double=(14, 14, .1))))):
    t = real_tip.tip(m, L, **kw); r = real_tip.rescan(t, na, nb, ph); ax.imshow(afmq.flatten(t + na)[100:210, 100:210], cmap="gray", vmin=-.6, vmax=.6); ax.axis("off"); ax.set_title(n)
    ax.text(0, -.04, f"Q {r['Q']:.2f}   blur {r['blur_nm']:.0f} nm\nsharpness {r['tip_y']:.1f} dB\n" + (r["warnings"][0] if r["warnings"] else "no warning"), transform=ax.transAxes, va="top", fontsize=9, color=SUB, linespacing=1.35)
for k, (ax, t) in enumerate(zip(axs[4:], ("Across the lines", "Along the lines"))):
    for p, c_ in zip(dict.fromkeys(nm), ("#257de0", "#f47230", "#00b894", "#8b5cf6")):
        D = (G[nm == p, :, k] - G[nm == p, :1, k]); ax.plot(real_tip.RADII, D.mean(0), color=c_, lw=2, label=p)
    s = np.mean([G[nm == p, 0, k].std(ddof=1) for p in set(nm)]); ax.axhspan(-s, s, color=GRID, zorder=0); ax.set(title=t, xlabel="Added tip radius (nm)", ylim=(-7.5, 1.2)); ax.text(39.5, 0, "normal scatter", fontsize=9, color=SUB, va="center", ha="right")
axs[4].set_ylabel("Change in sharpness (dB)"); axs[4].legend(frameon=False, fontsize=9, loc="lower left"); fig.savefig("figures/11_real_scans_blunted.png"); plt.close()
