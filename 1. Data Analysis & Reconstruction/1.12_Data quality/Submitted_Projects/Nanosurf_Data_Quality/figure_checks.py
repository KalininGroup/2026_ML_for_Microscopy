"""Figure 16: how Clean finds each fault. Same simulated surface as figure 0."""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import afmq, metrics, twin
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 15, "axes.spines.top": False, "axes.spines.right": False}); RED, GREY, BLUE = "#d1342f", "#8a8a84", "#2a78d6"
z = twin.surface(77); good = twin.scan(z, R=8, blur=10, noise=.05, pink=.04, seed=77, hyst=0); rng = np.random.default_rng(3); n = 500
bad = [x.copy() for x in good]
for i in np.where(rng.random(n) < .12)[0]: q = rng.normal(0, 1.2, 11).repeat(50)[:n]; bad[0][i] += q; bad[1][i] += q
w = .2 * np.sin(2 * np.pi * (np.arange(n) / 18 + np.arange(n)[:, None] / 300)); stripes = [x + w for x in good]; smooth = [gaussian_filter(x, 2) for x in good]
F = lambda p: [afmq.flatten(x) for x in p]; mean = lambda p: sum(F(p)) / 2
def jump(p): m = mean(p); d = np.sqrt(np.minimum(((m[1:-1] - m[:-2]) ** 2).mean(1), ((m[1:-1] - m[2:]) ** 2).mean(1))); return d / np.quantile(d, .1)
def spectrum(p): m = mean(p); return (np.abs(np.fft.rfft(m * np.hanning(n), axis=1)) ** 2).mean(0)
def shared(p): r = afmq.score(*p, 1000); return max(0, 100 * r["line_noise_corr"])
fig, ax = plt.subplots(2, 3, figsize=(15, 6.2), height_ratios=[1.15, 1], layout="constrained")
for a, p, t in zip(ax[0], (bad, stripes, smooth), ("Broken lines: a line jumps\nQ 0.27, SSIM 0.88", "Stripes: one spacing repeats\nQ 0.60, SSIM 0.73", "Filtered: the noise is gone\nQ 0.00, SSIM 0.95")):
    m = F(p)[0][100:300, :420]; a.imshow(m, cmap="gray", vmin=-.8, vmax=.8, interpolation="nearest"); a.set_title(t, loc="left", fontsize=18); a.axis("off"); s = (afmq.score(*p, 1000)["Q"], metrics.panel(*p, 1000)["SSIM"]); assert "Q %.2f, SSIM %.2f" % s in t, s
a = ax[1, 0]; j = jump(bad); x = np.arange(1, n - 1); a.vlines(x, 0, np.minimum(j, 10), color=np.where(j > afmq.SCAR, RED, GREY), lw=1.3); a.axhline(afmq.SCAR, color="k", ls="--", lw=1.3); a.text(505, afmq.SCAR, "limit\n1.7", va="center"); a.set(xlim=(0, 500), ylim=(0, 10), xlabel="Scan line", ylabel="Jump (calm line = 1)"); print("broken", (j > afmq.SCAR).sum(), j.max())
a = ax[1, 1]; k = np.arange(5, 120); P0, P1 = spectrum(good), spectrum(stripes); a.semilogy(1000 / k, P1[k], color=RED, lw=2); a.semilogy(1000 / k, P0[k], color=GREY, lw=2); a.set(xscale="log", xlim=(200, 8.5), xlabel="Feature size (nm)", ylabel="Strength"); a.set_xticks([200, 100, 50, 20, 10], ["200", "100", "50", "20", "10"]); a.minorticks_off(); i = P1[10:].argmax() + 10; a.text(1000 / i * .88, P1[i], "spike", color=RED, fontweight="bold", va="top"); a.text(150, P0[8] * .05, "good scan", color="#5b5b56"); a.set_yticks([])
a = ax[1, 2]; v = [shared(good), shared(smooth)]; a.barh([1, 0], v, color=[GREY, RED], height=.5); a.set(yticks=[1, 0], xlim=(0, 110), xlabel="Noise shared with the next line (%)"); a.set_yticklabels(["Good", "Filtered"]); [a.text(q + 1.5, y, "%.0f" % q, va="center") for q, y in zip(v, (1, 0))]; a.axvline(100 * afmq.ROWS, color="k", ls="--", lw=1.3); a.text(100 * afmq.ROWS + 1.5, .5, "limit 20", va="center")
fig.savefig("figures/16_how_clean_works.png", dpi=110)
r, s = afmq.score(*stripes, 1000), metrics.panel(*stripes, 1000); print("stripes: Q %.2f clean %.2f SSIM %.2f" % (r["Q"], r["clean"], s["SSIM"])); r, s = afmq.score(*good, 1000), metrics.panel(*good, 1000); print("good: Q %.2f SSIM %.2f" % (r["Q"], s["SSIM"]))

