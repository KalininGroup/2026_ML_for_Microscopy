"""Figure 0: good and bad images side by side, with three scores. Simulated, so the true quality is known. Run after compare.py."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import afmq, metrics, twin
INK, SUB, GOOD, BAD = "#191919", "#5c5c5c", "#1a8a5a", "#d03b3b"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"], "font.size": 13, "text.color": INK, "savefig.dpi": 200})
z = twin.surface(77); k = dict(noise=.05, pink=.04, seed=77, hyst=0); sc = lambda **q: twin.scan(z, **{**dict(R=8, blur=10), **k, **q}); good = sc(); rng = np.random.default_rng(3); dm = [x.copy() for x in good]
for i in np.where(rng.random(500) < .12)[0]: q = rng.normal(0, 1.2, 11).repeat(50)[:500]; dm[0][i] += q; dm[1][i] += q
C = [("Good scan", "Clear bumps, little noise", good), ("Too much noise", "Grainy, bumps hard to see", sc(noise=.3)), ("Broken lines", "Streaks, same in both passes", dm), ("Blurred by a filter", "Looks clean, detail erased", [gaussian_filter(x, 2) for x in good])]
T = afmq.flatten(z[::2, ::2]); c = (slice(150, 260),) * 2
def draw(path, w=13, h=4.75):
    fig, axs = plt.subplots(2, 4, figsize=(w, h), gridspec_kw=dict(height_ratios=(3.1, 1.15)), layout="constrained"); out = []
    for j, (n, d, (f, b)) in enumerate(C):
        a = afmq.flatten(f); l = max(range(-12, 13), key=lambda l: (np.roll(a, l, 1) * T).mean()); ax = axs[0, j]; ax.imshow(np.roll(a, l, 1)[c], cmap="gray", vmin=-.8, vmax=.8); ax.set(xticks=[], yticks=[]); ax.spines[:].set(color=BAD if j else GOOD, linewidth=3)
        ax.set_title(f"{n}\n", loc="left", fontweight="bold", fontsize=15); ax.text(0, 1.03, d, transform=ax.transAxes, fontsize=12, color=SUB)
        v = [twin.truth(f, z)["detail"], afmq.score(f, b, 1000)["Q"], metrics.panel(f, b, 1000)["SSIM"]]; out.append((n, [round(x, 2) for x in v])); ax = axs[1, j]
        ax.barh([2, 1, 0], v, color=["#9a9a9a", "#257de0", "#f47230"], height=.62); ax.set(xlim=(0, 1.18), ylim=(-.5, 2.5), xticks=[]); ax.set_yticks([2, 1, 0], ["True quality", "Q (ours)", "SSIM"] if j == 0 else ["", "", ""], fontsize=13); ax.tick_params(length=0); ax.spines[["top", "right", "bottom"]].set_visible(False); ax.spines["left"].set_color("#c2c2c2")
        for y, x in zip((2, 1, 0), v): ax.text(x + .02, y, f"{x:.2f}", va="center", fontsize=13)
    fig.savefig(path); plt.close(); return out
if __name__ == "__main__": print(draw("figures/0_good_vs_bad.png"))
