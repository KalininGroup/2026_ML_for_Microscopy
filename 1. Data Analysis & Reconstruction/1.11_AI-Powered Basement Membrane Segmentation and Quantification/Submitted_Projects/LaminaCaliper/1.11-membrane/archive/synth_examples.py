"""Picture of synthetic profiles used in synth_check.py.

Replays the test's random sequence (seed 1, same loop order: px -> width ->
distractor -> S -> 200 profiles) and keeps the FIRST profile of each chosen
condition, so the examples are profiles that are part of the reported numbers.
Shown: line FWHM 40 nm; px 3.38 / 5.51 / 15.61; S = 60 / 120 / 200;
plus one profile with a distractor (3.38 nm/px, S = 120).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import synth_check as sc
from separation import measure, noise_px, real_noise_levels
from profile_check import OUT

W_SHOW = 40
PX_SHOW = (3.38, 5.51, 15.61)
S_SHOW = (60, 120, 200)
DIST_CASE = (3.38, 120)


def replay():
    real = real_noise_levels()
    for px in sc.PX:
        sc.PX[px] = float(np.median([n for p, n in real.values() if abs(p - px) < 0.01]))
    sc.rng = np.random.default_rng(1)
    keep = {}
    for px, noise in sc.PX.items():
        for w in sc.WIDTHS:
            for dist in (False, True):
                for S in sc.S_TRUE:
                    for k in range(sc.N):
                        st = sc.rng.bit_generator.state
                        raw, pix = sc.make_profile(px, noise, S, w, dist)
                        want = (k == 0 and w == W_SHOW and
                                ((not dist and px in PX_SHOW and S in S_SHOW) or
                                 (dist and (px, S) == DIST_CASE)))
                        if not want:
                            continue
                        g = np.random.default_rng()
                        g.bit_generator.state = st
                        c, phase = g.uniform(-15, 15), g.uniform(0, 1)
                        side = g.choice([-1, 1]) if dist else 0
                        n = int(np.ceil((sc.HALF_NM + 40) / px))
                        xp = (np.arange(-n, n + 1) + phase) * px
                        keep[(px, S, dist)] = dict(raw=raw, pix=pix, xp=xp, vals=raw(xp),
                                                   c=c, side=side, noise=noise, w=w)
    return keep


def panel(ax, px, S, e, dist):
    x = np.linspace(-300, 300, 3001)
    ax.plot(x, sc.truth(x, S, e["w"], e["c"], e["side"]), color="k", lw=0.8,
            label="noiseless truth (blurred)")
    m = np.abs(e["xp"]) <= 300
    ax.plot(e["xp"][m], e["vals"][m], ".", ms=3 if px < 10 else 5, color="0.45",
            label="sampled noisy pixels")
    for t in (e["c"] - S / 2, e["c"] + S / 2):
        ax.axvline(t, color="k", lw=1, ls=":")
    sig = noise_px(e["pix"])
    title = [f"{px} nm/px, true S = {S}"]
    rules = ("a", "b") if dist else ("b",)
    col = {"a": "tab:red", "b": "tab:blue"}
    for rule in rules:
        r = measure(e["raw"], px, sig, rule=rule)
        if np.isfinite(r["t_left"]) or np.isfinite(r["t_right"]):
            for t in (r["t_left"], r["t_right"]):
                if np.isfinite(t):
                    ax.axvline(t, color=col[rule], lw=1.6, alpha=0.8)
        s = f"{r['sep']:.1f}" if r["reason"] == "" else f"none ({r['reason']})"
        title.append(f"rule ({rule}): {s}")
    if dist:
        xd = e["c"] + e["side"] * (S / 2 + 70)
        ax.annotate("distractor", (xd, sc.BASE - 1.5 * sc.A), xytext=(xd, sc.BASE - 1.5 * sc.A - 25),
                    ha="center", fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_title("\n".join([title[0], ", ".join(title[1:])]), fontsize=9)
    ax.set_xlim(-300, 300)
    ax.set_ylim(40, 190)


def main():
    keep = replay()
    fig, axs = plt.subplots(4, 3, figsize=(13, 13), sharex=True, sharey=True)
    for i, px in enumerate(PX_SHOW):
        for j, S in enumerate(S_SHOW):
            panel(axs[i, j], px, S, keep[(px, S, False)], False)
    px, S = DIST_CASE
    panel(axs[3, 0], px, S, keep[(px, S, True)], True)
    axs[3, 0].set_xlabel("position across membrane (nm)")
    for ax in axs[3, 1:]:
        ax.set_axis_off()
    # legend in the empty space
    h = [plt.Line2D([], [], color="k", lw=0.8), plt.Line2D([], [], color="0.45", marker=".", ls=""),
         plt.Line2D([], [], color="k", ls=":"), plt.Line2D([], [], color="tab:blue", lw=1.6),
         plt.Line2D([], [], color="tab:red", lw=1.6)]
    axs[3, 1].legend(h, ["noiseless truth (blur 7 nm)", "sampled noisy pixels",
                         "true line positions", "found by rule (b)",
                         "found by rule (a) (distractor panel)"], loc="center", frameon=False)
    axs[3, 2].text(0, 0.5, f"Dark lines: true FWHM {W_SHOW} nm, depth {sc.A:.0f}.\n"
                   "Noise per pixel = median measured on real images\n"
                   + "\n".join(f"  {p} nm/px: σ = {sc.PX[p]:.2f}" for p in PX_SHOW)
                   + "\nEach panel = first profile of that condition\n"
                     "in synth_check.py (seed 1).",
                   transform=axs[3, 2].transAxes, fontsize=9, va="center")
    for ax in axs[:, 0]:
        ax.set_ylabel("grey level")
    for ax in axs[2, :]:
        ax.set_xlabel("position across membrane (nm)")
        ax.tick_params(labelbottom=True)
    fig.suptitle("Synthetic profiles with known truth (SEPARATION in nm)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "synth_examples.png", dpi=150)
    print("saved: results/synth_examples.png")


if __name__ == "__main__":
    main()
