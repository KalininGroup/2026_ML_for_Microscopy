"""Digital-twin figures: honest vs naive error bars, and the acquisition agent.

theme="light" for the summary document, theme="dark" for slides.
Palette: validated categorical slots; naive = orange, repeat/trust = blue, truth/actual = aqua.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import twin_agent as AG  # noqa: E402
import twin_study as T  # noqa: E402
from atoms_challenge.metrics import match_coordinates  # noqa: E402

ROOT = Path(__file__).resolve().parent
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e6e6e6",
                  blue="#257de0", orange="#f47230", aqua="#00b894", gray="#8c8c8c"),
    "dark": dict(bg="#111418", ink="#efefef", ink2="#9c9c9c", grid="#2a2f36",
                 blue="#338ced", orange="#e76624", aqua="#00a888", gray="#8c8c8c"),
}


def style(ax, C):
    ax.set_facecolor(C["bg"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C["ink2"])
    ax.tick_params(colors=C["ink2"])
    ax.grid(True, color=C["grid"], lw=0.6)
    ax.xaxis.label.set_color(C["ink"])
    ax.yaxis.label.set_color(C["ink"])


def ellipse(ax, xy, cov, scale, **kw):
    w, V = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    k = np.sqrt(T.CHI2_95)
    ax.add_patch(Ellipse(xy, 2 * k * np.sqrt(w[1]) * scale, 2 * k * np.sqrt(w[0]) * scale, angle=ang, fill=False, **kw))


def trajectory(seed=3, c=1.0):
    I0n = T.load_truth_image()
    truth = T.truth_positions(I0n, True)
    F = T.frames(I0n, c, 64, True, np.random.default_rng(seed))
    rows = []
    for k in AG.CHECKINS:
        r = T.analyse(F[:k])
        pairs, _ = match_coordinates(r["xy"], truth, 1.5)
        e = np.hypot(*(r["xy"][pairs[:, 0]] - truth[pairs[:, 1]]).T)
        rows.append({"frames": k,
                     "claim_trust": np.quantile(AG.r95_major(r["cov_rep"]), 0.9) * AG.PIXEL_A,
                     "claim_naive": np.quantile(AG.r95_major(r["cov_naive"]), 0.9) * AG.PIXEL_A,
                     "actual": np.quantile(e, 0.95) * AG.PIXEL_A})
    return pd.DataFrame(rows), I0n, truth, F


def main(theme="light"):
    C = THEMES[theme]
    cert = pd.read_csv(ROOT / "out" / "twin" / "certification.csv")
    traj, I0n, truth, F = trajectory()
    fig = plt.figure(figsize=(15, 5.0), facecolor=C["bg"])
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.25], wspace=0.28, left=0.05, right=0.97, top=0.82, bottom=0.13)
    a1, a2, a3 = (fig.add_subplot(gs[0, i]) for i in range(3))

    # (a) coverage
    g = cert.groupby("correlated")[["cover_naive", "cover_repeat"]].mean()
    x = np.arange(2)
    bw = 0.36
    for j, (col, name, colr) in enumerate([("cover_naive", "Single-image error bars (usual)", C["orange"]),
                                           ("cover_repeat", "Repeat-frame error bars (ours)", C["blue"])]):
        vals = g[col].reindex([False, True]).values * 100
        bars = a1.bar(x + (j - 0.5) * (bw + 0.02), vals, bw, color=colr, label=name)
        for b_, v in zip(bars, vals):
            a1.text(b_.get_x() + b_.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", color=C["ink"], fontsize=10)
    a1.axhline(95, color=C["ink2"], ls="--", lw=1)
    a1.text(0.5, 96, "target 95%", color=C["ink2"], fontsize=8.5, ha="center", va="bottom")
    a1.set_xticks(x, ["White noise", "Correlated noise\n(like real STEM)"])
    a1.set_ylim(0, 135)
    a1.set_ylabel("True atoms inside their 95% ellipse (%)")
    style(a1, C)
    a1.legend(loc="upper right", fontsize=8.5, frameon=False, labelcolor=C["ink"], ncol=1)

    # (b) ellipses on the twin image, true scale x10
    r = T.analyse(F[:16])
    cx, cy, h = 112, 112, 26
    img = F[:16].mean(0)
    a2.imshow(img, cmap="gray")
    a2.set_xlim(cx - h, cx + h)
    a2.set_ylim(cy + h, cy - h)
    S = 10
    sel = np.where((np.abs(r["xy"][:, 0] - cx) < h) & (np.abs(r["xy"][:, 1] - cy) < h))[0]
    for i in sel:
        ellipse(a2, r["xy"][i], r["cov_naive"][i], S, ec=C["orange"], lw=1.6)
        ellipse(a2, r["xy"][i], r["cov_rep"][i], S, ec=C["blue"], lw=1.8)
    pairs, _ = match_coordinates(r["xy"], truth, 1.5)
    for i, j in pairs:
        if i in sel:
            d = truth[j] - r["xy"][i]
            a2.plot(*(r["xy"][i] + S * d), "+", color=C["aqua"], ms=9, mew=2)
    a2.set_axis_off()

    # (c) agent trajectory
    pm = traj[["claim_trust", "claim_naive", "actual"]] * 100  # Å -> pm
    a3.plot(traj.frames, pm.actual, color=C["aqua"], marker="o", ms=4, lw=2.5, label="Actual 95% error radius (vs truth)")
    a3.plot(traj.frames, pm.claim_trust, color=C["blue"], marker="o", ms=4, label="Claim from repeat frames")
    a3.plot(traj.frames, pm.claim_naive, color=C["orange"], marker="o", ms=4, label="Claim from a single image")
    a3.axhline(4, color=C["ink2"], ls="--", lw=1)
    a3.text(64, 4.2, "target 4 pm", color=C["ink2"], fontsize=8.5, ha="right", va="bottom")
    a3.set_xscale("log", base=2)
    a3.set_xticks([3, 4, 8, 16, 32, 64], ["3", "4", "8", "16", "32", "64"])
    a3.set_xlabel("Frames acquired (1 count/px each)")
    a3.set_ylabel("95% position-error radius (pm)")
    a3.set_ylim(0, max(pm.actual.max(), pm.claim_trust.max()) * 1.55)
    nstop = int(traj.frames[traj.claim_naive <= 0.04].min())
    tstop = int(traj.frames[traj.claim_trust <= 0.04].min())
    a3.annotate(f"single-image agent stops at {nstop}:\nonly 49% of columns are\nwithin 4 pm (0/8 runs pass)",
                xy=(nstop, pm.claim_naive[traj.frames == nstop].iloc[0]), xytext=(6.5, 12.8),
                color=C["ink"], fontsize=8.5, arrowprops=dict(arrowstyle="->", color=C["orange"]))
    a3.annotate(f"repeat-frame agent stops at {tstop}:\n99% within 4 pm (8/8 pass),\nhalf the dose of a safe fixed plan",
                xy=(tstop, pm.claim_trust[traj.frames == tstop].iloc[0]), xytext=(15, 8.0),
                color=C["ink"], fontsize=8.5, arrowprops=dict(arrowstyle="->", color=C["blue"]))
    style(a3, C)
    a3.legend(loc="upper right", fontsize=8.5, frameon=False, labelcolor=C["ink"])

    titles = ["a  Do 95% ellipses hold 95%?", "b  Same atoms, two error bars (×10)",
              "c  When to stop imaging"]
    subs = ["Digital twin (TEM-view SrTiO₃), 337 columns × 120 runs",
            "Orange: single-image 95% ellipse.  Blue: repeat-frame.\nAqua +: truth offset (×10)",
            "Correlated noise.  Lines: one run; pass counts: 8 runs"]
    for ax, t, s in zip((a1, a2, a3), titles, subs):
        ax.set_title(t, loc="left", color=C["ink"], fontsize=11.5, fontweight="bold", pad=34)
        ax.text(0, 1.02, s, transform=ax.transAxes, color=C["ink2"], fontsize=8.5, va="bottom")
    out = ROOT / "figures" / f"fig3_twin{'_dark' if theme == 'dark' else ''}.png"
    fig.savefig(out, dpi=200, facecolor=C["bg"])
    traj.to_csv(ROOT / "out" / "twin" / "trajectory.csv", index=False)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "light")
