"""Final dark pitch for 2.11 (6 slides). Numbers read from results/ at build time.
    python -I figures/make_final.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, FancyBboxPatch
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"; OUT = Path(__file__).resolve().parent
DATA_ROOT = Path(__import__("os").environ.get("BONDKIN_DATA", ROOT / "data/public"))  # organiser data (Zenodo 24957323)
PUB = DATA_ROOT
BG, FG, DIM = "#0b0d12", "#f2f2f2", "#8a8f98"
CYAN, MAG, GOLD = "#4dd0e1", "#ff5ca8", "#ffd166"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16, "text.color": FG, "axes.labelcolor": FG,
                     "xtick.color": DIM, "ytick.color": DIM, "axes.edgecolor": DIM, "axes.facecolor": BG,
                     "figure.facecolor": BG, "savefig.facecolor": BG, "axes.spines.top": False,
                     "axes.spines.right": False, "mathtext.fontset": "dejavusans", "legend.frameon": False})
NMAX = 6
BOND = ListedColormap([plt.cm.viridis(v) for v in [0.98, 0.82, 0.64, 0.48, 0.34, 0.22]])
bc = lambda n: BOND((np.asarray(n) - 1) / (NMAX - 1) * 0.999)
W, H = 13.333, 7.5

TDN = pd.read_csv(RES / "examples_true_Dn.csv")
KR = pd.read_csv(RES / "examples_kinetics_recovery.csv")
FK = pd.read_csv(RES / "fcs_examples_kinetics.csv")
ACF = pd.read_csv(RES / "fcs_acf_examples.csv")
SC = pd.read_csv(RES / "examples_bonds_scores.csv"); SC = SC[SC.decoder == "posterior mode"]
TH = pd.read_csv(RES / "thresholds_table.csv")
AS = pd.read_csv(ROOT / "results/decoder_variants.csv").set_index(["model", "decoder"])
IMP = AS.loc[("fineRates", "median")]
HMMR = np.r_[KR.kon_ratio, KR.loss_ratio]
ALPHA = float(KR.alpha_fit.mean())
RAT = np.r_[KR.kon_ratio, KR.loss_ratio, KR.D_ratio, FK.kon_ratio, FK.loss_ratio]
d = pd.read_parquet(PUB / "examples_bonds/tracks/8PXAOX.parquet").sort_values(["track_id", "frame"])

def slide(title=None, k=None):
    fig = plt.figure(figsize=(W, H))
    if title: fig.text(0.045, 0.92, title, fontsize=30, weight="bold", va="top")
    if k: fig.text(0.965, 0.03, f"{k}/6", fontsize=12, color=DIM, ha="right")
    return fig

def foot(fig, s): fig.text(0.045, 0.03, s, fontsize=9, color="#555a63")

def canvas(fig, rect, xl, yl):
    ax = fig.add_axes(rect); ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal"); ax.set_axis_off(); return ax

def phage(ax, x, y, s=1.0, spikes=6, grip=None, glow=True):
    """P22-like podophage: icosahedral head, short tail, six tailspikes."""
    ang = np.radians(np.arange(6) * 60 + 30); R = 1.0 * s
    hx, hy = x + R * np.cos(ang), y + 1.9 * s + R * np.sin(ang)
    if glow:
        for r, a in [(1.5, 0.05), (1.3, 0.08)]:
            ax.add_patch(Circle((x, y + 1.9 * s), r * s, fc=CYAN, ec="none", alpha=a, zorder=1))
    ax.add_patch(Polygon(np.c_[hx, hy], closed=True, fc="#13232b", ec=CYAN, lw=2.2, zorder=3))
    for i in range(6):   # icosahedral facets
        ax.plot([x, hx[i]], [y + 1.9 * s, hy[i]], color=CYAN, lw=0.9, alpha=0.6, zorder=4)
    t = np.linspace(0, 4 * np.pi, 120)   # packed DNA hint
    ax.plot(x + 0.45 * s * np.cos(t) * np.linspace(1, 0.2, 120), y + 1.9 * s + 0.45 * s * np.sin(t) * np.linspace(1, 0.2, 120), color=MAG, lw=1, alpha=0.8, zorder=4)
    ax.add_patch(FancyBboxPatch((x - 0.18 * s, y + 0.45 * s), 0.36 * s, 0.5 * s, boxstyle="round,pad=0.02", fc="#13232b", ec=CYAN, lw=1.8, zorder=3))
    ax.plot([x, x], [y + 0.45 * s, y + 0.05 * s], color=CYAN, lw=2.5, zorder=3)   # tail needle
    feet = []
    for i, a in enumerate(np.linspace(-70, 70, spikes)):
        r = np.radians(a); L = 1.25 * s
        x1, y1 = x + 0.25 * s * np.sin(r), y + 0.6 * s
        x2, y2 = x + L * np.sin(r), y + 0.6 * s - 0.6 * L * np.cos(r) - 0.15 * s
        on = grip is not None and i < grip
        ax.plot([x1, x2], [y1, y2], color=GOLD if on else "#c9a227", lw=4 if on else 3, solid_capstyle="round", zorder=2)
        feet.append((x2, y2, on))
    return feet

def membrane(ax, x0, x1, y):
    ax.add_patch(FancyBboxPatch((x0, y - 0.35), x1 - x0, 0.35, boxstyle="round,pad=0.02", fc="#1b2a3a", ec="none"))
    for xi in np.arange(x0 + 0.1, x1, 0.22):
        ax.add_patch(Circle((xi, y - 0.05), 0.07, fc="#3d5a80", ec="none"))

def lps(ax, x, y_top, y_bot, hot=False):
    yy = np.linspace(y_bot, y_top, 30); xx = x + 0.08 * np.sin(yy * 9)
    ax.plot(xx, yy, color=MAG if hot else "#7a6a8a", lw=2 if hot else 1.3, alpha=1 if hot else 0.7)

figs = []
# ---------------------------------------------------------------- 1 title
fig = slide()
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 100); bg.set_ylim(0, 56.25); bg.set_axis_off()
win = d[(d.frame > 1960) & (d.frame <= 2000)]
for _, g in win.groupby("track_id"):
    if len(g) > 1:
        p = np.c_[g.x_um, g.y_um * 0.5625]; seg = np.stack([p[:-1], p[1:]], 1)
        bg.add_collection(LineCollection(seg, colors=bc(g.bonds.values[1:]), linewidths=1.1, alpha=0.35))
ax = canvas(fig, [0.60, 0.16, 0.36, 0.68], (-3, 3), (-1.5, 4))
membrane(ax, -3, 3, -0.6)
feet = phage(ax, 0, 0.2, 1.0, grip=4)
for x2, y2, on in feet:
    if on: lps(ax, x2, y2, -0.6, hot=True)
fig.text(0.06, 0.66, "Counting molecular\nhandshakes\nwith a camera", fontsize=46, weight="bold", va="top", linespacing=1.05)
fig.text(0.06, 0.28, "Single-bond kinetics from Brownian motion", fontsize=20, color=CYAN)
fig.text(0.06, 0.22, "Challenge 2.11 · ML for Microscopy Hackathon 2026 · simulated benchmark", fontsize=14, color=DIM)
figs.append(fig)

# ---------------------------------------------------------------- 2 meet the phage
fig = slide("Meet the phage", 2)
ax = canvas(fig, [0.03, 0.10, 0.60, 0.75], (-4.5, 4.5), (-1.8, 4.6))
membrane(ax, -4.5, 4.5, -0.9)
for xi in np.arange(-4.2, 4.3, 0.55): lps(ax, xi, 0.1 + 0.25 * np.sin(xi * 3), -0.9)
feet = phage(ax, 0, 0.55, 1.15, grip=3)
for x2, y2, on in feet:
    if on: lps(ax, x2, y2, -0.9, hot=True)
def lab(x, y, tx, ty, txt, c, va="center"):
    ax.annotate(txt, (x, y), (tx, ty), color=c, fontsize=15, ha="center", va=va, zorder=6,
                arrowprops=dict(arrowstyle="-", color=c, lw=1.2, shrinkA=4, shrinkB=0))
    ax.plot(x, y, "o", ms=6, mfc=c, mec=BG, mew=1, zorder=7)
S, Y0 = 1.15, 0.55                       # phage scale and base, as drawn above
hv = (S * np.cos(np.radians(30)), Y0 + 1.9 * S + S * np.sin(np.radians(30)))   # head vertex
r5 = np.radians(70); L5 = 1.25 * S        # free (non-gripping) right tailspike
sp = (0.25 * S * np.sin(r5) + 0.7 * (L5 - 0.25 * S) * np.sin(r5),
      Y0 + 0.6 * S + 0.7 * (-0.6 * L5 * np.cos(r5) - 0.15 * S))
fx, fy, _ = feet[0]; ly = (fy - 0.9) / 2   # middle of the LPS chain held by the left foot
lab(*hv, 2.9, 4.1, "head with DNA", CYAN)
lab(*sp, 3.4, 1.7, "6 tailspikes\n(6 sites or 18 pockets)", GOLD)
lab(fx + 0.08 * np.sin(ly * 9), ly, -3.3, 1.7, "LPS sugar chains", MAG)
lab(-3.6, -1.1, -2.2, -1.6, "fluid membrane", "#8fb3d9")
tx = fig.add_axes([0.66, 0.12, 0.31, 0.72]); tx.set_axis_off()
items = [(GOLD, "grab", "a tailspike binds an LPS chain"), ("#c9a227", "let go", "the bond breaks"),
         (MAG, "cut", "the tailspike digests its LPS"), (CYAN, "move", "diffuses with its anchors")]
for i, (c, h, t) in enumerate(items):
    tx.text(0, 0.95 - 0.24 * i, h, fontsize=26, weight="bold", color=c, va="top")
    tx.text(0, 0.86 - 0.24 * i, t, fontsize=15, color=FG, va="top")
foot(fig, "schematic of a P22-type podophage; not to scale")
figs.append(fig)

# ---------------------------------------------------------------- 3 every bond is a brake
fig = slide("Every bond is a brake", 3)
fig.text(0.05, 0.70, r"$D_n = \frac{D_1}{1+\alpha\,(n-1)}$", fontsize=44, color=FG, va="center")
fig.text(0.05, 0.55, "more anchors in the membrane\n→ more drag → smaller steps", fontsize=18, color=DIM, va="top")
ax = canvas(fig, [0.05, 0.08, 0.42, 0.30], (0, 10), (-0.6, 3.6))
for i, n in enumerate([1, 3, 6]):
    x0 = 1.7 + i * 3.3
    ax.add_patch(Circle((x0, 1.7), 0.7, fc=bc(n), ec="none"))
    for xa in (np.linspace(x0 - 0.8, x0 + 0.8, n) if n > 1 else [x0]):
        ax.plot([x0, xa], [1.0, 0.0], color=DIM, lw=1.2); ax.add_patch(Circle((xa, 0.0), 0.09, fc=FG, ec="none"))
    L = 1.7 / (1 + ALPHA * (n - 1))
    ax.add_patch(FancyArrowPatch((x0 - L / 2, 3.05), (x0 + L / 2, 3.05), arrowstyle="<|-|>,head_length=6,head_width=3", color=CYAN, lw=2))
    ax.text(x0, -0.55, f"{n}", ha="center", fontsize=15, color=bc(n), weight="bold")
a2 = fig.add_axes([0.56, 0.14, 0.39, 0.66])
n = np.arange(1, 7); nn = np.linspace(1, 6, 100)
a2.plot(nn, 1 / nn, "--", color=DIM, lw=1.5, label="1/n")
a2.plot(nn, 1 / (1 + ALPHA * (nn - 1)), color=CYAN, lw=3, label=f"α = {ALPHA:.2f} (kinetics fits)")
for _, r in TDN.iterrows():
    a2.scatter(n, [r[f"D{k}/D1"] for k in n], s=90, c=bc(n), edgecolors=BG, zorder=3)
a2.set_xlabel("bonds"); a2.set_ylabel("relative diffusivity  Dₙ / D₁"); a2.set_ylim(0, 1.08); a2.legend(loc="upper right", fontsize=15)
foot(fig, "dots: labelled example movies (results/examples_true_Dn.csv); α: mean fit (results/examples_kinetics_recovery.csv)")
figs.append(fig)

# ---------------------------------------------------------------- 4 model watches the movie
fig = slide("The model watches the movie", 4)
im = plt.imread(OUT / "truth_vs_model_still.png")
a = fig.add_axes([0.03, 0.10, 0.62, 0.75]); a.imshow(im); a.set_axis_off()
fig.text(0.68, 0.80, "hidden:  bond count  n(t)", fontsize=17, color=DIM, va="top")
fig.text(0.68, 0.72, r"$n \;\rightleftharpoons\; n\pm1$", fontsize=34, va="top")
fig.text(0.68, 0.62, r"gain $k_{on}\,c\,(N-n)$    lose $(k_{off}+k_{dig})\,n$", fontsize=15, color=DIM, va="top")
fig.text(0.68, 0.50, "seen:  every step", fontsize=17, color=DIM, va="top")
fig.text(0.68, 0.42, r"$\Delta x \sim \mathcal{N}\!\left(0,\;2D_n\Delta t + 2\sigma^2\right)$", fontsize=24, va="top")
fig.text(0.68, 0.30, f"{100*IMP.exact:.1f} %", fontsize=46, weight="bold", color=CYAN, va="top")
fig.text(0.68, 0.18, f"exact bonds per frame, 3 movies\nwithin ±1 bond: {100*IMP.within:.0f} %", fontsize=15, color=FG, va="top")
foot(fig, "3 simulated 6-site example movies; numbers: improved decoder (D and rate mixture, posterior median), results/decoder_variants.csv; movie panel: same decoder, movie 8PXAOX")
figs.append(fig)

# ---------------------------------------------------------------- 5 fluctuations
fig = slide("Motion reveals binding\nand total loss rates", None)
fig.text(0.965, 0.03, "5/6", fontsize=12, color=DIM, ha="right")
ax = fig.add_axes([0.07, 0.14, 0.48, 0.56])
for c3, (m, g) in zip([CYAN, MAG, GOLD], ACF.groupby("movie_id", sort=False)):
    g = g[g.lag >= 1]
    ax.plot(g.lag, g.acf, ".", color=c3, ms=3, alpha=0.5); ax.plot(g.lag, g.fit, color=c3, lw=3)
ax.set_xlim(0, 300); ax.set_xlabel("time lag (s)"); ax.set_ylabel("memory of the jiggle")
ax.text(150, ax.get_ylim()[1] * 0.92, "three movies, three relaxation times", color=DIM, fontsize=14, ha="center")
fig.text(0.60, 0.68, r"$\lambda = k_{on}c + \gamma$", fontsize=34, va="top")
fig.text(0.60, 0.585, r"$\gamma = k_{off} + k_{dig}$", fontsize=22, va="top", color=DIM)
fig.text(0.60, 0.50, "how fast the jiggle forgets", fontsize=14, color=DIM, va="top")
fig.text(0.60, 0.40, f"{100*HMMR.min():.0f}–{100*HMMR.max():.0f} %", fontsize=46, weight="bold", color=CYAN, va="top")
fig.text(0.60, 0.27, f"k_on and γ vs. truth\n(HMM, 3 example movies)\nfluctuation check: {100*FK[['kon_ratio','loss_ratio']].values.min():.0f}–{100*FK[['kon_ratio','loss_ratio']].values.max():.0f} %", fontsize=16, va="top")
foot(fig, "autocorrelation of squared steps, calibrated on simulations: results/fcs_*.csv, fcs_calibration.json; recovery: results/examples_kinetics_recovery.csv")
figs.append(fig)

# ---------------------------------------------------------------- 6 why it matters
fig = slide("Why it matters", 6)
cards = [(GOLD, "Phage therapy", "compare binding and loss\nacross phages and\nconditions"),
         (MAG, "Virus screening", "test on other binders whose\nmobility changes with\nthe number of bonds"),
         (CYAN, "Camera + laptop", "no tweezers, no force\nprobe: minutes of CPU\nper movie")]
for i, (c, h, t) in enumerate(cards):
    x = 0.05 + i * 0.31
    fig.patches.append(FancyBboxPatch((x, 0.44), 0.28, 0.36, boxstyle="round,pad=0.005,rounding_size=0.02", transform=fig.transFigure, fc="#141821", ec=c, lw=2))
    fig.text(x + 0.02, 0.75, h, fontsize=24, weight="bold", color=c, va="top")
    fig.text(x + 0.02, 0.62, t, fontsize=16, va="top", linespacing=1.4)
fig.text(0.05, 0.24, f"Bond counting: {100*IMP.exact:.1f} % exact, {100*IMP.within:.0f} % within ±1 bond, from motion alone.",
         fontsize=18, color=FG, va="top")
fig.text(0.05, 0.16, "Motion is the measurement.", fontsize=26, weight="bold", color=CYAN, va="top")
foot(fig, "results/decoder_variants.csv (3 simulated 6-site example movies); fit + decode 4–8 min per movie")
figs.append(fig)

with PdfPages(OUT / "pitch_2.11.pdf") as pdf:
    for k, f in enumerate(figs, 1):
        pdf.savefig(f); f.savefig(OUT / f"final-{k}.png", dpi=80)
print("ok")
