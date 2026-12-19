"""Figures from the saved results, written into outputs/1.22/. height.png: height from the BSD, and its scale. wire.png: silicon or tantalum."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from fsdata import FIELDS, OUT

TITLE = {"brass": "Brass", "polymer_fine": "Polymer, fine area", "polymer_broad": "Polymer, broad area", "wire": "Nb$_3$Sn wire"}
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#9a9a9a"
plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False})


def height():
    g = json.load(open(f"{OUT}/geometry.json")); m = np.load(f"{OUT}/geometry.npz"); r = json.load(open(f"{OUT}/phases.json")); mc = json.load(open(f"{OUT}/montecarlo.json"))
    fig = plt.figure(figsize=(19, 9.2)); G = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.5], wspace=.12, hspace=.12)
    for c, k in enumerate(FIELDS):
        h, o = 1e3 * m[f"{k}_h"], 1e3 * m[f"{k}_ours"]; w, hh = g[k]["size_um"]; lo, hi = np.percentile(h, [1, 99])
        for j, i in enumerate((o, h)):
            a = fig.add_subplot(G[j, c]); a.imshow(i, cmap="gray", vmin=lo, vmax=hi, extent=(0, w, hh, 0)); a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
            a.plot([1, 6], [hh - 1] * 2, color="w", lw=4); a.text(3.5, hh - 1.4, "5 µm", color="w", ha="center", va="bottom")
            if j == 0: a.set_title(f"{TITLE[k]}\nblack to white: {hi - lo:.0f} nm", fontsize=13)
            if c == 0: a.set_ylabel(("from the BSD", "AFM")[j], fontsize=15)
    a = fig.add_subplot(G[:, 3]); y = 0; tick = []
    for k in FIELDS:
        v, z = (r[k]["contrast_over_cosine_law"][f"0.8-3.2 um, offset {o}"] for o in (0.048, 0)); n = r[k]["materials"]
        for lab, x, q, e, col in [(TITLE[k], v["one"], v["one_95"], z["one"], "k")] + [(f"   {n[i]}", v["per_material"][i], v["per_material_95"][i], z["per_material"][i], BLUE) for i in (0, 1)]:
            a.plot(q, [y, y], color=col, lw=3); a.plot(x, y, "o", color=col, ms=10); a.plot(e, y, "o", mfc="w", mec=col, mew=2, ms=10); tick.append((y, lab)); y -= 1
        y -= .5
    for k, lab in (("brass", "Simulation: solid brass"), ("PS bulk", "Simulation: solid PS"), ("PS 0.05 um on silicon", "Simulation: 50 nm PS on Si")):
        v = mc[k]; a.errorbar(v["contrast_over_cosine_law"], y, xerr=2 * v["error"], fmt="D", color=ORANGE, ms=9, lw=3); tick.append((y, lab)); y -= 1
    a.axvline(1, color=GREY, ls="--"); a.text(1.02, .75, "what the saved\nheight map assumes", fontsize=12, color="#555555", va="bottom"); a.set_yticks(*zip(*tick)); a.yaxis.tick_right(); a.spines["left"].set_visible(False); a.set_xlim(0, 1.65); a.set_ylim(y + .4, 2.1); a.set_xlabel("BSD contrast for a given slope (1 = cosine law)")
    fig.text(.125, .02, "Right: full circles, the detector offset stored with the image (0.048) is subtracted; open circles, it is not. Blue and black lines: 95 % ranges. Orange: simulation.\n"
             "Dark and bright: the parts of the film in the BSD image. Data: Quantum Design USA, shown with their permission.", fontsize=13, va="top")
    plt.savefig(f"{OUT}/height.png", dpi=80, bbox_inches="tight"); plt.close()


def wire(k="ring2_440um"):
    """The 1.74 keV peak: where it is, what it looks like, and the Ta L lines that are missing."""
    import si_or_ta as s
    z = np.load(f"{OUT}/si_or_ta.npz"); r = json.load(open(f"{OUT}/si_or_ta.json")); q = r[k]; cal = tuple(q["cal"]); e = z[f"{k}_e"]; de = e[1] - e[0]; x = (cal[0] + cal[1] * e) / 1e3
    fig, ax = plt.subplots(1, 3, figsize=(21, 6.4), gridspec_kw=dict(width_ratios=[.85, 1, 1.1], wspace=.22))
    a = ax[0]; n = gaussian_filter(z[f"{k}_map_nb"], .7); a.imshow(n, cmap="gray", vmax=np.percentile(n, 99.8), extent=(0, 440, 440, 0)); a.contour(np.linspace(.55, 439.45, 400), np.linspace(.55, 439.45, 400), gaussian_filter(z[f"{k}_mask_spot"].astype(float), 1), [.3], colors=ORANGE, linewidths=2.4)
    a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False); a.plot([15, 115], [425] * 2, color="w", lw=5); a.text(65, 412, "100 µm", color="w", ha="center", va="bottom", fontweight="bold", bbox=dict(fc="k", ec="none", pad=2)); a.set_title("Nb map; orange: the particles")
    a = ax[1]; p, b = (z[f"{k}_{n}_copper"] + z[f"{k}_{n}_inside"] for n in ("particles", "around")); m = (x > 1.56) & (x < 1.92); P = q["all_particles"]["net_counts"]
    a.errorbar(x[m], (p - b)[m], np.sqrt(p + b)[m], fmt="o", color="k", ms=5, lw=1.2, label="particles minus surroundings"); a.plot(x[m], P * s.family(e, de, s.SI, cal)[m], color=ORANGE, lw=3, label="if all Si"); a.plot(x[m], P * s.family(e, de, s.TA_M, cal)[m], color=BLUE, lw=3, ls="--", label="if all Ta")
    a.set_xlabel("X-ray energy (keV)"); a.set_ylabel("counts per channel"); a.set_title("The peak sits where silicon does"); a.legend(frameon=False, fontsize=12, loc="upper left"); a.set_ylim(top=a.get_ylim()[1] * 1.25)
    a = ax[2]; y = z[f"{k}_filaments"]; m = (e > s.HIGH[0]) & (e < s.HIGH[1]); u = x[m]; c = np.polyfit(u, y[m], 2); g = 8; t = lambda v: v[:len(v) // g * g].reshape(-1, g); N = q["regions"]["filaments"]["pixels"] * q["pure_copper_CuKa_per_pixel"] * r["physics"]["Lb_over_CuKa"] / 100
    L = s.family(e, de, [(9343.1, 1.0), (9651.8, s.pure("Ta Lb2") / s.pure("Ta Lb1"))], cal)[m]; a.errorbar(t(u).mean(1), t(y[m] - np.polyval(c, u)).mean(1), np.sqrt(t(y[m]).sum(1)) / g, fmt="o", color="k", ms=5, lw=1.2, label="filament zone, smooth background removed")
    for pc, ls in ((2, "--"), (7.5, "-")):
        a.plot(u, pc * N * L, color=BLUE, lw=3, ls=ls, label=f"expected with {pc} % Ta by mass")
    a.axhline(0, color=GREY, lw=1); a.set_xlabel("X-ray energy (keV)"); a.set_title("Filament zone: no L lines of tantalum"); a.legend(frameon=False, fontsize=12)
    plt.savefig(f"{OUT}/wire.png", dpi=80, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    height(); wire()
