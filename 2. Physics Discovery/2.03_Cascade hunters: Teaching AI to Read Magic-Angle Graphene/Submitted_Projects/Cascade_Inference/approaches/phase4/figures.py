"""Widescreen figures using only frozen, dimension-reduced quantities."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.ticker as mtick
import numpy as np

from .evidence import PANEL_ORDER, shared_losses

INK, MUTED, GRID = "#172C42", "#465D70", "#D7E2E9"
BLUE, RUST, TEAL = "#105F98", "#BF4D19", "#007865"
MIST, PALE = "#D3E9F6", "#DAEEE8"
STYLE = {"font.family": "DejaVu Sans", "font.size": 14, "text.color": INK,
         "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.labelsize": 15,
         "axes.labelpad": 10, "axes.spines.top": False, "axes.spines.right": False,
         "axes.titleweight": "bold", "axes.titlesize": 17, "xtick.color": MUTED,
         "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
         "xtick.major.pad": 7, "ytick.major.pad": 8, "legend.frameon": False,
         "legend.fontsize": 13, "legend.borderaxespad": 0, "legend.borderpad": .1,
         "lines.solid_capstyle": "round", "axes.axisbelow": True, "figure.dpi": 100}
LABELS = {"Wong low": "Wong · low resolution", "Wong high": "Wong · high resolution",
          "Oh": "Oh · AA site", "Choi": "Choi · AB site"}


def page(title, subtitle, source):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(.05, .952, title, va="top", weight="bold", fontsize=25)
    fig.text(.05, .872, subtitle, va="top", fontsize=15.5, color=MUTED)
    fig.text(.05, .03, source, color=MUTED, fontsize=11.7, va="bottom")
    return fig


def finish(fig, folder, name):
    # An explicit check for cropped labels supplements visual inspection.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip():
            box = t.get_window_extent(renderer)
            if (box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1
                    or box.y1 > fig.bbox.height + 1):
                raise ValueError(f"Clipped text in {name}: {t.get_text()}")
    path = folder / (name + ".png")
    with path.open("xb") as out:
        fig.savefig(out, format="png", dpi=160, metadata={"Software": "Cascade Hunters Phase 4"})
    plt.close(fig)
    if path.stat().st_size >= 1 << 20:
        raise ValueError("Figure exceeds the export limit")


def signed_ridge(row, sign):
    return sign * np.array(row["t"]), sign * np.array(row["ridge"])


def ridges(folder, panels):
    fig = page("The strongest STM peak misses most predicted returns to zero",
               "The model repeats a similar pattern on both sides of neutrality. The measured branches differ in timing and energy.",
               "Wong et al. (2020), Oh et al. (2021), Choi et al. (2021) and Cascade Hunters IPT.  Each point summarizes a spectrum in the ±36 meV window.")
    legend = [Line2D([], [], c=BLUE, lw=2.8, marker="o", ms=5, label="Measured peak"),
              Line2D([], [], c=RUST, lw=2.4, ls="--", label="Best-fitting IPT peak"),
              Patch(color=PALE, label="Within 4 meV of the Fermi level"),
              Line2D([], [], c=BLUE, lw=0, marker="s", ms=7, mfc="white", mew=1.7,
                     label="Near window edge")]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.515, .804),
               ncol=4, columnspacing=2.2, handlelength=2.3)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.091, right=.963, top=.68, bottom=.174, hspace=.585, wspace=.16)
    for k, (name, ax) in enumerate(zip(PANEL_ORDER, axes.flat, strict=True)):
        pair = panels[name]["matching"]["physical"]["primary"]
        ax.set_title(LABELS[name], loc="left", pad=8, fontsize=15.5)
        ax.axhspan(-4, 4, color=PALE, lw=0)
        ax.axvline(0, color="#A3B6C4", lw=1)
        ax.set(xlim=(-3.06, 3.06), ylim=(-40, 40), xticks=range(-3, 4), yticks=[-30, 0, 30])
        ax.grid(axis="y", color=GRID, lw=1)
        ax.tick_params(labelsize=12.5)
        for sign, side in ((-1, "holes"), (1, "electrons")):
            if side not in pair["observed"]:
                ax.text(1.52, 16, "Too little gate coverage", ha="center", va="center",
                        fontsize=12, color=MUTED)
                continue
            tm, ym = signed_ridge(pair["model"][side], sign)
            t, y = signed_ridge(pair["observed"][side], sign)
            ax.plot(tm, ym, c=RUST, lw=2.1, ls=(0, (4, 1.7)), zorder=2)
            ax.plot(t, y, c=BLUE, lw=2.2, marker="o", ms=3.4, zorder=3)
            edge = abs(y) >= 35.
            ax.scatter(t[edge], y[edge], marker="s", s=26, color="white",
                       edgecolor=BLUE, lw=1.25, zorder=4)
    fig.text(.028, .43, "Peak energy (meV)", rotation=90, ha="center", va="center", fontsize=15.5)
    fig.text(.525, .092, "Fitted filling ν    (holes to the left, electrons to the right)",
             ha="center", fontsize=15)
    finish(fig, folder, "ridges")


def agreement(folder, panels, controls):
    fig = page("Weak spectral agreement leaves several competing fits",
               "All four measured maps fall below the synthetic range. Three grid points come within 0.01 of both Wong maxima.",
               "Wong et al. (2020), Oh et al. (2021), Choi et al. (2021) and Cascade Hunters IPT.  Distances from a maximum are descriptive, with no coverage guarantee.")
    left = fig.add_axes((.154, .225, .316, .475))
    right = fig.add_axes((.6, .225, .345, .475))
    fig.text(.05, .773, "Data and model correlation", weight="bold", fontsize=17)
    fig.text(.562, .773, "Wong scans at the same grid point", weight="bold", fontsize=17)
    terms = (("rho", .132, BLUE, "o", "Full map"), ("dynamic", -.132, TEAL, "D", "Gate variation"))
    for key, delta, c, mk, label in terms:
        values = [panels[n]["matching"]["primary"][key] for n in PANEL_ORDER]
        rows = np.arange(4, 0, -1) + delta
        left.scatter(values, rows, color=c, s=70, marker=mk, label=label, zorder=3)
        for x, y in zip(values, rows):
            left.text(x + .036, y, f"{x:.3f}", ha="left", va="center", color=c, fontsize=12)
        lo, _, med, _, hi = controls["overall"][key]
        left.plot([lo, hi], [delta, delta], c=c, lw=3)
        left.scatter(med, delta, color=c, marker=mk, s=76, zorder=3)
    left.set(xlim=(-.01, 1.025), ylim=(-.46, 4.46), xticks=np.arange(6) / 5,
             xlabel="Pearson correlation ρ", yticks=range(4, -1, -1),
             yticklabels=["Wong low", "Wong high", "Oh", "Choi", "Synthetic\n(n = 60)"])
    left.grid(axis="x", color=GRID, lw=1)
    left.axhline(.5, color=GRID, lw=1.3)
    left.legend(loc="upper right", bbox_to_anchor=(.995, .94), labelspacing=.65, handletextpad=.25)
    left.text(.025, 0, "Range and median", va="center", fontsize=12, color=MUTED)

    a, b = [panels[name]["matching"]["primary"] for name in PANEL_ORDER[:2]]
    data = shared_losses(a, b)
    shown = {p: v for p, v in data.items() if max(v) <= .03}
    common = [p for p, v in shown.items() if max(v) <= .01]
    if len(common) != 3 or len(shown) != 14:
        raise ValueError("Changed repeat comparison")
    right.fill_between([0., .01], 0., .01, facecolor=PALE, zorder=0)
    for p, (x, y) in shown.items():
        right.scatter(x, y, s=103 if p in common else 78, color=TEAL if p in common else BLUE,
                      edgecolor="white", linewidth=1.15, zorder=4)
    for row, text, position in ((a, "Low-res. optimum", (.0117, .0155)),
                                 (b, "High-res. optimum", (.012, .0029))):
        right.annotate(text, xy=data[tuple(row["point"])], xytext=position,
                       color=INK, fontsize=12.5, va="center",
                       arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.15, shrinkB=7))
    right.set(xlim=(-.001, .0305), ylim=(-.0015, .031), xticks=np.arange(4) * .01,
              yticks=np.arange(4) * .01, xlabel="Loss in ρ on the low-resolution scan",
              ylabel="Loss in ρ on the high-resolution scan")
    right.grid(color=GRID, lw=1)
    fig.text(.6, .727, "14 of 86 points shown", color=MUTED, fontsize=12.5)
    right.legend(handles=[Patch(color=PALE, label="Within 0.01 on both")],
                 loc="lower right", bbox_to_anchor=(1., 1.04), fontsize=12.5)
    fig.text(.05, .091, "Gate variation removes the mean spectrum at each energy. The detail at right shows losses up to 0.03 on both scans.",
             fontsize=13, color=MUTED)
    finish(fig, folder, "agreement")


def screening(folder, qmc):
    fig = page("IPT underestimates pinning in the symmetric THF reference",
               "The best match to CT-QMC shifts from ε = 6 to ε = 10 when the energy range widens from ±36 to ±60 meV.",
               "Symmetric, unstrained THF at 11.6 K.  CT-QMC group 2 from L. Crippa, Rai et al. (2024) and Cascade Hunters IPT.  The material parameters may differ.")
    ax = fig.add_axes((.109, .242, .35, .455))
    bx = fig.add_axes((.607, .242, .348, .455))
    fig.text(.05, .766, "Pinning across the filling range", weight="bold", fontsize=17)
    fig.text(.555, .766, "Best spectral match at each ε", weight="bold", fontsize=17)
    main = qmc["2"]["standard"]["total"]
    thresholds = np.arange(3, 6)

    def curve(key, side="holes"):
        return np.array([main[side]["metrics"][f"fraction_{v}"][key] for v in thresholds])

    for key in ("lo", "hi", "best"):
        if not np.allclose(curve(key), curve(key, "electrons")):
            raise ValueError("Use separate grid curves for asymmetric support")
    ax.fill_between(thresholds, curve("lo"), curve("hi"), color=MIST, label="IPT grid range")
    ax.plot(thresholds, curve("best"), ls="--", c=BLUE, lw=2.7, marker="s",
            ms=8, label="Nearest IPT")
    ax.plot(thresholds, curve("qmc"), c=RUST, lw=2.5, marker="o", ms=12,
            mfc="white", mew=2.3, label="QMC holes", zorder=4)
    ax.plot(thresholds, curve("qmc", "electrons"), c="#822D60", lw=2., marker="o", ms=5,
            ls=":", label="QMC electrons", zorder=5)
    ax.set(xlim=(2.82, 5.18), ylim=(.19, .815), xticks=thresholds,
           yticks=np.arange(2, 9) / 10, xlabel="Distance from zero energy (meV)",
           ylabel="Fraction of fillings within threshold")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1., decimals=0))
    ax.grid(axis="y", color=GRID)
    for key, height, color in (("qmc", .035, RUST), ("best", -.066, BLUE)):
        ax.text(4, curve(key)[1] + height, f"{curve(key)[1]:.0%}",
                ha="center", color=color, fontsize=14.5, weight="bold")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.214),
              fontsize=11.5, handlelength=1.45, columnspacing=1.05, handletextpad=.45)

    for key, color, mk, ls, label in (("standard", RUST, "o", "-", "±36 meV"),
                                      ("wide", BLUE, "s", "--", "±60 meV")):
        raw = qmc["2"][key]["total"]["eps_profile"]
        eps, peak = np.array(sorted((float(k), v) for k, v in raw.items())).T
        bx.plot(eps, peak, ls=ls, lw=2.7, c=color, marker=mk, ms=8, label=label)
        i = np.argmax(peak)
        bx.scatter(eps[i], peak[i], s=200, zorder=5, facecolor="white", edgecolor=color, lw=2.5)
        bx.scatter(eps[i], peak[i], s=26, zorder=6, color=color)
        bx.annotate(f"ε = {eps[i]:.0f}", xy=(eps[i], peak[i]), ha="center", va="center",
                    xytext=(0, 19 if key == "standard" else -21), textcoords="offset points",
                    fontsize=14, color=color, weight="bold")
    bx.set(xticks=eps, xlim=(3.7, 10.45), ylim=(.588, .837),
           yticks=np.arange(60, 81, 5) / 100, xlabel="IPT dielectric parameter ε",
           ylabel="Maximum correlation with CT-QMC")
    bx.grid(axis="y", color=GRID)
    bx.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.214), fontsize=12.2)
    finish(fig, folder, "screening")


def render(folder, comparison, controls, qmc):
    with plt.rc_context(STYLE):
        ridges(folder, comparison["panels"])
        agreement(folder, comparison["panels"], controls)
        screening(folder, qmc)
