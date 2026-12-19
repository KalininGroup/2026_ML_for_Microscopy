"""Reproducible, colour-consistent graphics, drawn directly from numerical tables."""

from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle, Ellipse
from matplotlib.ticker import ScalarFormatter, FixedLocator
from matplotlib.colors import TwoSlopeNorm
from matplotlib import rcParams
from .study import BEAM, SLOPE, T0, setup
from .design import fraction, modal_readout
from .disk import time_axis
from .microscopy import MOVIES

INK = "#132e46"
TEAL = "#007969"
BLUE = "#285fa1"
ORANGE = "#be531c"
PALE = "#d9eae9"
GREY = "#496079"
WARM = "#ffbb50"
SKY = "#51ebe1"
TITLES = ["Graphene", "MoSe₂  ·  reference", "MoSe₂  ·  comparison"]


def style():
    rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlepad": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "axes.edgecolor": "#9dafbb",
            "axes.titlecolor": INK,
            "text.color": INK,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "axes.axisbelow": True,
            "grid.alpha": 0.32,
            "grid.color": "#adbccb",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def canvas(w, h, **kwargs):
    style()
    return Figure(figsize=(w, h), layout="constrained", **kwargs)


def label(ax, title, x="", y="", grid="y"):
    ax.set_title(title, loc="left")
    ax.set(xlabel=x, ylabel=y)
    if grid:
        ax.grid(axis=grid, linewidth=0.7)


def export(fig, folder, name, width=990, show=True, vector=True):
    """Save PNG for reuse and a vector master for plots. Embed the raster in Jupyter."""
    out = Path(folder)
    out.mkdir(exist_ok=True, parents=True)
    file = out / f"{name}.png"
    fig.savefig(file, dpi=205, bbox_inches="tight", pad_inches=0.09)
    if vector:
        fig.savefig(
            out / f"{name}.pdf",
            bbox_inches="tight",
            pad_inches=0.09,
            metadata={"CreationDate": None},
        )
    if show:
        from IPython.display import display, Image

        display(Image(data=file.read_bytes(), width=width))
    return file


def beam(cfg):
    fig = canvas(10, 3.8)
    ax, b = fig.subplots(1, 2, width_ratios=[1, 1.3])
    x = np.linspace(-6, 6, 361)
    X, Y = np.meshgrid(x, x)
    v = np.exp(-2 * ((X / (BEAM.wx * 1e6)) ** 2 + (Y / (BEAM.wy * 1e6)) ** 2))
    im = ax.imshow(
        v, origin="lower", extent=(-6, 6, -6, 6), cmap="magma", vmin=0, vmax=1
    )
    ax.add_patch(
        Ellipse((0, 0), 2e6 * BEAM.wx, 2e6 * BEAM.wy, fill=False, ec="white", ls="--")
    )
    ax.add_patch(Circle((0, 0), BEAM.R * 1e6, ec=SKY, lw=2, fill=False))
    ax.annotate(
        "Hole",
        (0, 1.3),
        (2.6, 3.8),
        color=SKY,
        arrowprops=dict(arrowstyle="->", color=SKY),
        weight="bold",
    )
    ax.text(-5.4, -5.3, "Dashed  ·  1/e² contour", color="white", size=9)
    label(ax, "Projected intensity", "x (µm)", "y (µm)", None)
    fig.colorbar(im, ax=ax, label="I / I₀", shrink=0.8)
    edges = np.linspace(0, 7e-6, 181)
    f = np.cumsum(BEAM.rings(edges))
    b.plot(edges[1:] * 1e6, 100 * f, color=TEAL, lw=2.5)
    b.fill_between(edges[1:] * 1e6, 0, 100 * f, color=PALE)
    x, y = BEAM.R * 1e6, 100 * BEAM.overlap()
    b.scatter([x], [y], c=ORANGE, zorder=3)
    b.vlines(x, 0, y, linestyles="--", colors=ORANGE)
    b.annotate(
        f"{y:.2f}% on the suspended disk\n{cfg.power_mW * y / 100:.3f} mW incident",
        (x, y),
        (0.25, 65),
        color=INK,
        arrowprops=dict(arrowstyle="->", color=ORANGE),
    )
    b.set(xlim=(0, 7), ylim=(0, 102))
    label(
        b,
        "Fraction within a centred aperture",
        "Aperture radius (µm)",
        "Incident power fraction (%)",
    )
    return fig


def compatibility(table):
    fig = canvas(11, 3.95)
    axes = fig.subplots(1, 3, sharey=True)
    for ax, obs, ttl in zip(
        axes, ["mean", "0.0", "0.9"], ["Disk mean", "Centre", "Outer ring  ·  0.9 R"]
    ):
        g = table[(table.observation == obs) & (table.delivery == 1.0)].pivot(
            index="absorptance", columns="k_W_mK", values="edge_K_W"
        )
        x = g.columns.to_numpy()
        y = 100 * g.index.to_numpy()
        z = g.to_numpy() / 1e6
        im = ax.pcolormesh(
            x,
            y,
            z,
            cmap="RdBu",
            norm=TwoSlopeNorm(0, -3, 3),
            shading="auto",
            rasterized=True,
        )
        ax.axhline(5, color=GREY, ls=":", lw=1)
        ax.axhline(7, color=GREY, ls=":", lw=1)
        ax.contour(x, y, z, [0], colors=INK, linewidths=1.6)
        for k, marker in [(20, "s"), (59, "o")]:
            ax.scatter(
                [k], [6], s=56, marker=marker, c="white", ec=INK, lw=1.4, zorder=4
            )
            ax.annotate(
                f"{k}",
                (k, 6),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                weight="bold",
                size=9,
                color=INK,
                bbox=dict(boxstyle="round,pad=.12", fc="white", ec="none", alpha=0.9),
            )
        label(
            ax,
            ttl,
            "Effective k (W m⁻¹ K⁻¹)",
            "Bare absorption (%)" if ax is axes[0] else "",
            None,
        )
        ax.set(xlim=(10, 100), ylim=(3, 8.5), xticks=[20, 40, 60, 80, 100])
    fig.colorbar(
        im, ax=axes, extend="both", shrink=0.88, label="Required edge R (MK/W)"
    )
    fig.supxlabel(
        "Nominal delivery    ·    Red requires a negative resistance    ·    Dark curve marks R = 0    ·    Blue permits a passive fit",
        size=10,
    )
    return fig


def eels(points):
    fig = canvas(10, 3.55)
    a, b = fig.subplots(1, 2)
    x = points.reported_power_mW
    a.scatter(
        x,
        points.inferred_rise_K,
        s=42,
        fc="white",
        ec=INK,
        lw=1.6,
        zorder=4,
        label="Inverted A-exciton shift",
    )
    a.plot(
        x, points.linear_fit_rise_K, color=TEAL, lw=2.4, label=f"Fit  {SLOPE:.2f} K/mW"
    )
    a.plot(x, points.SI_approx_rise_K, color=ORANGE, ls="--", label="Paper  ≈17 K/mW")
    label(a, "Bare MoSe₂  ·  77 K mount", "Reported CW power (mW)", "Inferred rise (K)")
    a.legend()
    b.axhline(0, color=GREY, lw=1)
    b.vlines(x, 0, points.fit_residual_K, lw=2, color=BLUE)
    b.scatter(x, points.fit_residual_K, c=BLUE, zorder=3)
    label(
        b,
        "Pointwise residuals",
        "Reported CW power (mW)",
        "Inferred minus fitted rise (K)",
    )
    b.set(ylim=(-55, 40))
    return fig


def pulses(cfg, base, radial, limits=None):
    fig = canvas(11.6, 4.35)
    axes = fig.subplots(1, 3, sharey=True)
    for ax, (key, _, w), title in zip(axes, cfg.cases, TITLES):
        a, b = [df[df.case == key] for df in [base, radial]]
        ax.fill_between(
            a.elapsed_ms,
            a.low_K,
            a.high_K,
            color="#e0ebf4",
            label="Archived scenario span",
        )
        ax.plot(a.elapsed_ms, a.mean_K, color=BLUE, lw=1.8, ls="--", label="One node")
        ax.plot(b.elapsed_ms, b.centre_K, color=ORANGE, lw=1.7, label="Spatial centre")
        ax.plot(b.elapsed_ms, b.mean_K, color=TEAL, lw=2.3, label="Spatial mean")
        ax.plot(b.elapsed_ms, b.edge_K, color=GREY, lw=1.5, label="Spatial rim")
        ax.axvline(w * 1e3, color=INK, lw=0.9, ls=":")
        ax.set_xlim(0, w * 1e3 + max(0.45, 6 * cfg.tau_us * 0.001))
        units = f"{w * 1e3:g} ms" if w >= 0.001 else f"{w * 1e6:g} µs"
        label(
            ax,
            title + "\n" + f"{cfg.power_mW:g} mW   /   {units}",
            "Elapsed time (ms)",
            "Temperature (K)" if ax == axes[0] else "",
        )
        ax.scatter(
            [0], [T0], zorder=6, marker="o", s=18, fc="white", ec=INK, clip_on=False
        )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=5
    )
    return fig


def map_profile(cfg, profiles, points):
    fig = canvas(10.7, 4.0)
    a, b = fig.subplots(1, 2, width_ratios=[1, 1.32])
    x = BEAM.R * 1e6
    q = np.linspace(-x, x, 401)
    radius = np.hypot(*np.meshgrid(q, q))
    temp = profiles[profiles.case == "short"]
    z = np.interp(radius, temp.r_um, temp.temperature_K)
    z[radius > x] = np.nan
    im = a.imshow(z, extent=(-x, x, -x, x), origin="lower", cmap="inferno", vmin=T0)
    fig.colorbar(im, ax=a, label="Temperature (K)", shrink=0.88)
    label(a, f"MoSe₂ at {cfg.short_us:g} µs", "x (µm)", "y (µm)", None)
    for case, tag, color, ls in [
        ("S2", f"MoSe₂ · {cfg.long_ms:g} ms", BLUE, "-"),
        ("short", f"MoSe₂ · {cfg.short_us:g} µs", ORANGE, "--"),
        ("S1", f"Graphene · {cfg.long_ms:g} ms", GREY, "-"),
    ]:
        u = profiles[profiles.case == case]
        b.plot(u.r_um, u.temperature_K, label=tag, lw=2.5, color=color, ls=ls)
    row = points[points.case == "short"].iloc[0]
    b.axhline(row.mean_K, color=TEAL, ls=":", label=f"Short mean · {row.mean_K:.1f} K")
    b.set(xlim=(0, 1.37), ylim=(T0 - 10, points.centre_K.max() + 45))
    b.annotate(
        "",
        (1.31, row.centre_K),
        (1.31, row.edge_K),
        arrowprops=dict(arrowstyle="<->", color=INK),
    )
    b.text(
        1.26,
        (row.centre_K + row.edge_K) / 2,
        f"{row.gradient_K:.0f} K",
        rotation=90,
        ha="center",
        va="center",
        bbox=dict(fc="white", ec="none", alpha=0.9, pad=1),
    )
    label(
        b,
        "Radial profiles at switch-off",
        "Distance from centre (µm)",
        "Temperature (K)",
    )
    b.legend(loc="lower left", ncols=2, fontsize=8)
    return fig


def time_scales(cfg):
    fig = canvas(10, 3.65)
    a, b = fig.subplots(1, 2)
    w = cfg.short_us * 1e-6
    t = np.geomspace(1e-11, max(w, 1e-3), 500)
    for boundary, name, color in [
        ("static", "Static rim", BLUE),
        ("dynamic", "Support storage", TEAL),
        ("fixed", "Fixed rim", ORANGE),
    ]:
        d, p = setup(cfg, "mose2", boundary=boundary)
        obs = d.observe(d.response(t, w, p))
        a.plot(t * 1e6, obs["mean"] + T0, lw=2, label=name, color=color)
    a.axvline(w * 1e6, color=INK, ls=":", lw=1)
    a.set_xscale("log")
    a.set(xlim=(1e-4, t[-1] * 1e6))
    label(
        a,
        "Film and support timescales",
        "Time after turn-on (µs, log scale)",
        "Disk mean (K)",
    )
    a.legend(loc="upper left")
    for tau, color in [(30, TEAL), (100, BLUE), (300, ORANGE), (1000, INK)]:
        d, p = setup(cfg, "mose2", tau_us=tau)
        mean, ss = modal_readout(d, p or 1e-6)
        u = np.linspace(0, 1.7 * w, 500)
        u = np.sort(np.r_[u, w, np.nextafter(w, np.inf), w + 1e-6])
        b.plot(u * 1e6, mean(u, w) / ss, label=f"{tau} µs", color=color, lw=2)
    b.axhline(0.95, color=GREY, ls="--", lw=1)
    b.axvline(w * 1e6, color=INK, ls=":", lw=1)
    b.set(xlim=(0, 1.7 * w * 1e6), ylim=(-0.02, 1.06))
    label(
        b,
        "Response to different rim time constants",
        "Elapsed time (µs)",
        "Fraction of steady mean rise",
    )
    b.legend(loc="lower left", ncols=2)
    return fig


def convergence(mesh, steps):
    fig = canvas(9.8, 3.3)
    axes = fig.subplots(1, 2)
    for a, d, x, title, xlab in zip(
        axes,
        [mesh, steps],
        ["rings", "steps_per_decade"],
        ["Space  ·  vs 320 rings", "Time  ·  implicit vs modal"],
        ["Number of radial cells", "Implicit steps per decade"],
    ):
        for k, key_label, c in [
            ("mean", "Disk mean", TEAL),
            ("centre", "Centre", BLUE),
            ("gradient", "Centre to rim", ORANGE),
        ]:
            a.loglog(
                d[x],
                d[k + "_max_rel_pct"],
                marker="o",
                ms=4,
                color=c,
                lw=2,
                label=key_label,
            )
        a.axhline(1, color=GREY, ls="--", lw=1)
        a.xaxis.set_major_locator(FixedLocator(d[x]))
        a.xaxis.set_major_formatter(ScalarFormatter())
        a.xaxis.set_minor_locator(FixedLocator([]))
        label(a, title, xlab, "Max. error / peak rise (%)" if a == axes[0] else "")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
    return fig


def sensitivity_map(corr):
    fig = canvas(10.6, 5.2)
    ax = fig.subplots()
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
    ax.set_yticks(
        range(11),
        [
            "Bare k",
            "Bare absorption",
            "Shared delivery",
            "Hot k factor",
            "Coated substrate A",
            "Precursor load",
            "Connected fraction",
            "Edge R factor",
            "Beam offset",
            "log₁₀ τ",
            "Graphene k",
        ],
    )
    ax.set_xticks(
        range(8),
        [
            "Mean",
            "Centre",
            "ΔT radial",
            "Rise ratio",
            ">500 K\ndwell",
            "Rise\nintegral",
            "95%\nmargin",
            "Graphene\nmean",
        ],
    )
    for (j, i), r in np.ndenumerate(corr.values):
        ax.text(
            i,
            j,
            f"{r:.2f}" if np.isfinite(r) else "—",
            ha="center",
            va="center",
            size=9,
            color="white" if abs(r) > 0.6 else INK,
        )
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, label="Spearman rank correlation", shrink=0.78)
    label(ax, "Which inputs move each prediction?", grid=None)
    return fig


def pairs(cfg, samples, points):
    fig = canvas(10.8, 4.1)
    a, b = fig.subplots(1, 2)
    z = a.scatter(
        samples.mean_long_K,
        samples.mean_short_K,
        c=np.log10(samples.tau_us),
        s=16,
        vmin=0,
        vmax=3,
        cmap="viridis",
        edgecolors="none",
        alpha=0.82,
    )
    lo = min(samples.mean_long_K.min(), samples.mean_short_K.min()) - 15
    hi = max(samples.mean_long_K.max(), samples.mean_short_K.max()) + 15
    a.plot([lo, hi], [lo, hi], ls="--", lw=1, color=GREY)
    a.set(xlim=(lo, hi), ylim=(lo, hi))
    a.scatter(
        points.mean_K.iloc[1],
        points.mean_K.iloc[2],
        marker="*",
        s=170,
        ec=INK,
        c=WARM,
        zorder=5,
        label="Reference",
    )
    a.legend(loc="upper left")
    label(
        a,
        "One marker per paired setting",
        f"{cfg.long_ms:g} ms mean (K)",
        f"{cfg.short_us:g} µs mean (K)",
    )
    c = fig.colorbar(z, ax=a, ticks=[0, 1, 2, 3], label="Support τ (µs)", shrink=0.82)
    c.ax.set_yticklabels(["1", "10", "100", "1000"])
    if cfg.power_mW == 0:
        b.set_axis_off()
        b.text(
            0.5,
            0.5,
            "Zero input power\nBoth rises vanish. Their ratio is undefined.",
            ha="center",
            va="center",
            color=INK,
            transform=b.transAxes,
        )
        return fig
    b.scatter(
        samples.tau_us,
        samples.rise_ratio,
        s=12,
        alpha=0.4,
        c=TEAL,
        label="Spatial scenarios",
    )
    u = np.geomspace(1, 1e3, 200)
    b.plot(
        u,
        fraction(cfg.short_us, u) / fraction(cfg.long_ms * 1e3, u),
        color=ORANGE,
        label="One node",
        lw=2,
    )
    b.set(xscale="log", xlim=(1, 1000))
    b.axhline(0.95, ls="--", lw=1, color=GREY)
    label(
        b,
        "Peak retention depends on the model",
        "Assumed τ (µs)",
        "Short / long mean rise",
    )
    b.legend(loc="lower left")
    return fig


def selection_map(cfg, tab, info):
    fig = canvas(11, 4.1)
    a, b = fig.subplots(1, 2, width_ratios=[1.17, 1])
    y = tab.pivot(index="tau_us", columns="width_us", values="spatial_fraction")
    X, Y = y.columns.to_numpy(), y.index.to_numpy()
    im = a.pcolormesh(
        X,
        Y,
        100 * y.to_numpy(),
        shading="auto",
        cmap="viridis",
        vmin=55,
        vmax=100,
        rasterized=True,
    )
    a.contour(
        X,
        Y,
        100 * y.to_numpy(),
        levels=[90, 95],
        colors=["#f9fcff", INK],
        linewidths=[1.5, 2],
    )
    a.plot(Y * np.log(20), Y, color=INK, lw=1.5, ls="--")
    a.scatter(
        [cfg.short_us, 1000, cfg.long_ms * 1000],
        [cfg.tau_us] * 3,
        color="white",
        ec=INK,
        s=46,
        zorder=4,
        clip_on=False,
    )
    a.set(xscale="log", yscale="log", xlim=(10, 1e4), ylim=(1, 2e3))
    fig.colorbar(im, ax=a, shrink=0.85, label="Steady rise reached (%)")
    label(
        a, "Passive reference  ·  disk mean", "Pulse width (µs)", "Support τ (µs)", None
    )
    if cfg.power_mW == 0:
        b.set_axis_off()
        b.text(
            0.5,
            0.5,
            "Zero input power\nNo thermal signal carries timing information.\nThe left panel is a unit-response map.",
            ha="center",
            va="center",
            transform=b.transAxes,
            color=INK,
        )
        return fig
    info = info[info.n_middle == 1].copy()
    info["time"] = info.middle_us.astype(float)
    info = info.sort_values("time")
    for name, color in zip(["30", "100", "300", "1000"], [TEAL, BLUE, ORANGE, GREY]):
        b.plot(info.time, info[f"I_{name}us"], color=color, label=f"{name} µs", lw=1.7)
    b.plot(
        info.time,
        info.min_information,
        color=INK,
        lw=2.5,
        marker="o",
        ms=3,
        label="Worst case",
    )
    b.set(xscale="log", yscale="log", ylim=(0.01, 50))
    b.legend(loc="upper left", bbox_to_anchor=(1, 0.99), ncols=1, fontsize=8)
    label(
        b,
        "Adding one temperature reading",
        "Interior read-out time (µs)",
        "Information on log τ",
    )
    return fig


def movie_plate(a):
    fig = canvas(11.9, 6.65)
    axes = fig.subplots(2, 4)
    for row, (m, tag) in enumerate([("S1", "Graphene"), ("S2", "MoSe₂")]):
        ax, b, c, d = axes[row]
        x, y = MOVIES[m]["after"]
        ax.imshow(a["raw"][m]["full80"], interpolation="nearest")
        ax.add_patch(Rectangle((x, y), 200, 200, ec=SKY, lw=1.6, fill=False))
        ax.set_title(f"{m}   {tag}  ·  9.2 mW", loc="left", size=11)
        for q, i, title in [
            (b, 75, "8.9 mW  ·  frame 75"),
            (c, 80, "9.2 mW  ·  frame 80"),
        ]:
            q.imshow(
                a["images"][m, i],
                cmap="gray",
                vmin=0,
                vmax=255,
                interpolation="nearest",
            )
            q.set_title(title, loc="left", size=11)
            length = (1 + row) / a["scales"][m]
            q.plot([10, 10 + length], [185, 185], color="white", lw=3)
            q.text(
                10,
                177,
                f"{1 + row} nm",
                color="white",
                weight="bold",
                size=8,
                bbox=dict(fc="black", alpha=0.6, ec="none", pad=1.5),
            )
        if m == "S1":
            c.add_patch(
                Rectangle((73, 45), 124, 124, ec=SKY, lw=1.3, fill=False, ls="--")
            )
            ang = np.deg2rad(20.5)
            for shift in (-10, 0, 10):
                c.plot(
                    153 - np.array([0, 69]) * np.sin(ang) + shift * np.cos(ang),
                    79 + np.array([0, 69]) * np.cos(ang) + shift * np.sin(ang),
                    color=WARM,
                    lw=1.2,
                )
        else:
            c.add_patch(Rectangle((0, 0), 96, 96, ec=SKY, lw=1.4, fill=False, ls="--"))
            c.add_patch(Circle((107, 89), 27, ec=WARM, lw=1.2, fill=False))
        f, p = a["spectra"][m, 80]
        size = 3 if row == 0 else 5.3
        log = np.log10(1 + p)
        d.imshow(
            log,
            origin="lower",
            extent=(
                f[0] - (f[1] - f[0]) / 2,
                f[-1] + (f[1] - f[0]) / 2,
                f[0] - (f[1] - f[0]) / 2,
                f[-1] + (f[1] - f[0]) / 2,
            ),
            cmap="magma",
            vmin=np.percentile(log, 35),
            vmax=np.percentile(log, 99.99),
        )
        g = a["peaks"].query("movie==@m and frame==80").iloc[0]
        u = g.peak_inv_nm * np.cos(np.deg2rad(g.direction_deg))
        v = g.peak_inv_nm * np.sin(np.deg2rad(g.direction_deg))
        d.scatter([u, -u], [v, -v], s=90, ec=SKY, fc="none", lw=1.4)
        d.set(xlim=(-size, size), ylim=(size, -size))
        d.text(
            0.04,
            0.04,
            f"{g.peak_inv_nm:.2f} nm⁻¹",
            transform=d.transAxes,
            color="white",
            size=9,
            weight="bold",
            bbox=dict(fc="black", alpha=0.74, ec="none", pad=2.5),
        )
        d.set_title("Local FFT  ·  log power", loc="left", size=11)
        for q in (ax, b, c, d):
            q.set_axis_off()
    fig.supxlabel(
        "Liu et al. (2021)   /   Movies S1 and S2   /   CC BY-NC 4.0   /   Registered crops, outlines, profiles and spectra added",
        size=9,
        color=GREY,
    )
    return fig


def microscopy_metrics(a):
    fig = canvas(11.2, 3.8)
    q, r, s = fig.subplots(1, 3)
    for (shift, tab), color in zip(
        a["profiles"].query("frame==80").groupby("offset_px"), [GREY, TEAL, ORANGE]
    ):
        q.plot(tab.s_nm, tab.smoothed, label=f"{shift:+} px", color=color, lw=1.7)
    q.legend(ncols=3, fontsize=7.6, loc="lower center", columnspacing=0.7)
    q.set_ylim(bottom=-10)
    label(
        q, "S1  ·  three strips", "Projected distance (nm)", "Intensity (8-bit units)"
    )
    tab = a["bands"].groupby("frame").mean_nm.agg(["min", "max", "median"])
    r.fill_between(
        tab.index, tab["min"], tab["max"], color=PALE, label="Profile choices"
    )
    r.plot(tab.index, tab["median"], color=TEAL, marker="o", ms=4, label="Median")
    fft = a["peaks"].query("movie=='S1' and frame>0")
    r.plot(fft.frame, fft.period_nm, color=ORANGE, marker="s", ms=3, label="FFT period")
    r.axvline(75.5, color=GREY, ls="--")
    r.set(xticks=[71, 73, 75, 76, 78, 80], ylim=(0.53, 0.825))
    r.legend(loc="lower left", fontsize=8)
    label(r, "S1  ·  adjacent spacing", "Frame index", "Projected spacing (nm)")
    for frame, col in [(0, GREY), (75, ORANGE), (80, BLUE)]:
        f, p = a["spectra"]["S2", frame]
        angle = np.deg2rad(49.0)
        u = np.linspace(2.5, 4.6, 301)
        z = np.array([np.sin(angle), np.cos(angle)])[:, None] * u
        from scipy.ndimage import map_coordinates

        profile = map_coordinates(p, z / (f[1] - f[0]) + len(f) // 2, order=1)
        s.plot(u, profile / profile.max(), lw=1.8, color=col, label=f"Frame {frame}")
    s.legend(loc="upper left", fontsize=8)
    label(
        s,
        "S2  ·  shared FFT peak",
        "Frequency along 49° (nm⁻¹)",
        "Power / trace maximum",
    )
    return fig


def interactive_plot(cfg, model):
    """Single compact view reused by ipywidgets and the static export."""
    d, p = setup(cfg, "mose2", model)
    w = cfg.short_us * 1e-6
    v = cfg.long_ms * 1e-3
    fig = canvas(10, 3.45)
    a, b = fig.subplots(1, 2)
    times = time_axis(w, cfg.tau_us * 1e-6, n=80)
    state = d.response(times, w, p)
    o = d.observe(state)
    idx = np.searchsorted(times, w)
    ref = d.observe(d.response([v], v, p)[0])["mean"]
    for k, color in [("centre", ORANGE), ("mean", TEAL), ("edge", GREY)]:
        a.plot(times * 1e6, o[k] + T0, color=color, lw=2, label=k.title())
    a.axvline(cfg.short_us, color=INK, lw=0.9, ls=":")
    a.axhline(T0 + ref, color=BLUE, lw=1, ls="--", label="Long mean")
    a.set_xlim(0, cfg.short_us + min(5 * cfg.tau_us, 2 * cfg.short_us))
    a.legend(loc="best", ncols=2, fontsize=8)
    label(a, "Coated MoSe₂  ·  temperature", "Elapsed time (µs)", "Temperature (K)")
    b.plot(
        np.r_[0.0, d.r, d.spot.R] * 1e6,
        T0 + np.r_[o["centre"][idx], state[idx, : d.n], o["edge"][idx]],
        color=ORANGE,
        lw=2.5,
    )
    b.axhline(o["mean"][idx] + T0, color=TEAL, lw=1.5, ls="--")
    label(b, "At switch-off", "Radial distance (µm)", "Temperature (K)")
    ratio = f"{100 * o['mean'][idx] / ref:.1f}%" if ref else "undefined at zero power"
    fig.supxlabel(
        f"Disk absorption {p * 1e6:.1f} µW    ·    Mean {T0 + o['mean'][idx]:.1f} K    ·    Centre − edge {o['gradient'][idx]:.1f} K    ·    Mean rise retained {ratio}",
        size=10,
    )
    return fig


def transport_laws(points):
    """Same projected CW slope versus the minimum slope for a passive contact."""
    from .study import calibration

    fig = canvas(10.7, 4.35)
    left, right = fig.subplots(1, 2, sharex=True)
    data = calibration()
    for ax, k, col, title in [
        (left, 59, "matched_rise_K", "59 W/(m K) at 300 K  ·  fitted rim"),
        (right, 20, "fixed_edge_rise_K", "20 W/(m K) at 400 K  ·  77 K rim"),
    ]:
        subset = points[(points.probe == "mean") & (points.k_ref_W_mK == k)]
        for p, c, ls in [(0, TEAL, "-"), (0.5, ORANGE, "--"), (1, BLUE, "-.")]:
            raw = subset[subset.exponent == p]
            ax.plot(
                np.r_[0, raw.power_mW],
                np.r_[0, raw[col]],
                color=c,
                lw=2,
                ls=ls,
                label=f"p = {p:g}",
            )
        ax.scatter(
            data.reported_power_mW,
            data.inferred_rise_K,
            marker="o",
            s=40,
            edgecolor=INK,
            facecolor="white",
            lw=1.5,
            zorder=6,
            label="Inverted EELS",
        )
        ax.set(xlim=(-1, 29), ylim=(-24, 590 if k == 59 else 945))
        label(
            ax,
            title,
            "Reported CW power (mW)",
            "Disk mean rise (K)" if k == 59 else "Minimum disk mean rise (K)",
        )
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncols=4)
    return fig
