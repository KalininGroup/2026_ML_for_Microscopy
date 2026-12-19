"""Project figures. Conventions: Δf in grey (light = more repulsive), magnitudes in a single sequential hue, scale
bar instead of axes on images, discreet grid and axes."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID, ACCENT = "#1f2328", "#6b7280", "#e5e7eb", "#2f6fb0"
SEQ = plt.get_cmap("Blues").copy(); SEQ.set_bad("#f3f4f6")
GRAY = plt.get_cmap("gray").copy()


def style():
    plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 150, "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 5,
                         "axes.titlesize": 9, "axes.titleweight": "regular", "figure.constrained_layout.use": True})


def scalebar(ax, dx_A: float, length_A: float = 5.0, color="white"):
    ny, nx = ax.images[0].get_array().shape
    x0, y0, n = 0.05 * nx, 0.94 * ny, length_A / dx_A
    ax.plot([x0, x0 + n], [y0, y0], color=color, lw=2.5, solid_capstyle="butt")
    ax.text(x0 + n / 2, y0 - 0.02 * ny, f"{length_A:g} Å", color=color, ha="center", va="bottom", fontsize=7)


def _image(ax, img, cmap, vmin=None, vmax=None):
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def montage(stack, ncols: int = 7, percentiles=(1, 99)):
    """Todos los cortes Δf de la pila, del más cercano al más lejano. Contraste por corte (solo visual)."""
    nz = len(stack.z_A); nrows = int(np.ceil(nz / ncols))
    aspect = stack.shape[1] / stack.shape[2]
    fig, axs = plt.subplots(nrows, ncols, figsize=(1.75 * ncols, 1.75 * aspect * nrows + 0.3 * nrows), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, z, img in zip(axs.ravel(), stack.z_A, stack.df_Hz):
        ax.axis("on")
        lo, hi = np.percentile(img, percentiles)
        _image(ax, img, GRAY, lo, hi)
        ax.set_title(f"Z = {z:.2f} Å\n{lo:+.1f} … {hi:+.1f} Hz", fontsize=7, color=MUTED)
    scalebar(axs[0, 0], stack.dx_A)
    return fig


def quality(stack, drift=None):
    """Ruido y nivel del sustrato por corte; deriva medida en barridos repetidos (si se pasa la tabla)."""
    n = 3 if drift is not None and len(drift) else 2
    fig, axs = plt.subplots(1, n, figsize=(3.4 * n, 2.6))
    axs[0].plot(stack.z_A, stack.noise_Hz, "o-", color=ACCENT)
    axs[0].set(xlabel="piezo Z (Å)", ylabel="noise per pixel (Hz)", ylim=(0, None))
    axs[1].plot(stack.z_A, stack.offset_Hz, "o-", color=ACCENT)
    axs[1].set(xlabel="piezo Z (Å)", ylabel="substrate Δf, edge median (Hz)")
    if n == 3:
        drift = drift[drift.fiable]
        axs[2].plot(drift.dt_h, drift.deriva_A, "o", color=ACCENT)
        for r in drift.itertuples():
            axs[2].annotate(f"#{r.scan_a}→#{r.scan_b}", (r.dt_h, r.deriva_A), textcoords="offset points",
                            xytext=(5, 4), fontsize=7, color=MUTED)
        axs[2].set(xlabel="time between scans (h)", ylabel="lateral shift (Å)", xlim=(0, None), ylim=(0, None))
    return fig


def zmin_figure(stack, zm: dict):
    """Corte más cercano, mapa z* (altura del mínimo de Δf), su incertidumbre estadística y su sensibilidad al registro."""
    aspect = stack.shape[1] / stack.shape[2]
    fig, axs = plt.subplots(1, 4, figsize=(11.5, 2.9 * aspect + 0.9))
    lo, hi = np.percentile(stack.df_Hz[0], (1, 99))
    _image(axs[0], stack.df_Hz[0], GRAY, lo, hi); axs[0].set_title(f"Δf, closest slice (Z = {stack.z_A[0]:.2f} Å)")
    scalebar(axs[0], stack.dx_A)
    on = zm["molecula"] & zm["valid"]
    z = np.where(on, zm["z_star_A"] - zm["z_star_A"][on].min(), np.nan)
    zm = dict(zm, sigma_z_A=np.where(on, zm["sigma_z_A"], np.nan),
              z_star_registrada_A=np.where(on, zm["z_star_registrada_A"], np.nan))
    panels = [(z, "relative z* (Å)", np.nanpercentile(z, 99)),
              (zm["sigma_z_A"], "statistical uncertainty (Å)", np.nanpercentile(zm["sigma_z_A"], 99)),
              (np.abs(zm["z_star_A"] - zm["z_star_registrada_A"]), "change in z* on registration (Å)", None)]
    for ax, (img, title, vmax) in zip(axs[1:], panels):
        vmax = vmax if vmax is not None else np.nanpercentile(img, 99)
        im = _image(ax, np.ma.masked_invalid(img), SEQ, 0, vmax)
        ax.set_title(title)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); cb.outline.set_visible(False)
    return fig


# ---- Diapositivas (17-12): paleta de referencia de la skill dataviz (slots 1–3 validados en todas las parejas, modo
# claro) y tipografía para PNG que se muestran a ~13 cm de ancho en una diapositiva 16:9.
S_BLUE, S_ORANGE, S_AQUA = "#257de0", "#f47230", "#00b894"
S_TEXT, S_TEXT2, S_GRID, S_NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
S_SEQ = plt.get_cmap("Blues")


def slide_style(base=11):
    """Estilo para figuras de diapositiva: texto ≥ 10 pt a 100 %, ejes y rejilla discretos, sin marco superior/derecho."""
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 220, "font.size": base, "axes.titlesize": base + 1,
                         "axes.labelsize": base, "xtick.labelsize": base - 1, "ytick.labelsize": base - 1,
                         "legend.fontsize": base - 1, "axes.edgecolor": S_NEUTRAL, "axes.labelcolor": S_TEXT,
                         "text.color": S_TEXT, "xtick.color": S_TEXT2, "ytick.color": S_TEXT2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                         "grid.color": S_GRID, "grid.linewidth": 0.6, "lines.linewidth": 2, "legend.frameon": False,
                         "axes.titleweight": "bold", "figure.constrained_layout.use": True,
                         "font.family": "DejaVu Sans"})
