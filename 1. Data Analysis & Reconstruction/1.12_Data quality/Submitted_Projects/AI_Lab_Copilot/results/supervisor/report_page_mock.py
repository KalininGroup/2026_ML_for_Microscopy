"""Mock of the redesigned one-page scan quality report (variant f).

Self-contained: placeholder noise stands in for the scan and the cut-out.
Run: conda run -n microhack python report_page_mock.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

# ---- values of the example scan -------------------------------------------------
NAME, ADVICE = "Clara_B_3", "To improve this scan: scan slower or raise the gain."
SIGNAL, NOISE, LAG, DETAIL, RADIUS = 0.20, 0.07, 0.10, 15.0, 40.0  # nm
SCAN_NM, CUT_NM = 1000.0, 92.0

# ---- design tokens ---------------------------------------------------------------
W, H = 7.2, 4.05  # inches, 16:9
INK, GREY, RULE = "#1a1a1a", "#5c5c5c", "#c9c9c9"
BLUE, BAND, ORANGE = "#1f6fd0", "#bcd6f5", "#d55e00"
GROUND, EDGE = "#e3ddd3", "#7d756a"
T_HEAD, T_HERO, T_NUM, T_LABEL, T_SMALL = 16, 22, 12.5, 9, 7.5
FONT = ["Segoe UI", "Arial", "DejaVu Sans"]


def box(fig, x: float, y: float, w: float, h: float):
    """Axes from a rectangle given in inches (origin bottom left), no frame."""
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.set_axis_off()
    return ax


def text(fig, x: float, y: float, s: str, **kw):
    """Figure text placed in inches."""
    return fig.text(x / W, y / H, s, **kw)


def placeholder(n: int = 512, grain: float = 3.0, seed: int = 4) -> np.ndarray:
    """Band-limited noise that looks roughly like a grainy AFM scan."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n)
    k = np.hypot(*np.meshgrid(f, f))
    z = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * np.exp(-(k * grain * 6) ** 2)).real
    return (z - z.mean()) / z.std()


def scale_bar(ax, width_nm: float, bar_nm: float, label: str, size: float, plate: tuple[float, float]) -> None:
    """Ink bar on a white plate, bottom left; axes run 0..width_nm, plate (w, h) as fractions of the width."""
    w = width_nm
    ax.add_patch(Rectangle((0.04 * w, 0.04 * w), plate[0] * w, plate[1] * w, facecolor="white", edgecolor="none"))
    ax.plot([0.075 * w, 0.075 * w + bar_nm], [0.08 * w] * 2, color=INK, lw=2.6, solid_capstyle="butt")
    ax.text(0.075 * w, 0.11 * w, label, fontsize=size, color=INK, va="bottom", ha="left")


def trailing(true: np.ndarray, dx: float, gap: float, where: np.ndarray) -> np.ndarray:
    """Recorded line: the surface smoothed (fixed first-order lag) and delayed until the overshoot in `where` equals gap."""
    smooth = np.empty_like(true)
    smooth[0] = true[0]
    a = dx / (3.0 + dx)
    for i in range(1, len(true)):
        smooth[i] = smooth[i - 1] + a * (true[i] - smooth[i - 1])
    x = np.arange(len(true)) * dx
    late = lambda d: np.interp(x - d, x, smooth)
    lo, hi = 0.0, 12.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (late(mid) - true)[where].max() < gap else (lo, mid)
    return late(hi)


def sketch(ax) -> None:
    """Cross-section: one wide tall bump, one narrow low bump, the recorded line with its two errors."""
    k = 10.0 / SIGNAL  # sketch units per nm in z; the wide bump is 10 units tall
    noise, lag = NOISE * k, LAG * k
    low = float(np.hypot(NOISE, LAG)) * k  # the narrow bump is as tall as both errors together
    x = np.linspace(0, 106, 2121)
    bump = lambda c, half, h: np.where(abs(x - c) < half, h * 0.5 * (1 + np.cos(np.pi * (x - c) / half)), 0.0)
    true = bump(41, 15, 10.0) + bump(92, 6, low)
    rec = trailing(true, x[1] - x[0], min(lag, 8.0), (x > 41) & (x < 70))
    floor = -12.5

    ax.set_xlim(0, 106)
    ax.set_ylim(floor, 22.5)
    ax.fill_between(x, floor, true, color=GROUND, lw=0)
    ax.fill_between(x, rec - noise, rec + noise, color=BAND, alpha=0.7, lw=0)
    ax.plot(x, true, color=EDGE, lw=1.1)
    ax.plot(x, rec, color=BLUE, lw=1.8)

    arrow = lambda a, b, c, lw=1.3: ax.annotate("", a, b, arrowprops=dict(arrowstyle="<->", color=c, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=7))

    def label(px, py, value, name, ha="center"):
        ax.text(px, py, value, fontsize=T_NUM, weight="bold", color=INK, ha=ha, va="bottom")
        ax.text(px, py - 0.3, name, fontsize=T_LABEL, color=INK, ha=ha, va="top")

    # noise: blue band, measured on the flat part before the wide bump
    arrow((9, -noise), (9, noise), BLUE, lw=1.4)
    label(1, 7.6, f"{NOISE:.2f} nm", "noise", ha="left")

    # structure height: ink arrow inside the wide bump, label above the summit
    arrow((41, 0), (41, 10), INK, lw=1.5)
    label(31, 16.6, f"{SIGNAL:.2f} nm", "structure height")
    ax.text(27, -5.2, "wide = tall", fontsize=T_SMALL, color=GREY, ha="center", va="center")

    # feedback lag: orange, on the falling flank where the tip is still too high
    side = (x > 41) & (x < 62)
    i = np.flatnonzero(side)[np.argmax((rec - true)[side])]
    tx, ty = x[i], rec[i]
    ax.add_patch(Polygon([[tx, ty], [tx - 3.2, ty + 10.5], [tx + 3.2, ty + 10.5]], closed=True, facecolor="#4d4d4d", edgecolor="none"))
    ax.text(tx, ty + 8.2, "tip", fontsize=T_SMALL, color="white", ha="center", va="center")
    arrow((tx, true[i]), (tx, ty), ORANGE, lw=1.6)
    ax.plot([tx, tx], [true[i], -3.2], color=ORANGE, lw=0.8)
    label(tx, -7.4, f"{LAG:.2f} nm", "feedback lag")
    ax.annotate("", (tx + 15, ty + 8.2), (tx + 5.5, ty + 8.2), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9, mutation_scale=7))
    ax.text(tx + 16, ty + 8.2, "scan", fontsize=T_SMALL, color=GREY, va="center")

    # smallest reliable detail: ink bracket over the narrow bump
    top = low + noise + 2.6
    for edge in (86, 98):
        ax.plot([edge, edge], [0.4, top + 0.8], color=INK, lw=0.7, ls=(0, (2, 2)))
    arrow((86, top), (98, top), INK)
    ax.text(92, top + 0.9, f"{DETAIL:.0f} nm", fontsize=T_NUM, weight="bold", color=INK, ha="center", va="bottom")
    ax.text(92, -5.2, "narrow = low", fontsize=T_SMALL, color=GREY, ha="center", va="center")


def main() -> None:
    """Draw the page and save it next to this script."""
    with plt.rc_context({"font.family": FONT, "text.color": INK}):
        fig = plt.figure(figsize=(W, H), facecolor="white")
        m = 0.26
        text(fig, m, 3.74, f"Scan quality  |  {NAME}", fontsize=T_LABEL, color=GREY)
        text(fig, m, 3.40, ADVICE, fontsize=T_HEAD, weight="bold")
        text(fig, m, 0.14, "Judged from this one scan, without a reference. Sketch, not to scale.", fontsize=T_SMALL, color=GREY)

        # left: the whole scan
        side, y0 = 2.82, 0.40
        z = placeholder()
        lim = np.percentile(z, [1, 99])
        a = box(fig, m, y0, side, side)
        a.imshow(z, cmap="gray", vmin=lim[0], vmax=lim[1], extent=(0, SCAN_NM, 0, SCAN_NM), interpolation="bilinear")
        scale_bar(a, SCAN_NM, 200, "200 nm", T_LABEL, (0.26, 0.15))
        c0 = 0.5 * (SCAN_NM - CUT_NM)
        a.add_patch(Rectangle((c0, c0), CUT_NM, CUT_NM, fill=False, edgecolor="white", lw=2.6))
        a.add_patch(Rectangle((c0, c0), CUT_NM, CUT_NM, fill=False, edgecolor=INK, lw=1.2))

        # right, top: the sketch
        x1 = m + side + 0.30
        w1 = W - m - x1
        cut = 1.06
        sketch(box(fig, x1, y0 + cut + 0.20, w1, side - cut - 0.20))
        fig.add_artist(plt.Line2D([x1 / W, (W - m) / W], [(y0 + cut + 0.10) / H] * 2, color=RULE, lw=0.6))

        # right, bottom: magnified cut-out, the lateral result, the tip
        n = z.shape[0]
        i0, i1 = int(c0 / SCAN_NM * n), int((c0 + CUT_NM) / SCAN_NM * n)
        c = box(fig, x1, y0, cut, cut)
        c.imshow(z[i0:i1, i0:i1], cmap="gray", vmin=lim[0], vmax=lim[1], extent=(0, CUT_NM, 0, CUT_NM), interpolation="bicubic")
        c.add_patch(Rectangle((0, 0), CUT_NM, CUT_NM, fill=False, edgecolor=INK, lw=2.4))
        scale_bar(c, CUT_NM, DETAIL, f"{DETAIL:.0f} nm", T_SMALL, (0.40, 0.20))
        tx = x1 + cut + 0.16
        text(fig, tx, y0 + 0.66, f"{DETAIL:.0f} nm", fontsize=T_HERO, weight="bold", va="baseline")
        text(fig, tx + 0.98, y0 + 0.78, "smallest", fontsize=T_LABEL, va="baseline")
        text(fig, tx + 0.98, y0 + 0.64, "reliable detail", fontsize=T_LABEL, va="baseline")
        text(fig, tx, y0 + 0.24, "No sign of a blunt tip", fontsize=T_LABEL + 1, weight="bold", va="baseline")
        text(fig, tx, y0 + 0.07, f"radius at most {RADIUS:.0f} nm", fontsize=T_SMALL, color=GREY, va="baseline")

        out = Path(__file__).with_name("report_page_mock.png")
        fig.savefig(out, dpi=300, facecolor="white")
        print("saved", out)
        from PIL import Image

        small = Image.open(out)
        small.resize((532, round(532 * small.height / small.width)), Image.LANCZOS).save(out.with_name("report_page_mock_9cm.png"))


if __name__ == "__main__":
    main()
