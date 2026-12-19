"""Figure for microscopists: what fools the models, seen in the SEM images (post hoc, descriptive).

    .venv/Scripts/python.exe -I scripts/fig_what_fools_the_models.py    # results/figures/what_fools_the_models.png

Row A, the light shell (Q980_9h_AC_Overview_Vilella, held 9 h at 980 C, one crop):
  slow BSE | the labelled carbide split into dark core and lighter shell | the fast BSE scan with the labelled
  carbide that at least two of the three main models miss (same core / shell colours).
  Core and shell: the split of scripts/e16_evaluate.py (pilot shell.py): slow BSE smoothed (sigma 2), two-tone
  mixture on the 9 x 9-eroded label interior, light = label above the cut. The main models are the starter-only
  outer models of the held-out specimen (cached maps, cache/probs/outer_Q980_9h_AC/seed0-2), as
  scripts/fig_shell_misses.py. Checked: the share of light and dark interior missed (three seeds averaged)
  equals results/e16_shells/diagnosis.csv (37.7 % and 0.6 %).
Row B, the dark edge band (AsCast_Detail_Nital, one crop): slow BSE | the band tinted | carbide area fraction
  with the band counted, the label, and the band not counted. The band is detect_band() of
  scripts/e21_count_both_ways.py with its fixed settings (imported, not copied); the three fractions are checked
  against results/e21_count_both_ways/rows.csv (65.4, 62.0, 52.0 %).

CPU only, no model is run, data/e19 is never opened, src/ours is not imported. Uses held-out labels (a
diagnosis after all decisions, as E16 and E21). Colours from a colour-blind-safe set (blue, gold, purple).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "figures" / "what_fools_the_models.png"

SHELL_ROI, SHELL_FOLD = "Q980_9h_AC_Overview_Vilella", "outer_Q980_9h_AC"
SHELL_CROP = (80, 704, 320)  # top, left, side (px): one carbide with a dark core and a lighter shell, and a ring
BAND_ROI = "AsCast_Detail_Nital"
BAND_CROP = (0, 384, 512)
PIXEL_UM = {"Overview": 0.1042, "Detail": 0.0192}  # as scripts/e21_count_both_ways.py
SEEDS = (0, 1, 2)

CORE, SHELL, BAND = (100, 143, 255), (255, 176, 0), (120, 94, 240)  # IBM colour-blind-safe blue, gold, purple
TEXT, TEXT2 = "#191919", "#555555"


def load_e21():
    spec = importlib.util.spec_from_file_location("e21_count_both_ways", ROOT / "scripts" / "e21_count_both_ways.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["e21_count_both_ways"] = mod
    spec.loader.exec_module(mod)
    return mod


def tint(grey: np.ndarray, layers, alpha: float) -> np.ndarray:
    """RGB uint8 from a grey image with each (mask, colour) blended in."""
    rgb = np.repeat(np.asarray(grey, np.float32)[..., None], 3, axis=2)
    for mask, colour in layers:
        rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.array(colour, np.float32)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def swatch(grey: np.ndarray, mask: np.ndarray, colour, alpha: float) -> tuple:
    """The colour a tinted region shows: the colour blended with the median grey under the mask (0-1 RGB)."""
    g = float(np.median(np.asarray(grey, np.float32)[mask]))
    return tuple(((1 - alpha) * g + alpha * np.array(colour, np.float32)) / 255)


def shell_row(e21) -> dict:
    slow = np.load(DATA / "images" / f"{SHELL_ROI}__bse_high.npy")
    fast = np.load(DATA / "images" / f"{SHELL_ROI}__bse_low.npy")
    lab = np.load(DATA / "labels" / f"{SHELL_ROI}.npy") > 0
    s2 = e21.smooth_shell(slow, 2.0)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    inn = cv2.erode(lab.astype(np.uint8), se) > 0
    fit = e21.fit_two_tones(s2[inn])
    light = lab & (s2 > fit["t"])
    dark = lab & ~light
    maps = [np.load(ROOT / f"cache/probs/{SHELL_FOLD}/seed{s}/{SHELL_ROI}__bse_low.npy").astype(np.float32) > 0.5
            for s in SEEDS]
    ps = np.mean(maps, 0)
    miss_light = 100 * float((1 - ps)[light & inn].mean())
    miss_dark = 100 * float((1 - ps)[dark & inn].mean())
    diag = pd.read_csv(ROOT / "results" / "e16_shells" / "diagnosis.csv")
    ref = diag[(diag.model == "starter-only") & (diag.roi == SHELL_ROI)].iloc[0]
    if abs(miss_light - ref.miss_light) > 0.01 or abs(miss_dark - ref.miss_dark) > 0.01:
        raise SystemExit(f"miss {miss_light:.2f} / {miss_dark:.2f} differs from diagnosis.csv "
                         f"({ref.miss_light:.2f} / {ref.miss_dark:.2f})")
    missed = lab & ~(np.sum(maps, 0) >= 2)  # labelled carbide missed by at least two of the three models
    t, l, s = SHELL_CROP
    sl = (slice(t, t + s), slice(l, l + s))
    in_crop = 100 * float((missed & light)[sl].sum() / light[sl].sum())
    print(f"{SHELL_ROI}: light / dark interior missed on the fast scan {miss_light:.1f} / {miss_dark:.1f} % "
          f"(diagnosis.csv); in the crop, shell missed by >= 2 of 3 models: {in_crop:.1f} %")
    return {
        "panels": [
            tint(slow[sl], [], 0),
            tint(slow[sl], [(dark[sl], CORE), (light[sl], SHELL)], 0.55),
            tint(fast[sl], [((missed & dark)[sl], CORE), ((missed & light)[sl], SHELL)], 0.7),
        ],
        "core": swatch(slow[sl], dark[sl], CORE, 0.55), "shell": swatch(slow[sl], light[sl], SHELL, 0.55),
        "pixel_um": PIXEL_UM["Overview"], "miss_light": miss_light, "miss_dark": miss_dark,
    }


def band_row(e21) -> dict:
    img = np.load(DATA / "images" / f"{BAND_ROI}__bse_high.npy")
    lab = np.load(DATA / "labels" / f"{BAND_ROI}.npy").astype(bool)
    official = 100 * float(lab.mean())
    dy, dx, _, _ = e21.edge_offset(lab, img)
    b = e21.detect_band(img, lab, e21.offset_size(dy, dx))
    counted, not_counted, rng = e21.band_fractions(official, b)
    ref = pd.read_csv(ROOT / "results" / "e21_count_both_ways" / "rows.csv").set_index("field").loc[BAND_ROI]
    for got, want in ((counted, ref.with_band_pct), (not_counted, ref.without_band_pct), (official, ref.official_pct)):
        if abs(got - want) > 0.01:
            raise SystemExit(f"{BAND_ROI}: {got:.3f} differs from rows.csv ({want:.3f})")
    print(f"{BAND_ROI}: band counted {counted:.1f} %, label {official:.1f} %, band not counted {not_counted:.1f} % "
          f"(range {rng:.1f} points)")
    t, l, s = BAND_CROP
    sl = (slice(t, t + s), slice(l, l + s))
    return {"panels": [tint(img[sl], [], 0), tint(img[sl], [(b["band"][sl], BAND)], 0.85)],
            "band": swatch(img[sl], b["band"][sl], BAND, 0.85),
            "pixel_um": PIXEL_UM["Detail"], "counted": counted, "label": official, "not_counted": not_counted}


def scale_bar(ax, side_px: int, pixel_um: float, bar_um: float, fs: float) -> None:
    import matplotlib.patheffects as pe

    n = bar_um / pixel_um
    x0, y0 = 0.06 * side_px, 0.91 * side_px
    ax.plot([x0, x0 + n], [y0, y0], color="white", lw=2.6, solid_capstyle="butt",
            path_effects=[pe.Stroke(linewidth=4.0, foreground="black"), pe.Normal()])
    ax.text(x0 + n / 2, y0 - 0.035 * side_px, f"{bar_um:g} µm", color="white", ha="center", va="bottom",
            fontsize=fs, fontweight="bold", path_effects=[pe.withStroke(linewidth=1.6, foreground="black")])


def make_figure(a: dict, b: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})
    W = 3.6                       # design width in inches: readable at half a page
    m, gap = 0.03, 0.05           # side margin and gap between panels (in)
    p = (W - 2 * m - 2 * gap) / 3  # panel side (in)
    head, title, bottom = 0.19, 0.15, 0.03
    H = 2 * (head + title + p) + 0.06 + bottom
    fig = plt.figure(figsize=(W, H), dpi=400)
    FS, FT, FH = 6.6, 6.8, 7.4    # scale bars, panel titles, row heads (pt)

    def box(row, col):
        top = H - row * (head + title + p + 0.06) - head - title
        return [(m + col * (p + gap)) / W, (top - p) / H, p / W, p / H]

    def head_text(row, txt):
        y = H - row * (head + title + p + 0.06) - 0.02
        fig.text(m / W, y / H, txt, fontsize=FH, fontweight="bold", va="top", ha="left")

    head_text(0, "A   Light shell  (9 h at 980 °C, Vilella etch)")
    head_text(1, "B   Dark edge band  (as cast, Nital etch)")
    for col, img in enumerate(a["panels"]):
        ax = fig.add_axes(box(0, col))
        ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off()
        scale_bar(ax, img.shape[0], a["pixel_um"], 10, FS)
    for col, img in enumerate(b["panels"]):
        ax = fig.add_axes(box(1, col))
        ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off()
        scale_bar(ax, img.shape[0], b["pixel_um"], 2, FS)
        if col == 0:  # BAND_CROP: smooth grey carbide at the left, bright etched matrix in the middle
            for (fx, fy), word in (((0.04, 0.36), "carbide"), ((0.38, 0.6), "matrix")):
                ax.text(fx * img.shape[1], fy * img.shape[0], word, fontsize=FS, ha="left", va="center", color=TEXT,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8))

    def ptitle(row, col, parts):
        """Panel title; parts = list of (text, colour or None); a colour draws a swatch before the text."""
        x = (m + col * (p + gap)) / W
        y = (H - row * (head + title + p + 0.06) - head - title + 0.035) / H
        for txt, colour in parts:
            if colour is not None:
                fig.patches.append(Rectangle((x, y), 0.075 / W, 0.075 / H, transform=fig.transFigure,
                                             facecolor=colour, edgecolor="none"))
                x += 0.1 / W
            t = fig.text(x, y, txt, fontsize=FT, va="bottom", ha="left")
            fig.canvas.draw()
            bb = t.get_window_extent().transformed(fig.transFigure.inverted())
            x = bb.x1 + 0.07 / W

    ptitle(0, 0, [("Slow scan", None)])
    ptitle(0, 1, [("core", a["core"]), ("shell", a["shell"])])
    ptitle(0, 2, [("Fast scan: missed", None)])
    ptitle(1, 0, [("Slow scan", None)])
    ptitle(1, 1, [("dark band", b["band"])])
    ptitle(1, 2, [("Carbide, % of area", None)])

    ax = fig.add_axes(box(1, 2))
    rows = (("band counted", b["counted"]), ("label", b["label"]), ("band not counted", b["not_counted"]))
    grey, dark = "#a3a3a3", "#5a5a5a"
    for i, (name, val) in enumerate(rows):
        y = 2 - i
        if name == "band counted":  # the part without the band, then the band itself
            ax.barh(y, b["not_counted"], height=0.36, color=grey, lw=0)
            ax.barh(y, val - b["not_counted"], left=b["not_counted"], height=0.36, color=b["band"], lw=0)
        else:
            ax.barh(y, val, height=0.36, color=dark if name == "label" else grey, lw=0)
        ax.text(0, y + 0.25, name, fontsize=FT, va="bottom", ha="left", color=TEXT)
        ax.text(val + 2, y, f"{val:.1f}", fontsize=FT, va="center", ha="left", color=TEXT, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.4, 2.8)
    ax.set_axis_off()
    fig.savefig(path, dpi=400, facecolor="white")
    plt.close(fig)


def main() -> int:
    e21 = load_e21()
    a, b = shell_row(e21), band_row(e21)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    make_figure(a, b, OUT)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
