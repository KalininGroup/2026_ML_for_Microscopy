"""Publication methodology figure: the implemented Phase 1-3B workflow.

Usage::

    python -m src.phase3b.methodology_diagram

Writes ``results/phase3b/figures/methodology_diagram.{svg,pdf,png}``: SVG with text kept as editable text, PDF
with embedded TrueType fonts, PNG at 600 dpi. The figure is single-column width (3.40 in) and is placed at 100 %
in the two-page paper, so the printed type sizes are the sizes set here (6.3 pt body, 7 pt headings). The same
file is used in the README and the full paper.

The seven numbered stages are the stages actually implemented. The frozen 26-feature arm is drawn dashed and
grey because it is the comparison arm (its features enter the selection only as F26+S / P2+S candidates and in
the frozen-only comparison procedure). The three small 5x5 matrices are *schematics* of the ten frame-pair
comparisons (upper triangle, i < j) and of the two temporal models fitted to them; measured matrices for real
development cases are shown in ``pair_matrix_physics`` (``physics_figure.py``). The stated final model is
checked against the committed manifest and coefficient table.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

from src.phase3b.config import FIGURES_DIR, RESULTS  # noqa: E402

FONT = "Liberation Sans"          # metric-compatible with Arial / Helvetica
INK, INK2, RULE = "#1f2933", "#52606d", "#9aa5b1"
SHARED_FILL = "#f5f7f9"
NEW, NEW_FILL = "#1f4e79", "#edf3f9"
FROZEN, FROZEN_FILL = "#8a939c", "#ffffff"
INSTRUMENT, BEAM = "#f47230", "#00b894"   # class colours used by every results figure
KIND = {"shared": (RULE, SHARED_FILL, "-", INK2), "new": (NEW, NEW_FILL, "-", NEW),
        "frozen": (FROZEN, FROZEN_FILL, (0, (3.2, 2.0)), FROZEN)}


def _check_final_model() -> int:
    manifest = json.loads((RESULTS / "final" / "final_model_manifest.json").read_text())
    assert manifest["selected_candidate"] == "lda|S", manifest["selected_candidate"]
    n_features = len(pd.read_csv(RESULTS / "final_model_coefficients.csv", index_col=0))
    assert n_features == 6, n_features
    return n_features


# ------------------------------------------------------------------------------------------------ primitives
class Canvas:
    """Figure whose data coordinates are inches with the origin at the top-left (y grows downwards)."""

    def __init__(self, w: float, h: float, body: float, head: float):
        plt.rcParams.update({"font.family": FONT, "svg.fonttype": "none", "pdf.fonttype": 42,
                             "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic",
                             "mathtext.bf": f"{FONT}:bold"})
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)
        self.ax.axis("off")
        self.body, self.head = body, head

    def text(self, x, y, s, size=None, color=INK, **kw):
        kw.setdefault("va", "top")
        kw.setdefault("ha", "left")
        return self.ax.text(x, y, s, fontsize=size or self.body, color=color, **kw)

    def box(self, x, y, w, h, num, title, lines=(), kind="shared", pad=0.065, line_gap=1.34):
        edge, fill, ls, badge = KIND[kind]
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.035",
                                         lw=0.75, ec=edge, fc=fill, ls=ls, zorder=1))
        r = self.head * 0.68 / 72
        bx, by = x + pad + r, y + pad + r
        self.ax.add_patch(Circle((bx, by), r, fc=badge, ec="none", zorder=3))
        self.ax.text(bx, by, str(num), fontsize=self.head - 1.2, color="white", fontweight="bold",
                     ha="center", va="center_baseline", zorder=4)
        th = self.head * 1.22 / 72
        title_color = INK2 if kind == "frozen" else INK
        for k, t in enumerate(title.split("\n")):
            self.ax.text(bx + r + 0.05, by + k * th, t, fontsize=self.head, fontweight="bold",
                         color=title_color, ha="left", va="center_baseline", zorder=4)
        yb = by + (title.count("\n")) * th + r + 0.055
        lh = self.body * line_gap / 72
        for k, line in enumerate(lines):
            style = {}
            if isinstance(line, tuple):
                line, style = line
            self.text(x + pad, yb + k * lh, line, color=style.pop("color", INK2 if kind != "new" else INK),
                      zorder=4, **style)
        return {"top": (x + w / 2, y), "bottom": (x + w / 2, y + h), "left": (x, y + h / 2),
                "right": (x + w, y + h / 2), "x": x, "y": y, "w": w, "h": h, "text_y": yb, "lh": lh}

    def arrow(self, pts, color=INK2, dashed=False, lw=0.8, head=0.055):
        pts = [np.asarray(p, float) for p in pts]
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, color=color, lw=lw, ls=(0, (3.2, 2.0)) if dashed else "-",
                     solid_capstyle="butt", zorder=2)
        end, prev = pts[-1], pts[-2]
        d = (end - prev) / np.linalg.norm(end - prev)
        n = np.array([-d[1], d[0]])
        tip = end
        base = end - d * head
        tri = np.array([tip, base + n * head * 0.42, base - n * head * 0.42])
        self.ax.add_patch(plt.Polygon(tri, closed=True, fc=color, ec="none", zorder=2))

    def pair_glyph(self, x, y, cell, values, color, outline=RULE):
        """5x5 frame-pair matrix: upper triangle (i < j, the ten pair comparisons) shaded by `values`."""
        white = np.ones(3)
        c = np.asarray(to_rgb(color))
        for i in range(5):
            for j in range(5):
                if j < i:
                    continue
                if i == j:
                    self.ax.add_patch(Rectangle((x + j * cell, y + i * cell), cell, cell, fc="#e4e7eb",
                                                ec="white", lw=0.35, zorder=3))
                    continue
                v = float(values[i][j])
                self.ax.add_patch(Rectangle((x + j * cell, y + i * cell), cell, cell,
                                            fc=white + (c - white) * (0.12 + 0.88 * v), ec="white", lw=0.35,
                                            zorder=3))
        # frame index ticks (1..5) along the top edge, kept tiny
        for k in range(5):
            self.ax.text(x + (k + 0.5) * cell, y - 0.012, str(k + 1), fontsize=self.body - 2.2, color=INK2,
                         ha="center", va="bottom", zorder=4)

    def frame_stack(self, x, y, s, n=5, step=0.05):
        """Five offset frame outlines (the five-frame series)."""
        for k in range(n - 1, -1, -1):
            self.ax.add_patch(Rectangle((x + k * step, y + (n - 1 - k) * step), s, s, fc="white", ec=INK2,
                                        lw=0.55, zorder=3 + (n - k)))

    def save(self, stem: str):
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 600})):
            self.fig.savefig(FIGURES_DIR / f"{stem}.{ext}", facecolor="white", **kw)
        plt.close(self.fig)


GENERIC = [[0.35] * 5 for _ in range(5)]
STEP = [[1.0 if (i <= 1 < j) else 0.04 for j in range(5)] for i in range(5)]       # onset at frame 3
PROGRESSIVE = [[(j - i) / 4 for j in range(5)] for i in range(5)]                   # change grows with |i-j|


# ------------------------------------------------------------------------------------------------ layout
def draw(n_feat: int, stem: str = "methodology_diagram") -> None:
    """Single-column layout: (1 -> 2) / (3 | 4) / 5 / (6 -> 7)."""
    W, m, gap, hgap = 3.40, 0.02, 0.125, 0.16
    cv = Canvas(W, 3.50, body=6.3, head=7.0)
    IW = W - 2 * m
    hw = (IW - hgap) / 2                      # half-width box
    hr = 0.60                                 # height of the half-width rows

    # row 1: data -> registration
    y1 = m
    b1 = cv.box(m, y1, hw, hr, 1, "TEM image series",
                ["90 cases × 5 frames, 2 s apart", "112 × 112 px, Poisson counts", "+ stage log · 30 dev / 60 test"])
    cv.frame_stack(m + hw - 0.30, y1 + 0.05, 0.13, step=0.027)
    x2 = m + hw + hgap
    b2 = cv.box(x2, y1, hw, hr, 2, "Stage-guided registration",
                ["frames aligned to the logged", "stage position (sub-pixel);", "unlogged drift measured"])
    cv.arrow([(m + hw, y1 + hr / 2), (x2, y1 + hr / 2)])

    # row 2: frozen comparison arm | pairwise diagnostics
    y3 = y1 + hr + gap + 0.03
    wf, hs = 1.00, 1.37
    xs, ws = m + wf + 0.07, IW - wf - 0.07
    b3 = cv.box(m, y3, wf, hs, 3, "Frozen 26\nfeatures",
                ["Phase 2 (20) + 3A (6)", "case-level summaries", "of change vs frame 1:",
                 "registration, detector,", "Fourier, intensity", "",
                 ("comparison arm", {"style": "italic", "color": FROZEN})], kind="frozen")
    b4 = cv.box(xs, y3, ws, hs, 4, "Pairwise diagnostics S (11)",
                ["smooth σ = 1.5 px · align within ±4 px of stage"], kind="new")
    cell = 0.062
    gx = xs + 0.075
    gy = b4["text_y"] + b4["lh"] + 0.085
    cv.pair_glyph(gx, gy, cell, GENERIC, NEW)
    cv.text(gx + 5 * cell + 0.07, gy - 0.01,
            "10 frame-pair residuals $R_{ij}$\nin units of Poisson variance\n(≈ 0 when only noise)", linespacing=1.22)
    gy2 = gy + 5 * cell + 0.10
    cv.pair_glyph(gx, gy2, cell, STEP, INSTRUMENT)
    cv.text(gx + 5 * cell + 0.06, gy2 + 0.035, "abrupt step\n→ instrument", linespacing=1.22)
    gx3 = xs + 1.15
    cv.pair_glyph(gx3, gy2, cell, PROGRESSIVE, BEAM)
    cv.text(gx3 + 5 * cell + 0.06, gy2 + 0.035, "progressive\n(dose) → beam", linespacing=1.22)
    cv.text(xs + 0.065, gy2 + 5 * cell + 0.06, "+ unlogged drift · detector-fixed residuals", color=INK)

    # row 3: representation + prior (full width)
    y5 = y3 + hs + gap
    h5 = 0.47
    cv.box(m, y5, IW, h5, 5, "Feature representation + fixed physical prior",
           ["candidate inputs: S · Phase 2 + S · frozen 26 + S",
            "README mask (not learned): mof → beam only; au, si, sto never beam"])

    # row 4: nested selection -> final fit
    y6 = y5 + h5 + gap
    cv.box(m, y6, hw, hr, 6, "Nested model selection",
           ["inner CV picks 1 of 12 candidates", "outer validation: repeated", "10 × 5 CV · LOSO · L2SO"])
    cv.box(x2, y6, hw, hr, 7, "Final fit and prediction",
           ["fit once on 30 dev cases →", f"shrinkage LDA, {n_feat} S features", "→ 60 test-case predictions"])
    cv.arrow([(m + hw, y6 + hr / 2), (x2, y6 + hr / 2)])

    # arms: registration -> both arms; arms -> representation; representation -> selection
    cx3, cx4 = m + wf / 2, xs + ws / 2
    ybr = y1 + hr
    cv.arrow([(cx4, ybr), (cx4, y3)], color=NEW)
    xb = x2 + 0.18
    cv.arrow([(xb, ybr), (xb, ybr + 0.06), (cx3, ybr + 0.06), (cx3, y3)], color=FROZEN, dashed=True)
    cv.arrow([(cx3, y3 + hs), (cx3, y5)], color=FROZEN, dashed=True)
    cv.arrow([(cx4, y3 + hs), (cx4, y5)], color=NEW)
    cv.arrow([(m + hw / 2, y5 + h5), (m + hw / 2, y6)])

    H = y6 + hr + m
    cv.fig.set_size_inches(W, H)
    cv.ax.set_ylim(H, 0)
    cv.save(stem)


def main() -> None:
    n_feat = _check_final_model()
    draw(n_feat)
    print(f"methodology figure written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
