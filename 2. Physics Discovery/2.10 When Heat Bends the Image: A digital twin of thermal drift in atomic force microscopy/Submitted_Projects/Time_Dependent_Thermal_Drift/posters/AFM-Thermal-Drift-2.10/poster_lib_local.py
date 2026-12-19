"""Reusable three-column ISO A0 scientific poster engine (mm coordinates, matplotlib vector PDF).

Design system: white background, deep-navy header, Times New Roman typography,
three equal columns, numbered section bands, editable Python source, PNG preview.
All text is real vector text in the PDF (Type 42 TrueType embedding).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon
from PIL import Image

PAGE_W, PAGE_H = 841.0, 1189.0  # mm, ISO A0 portrait
MM_PER_PT = 25.4 / 72.0
PT_PER_MM = 72.0 / 25.4
FONT = "Times New Roman"

# Palette (academic navy/teal with warm accent; consistent across all four posters)
NAVY = "#0B2545"
NAVY_2 = "#13315C"
TEAL = "#0E7C86"
TEAL_LIGHT = "#D9F0F2"
BLUE = "#1F6FB2"
GOLD = "#D99A1E"
RED = "#B23A48"
INK = "#111827"
MUTED = "#4B5563"
RULE = "#C7D2DE"
CARD = "#F4F7FA"
CARD_BLUE = "#EAF2FB"
BLACK = "#000000"
WHITE = "#FFFFFF"

MARGIN_X = 26.0
COL_GAP = 12.0
COL_W = (PAGE_W - 2 * MARGIN_X - 2 * COL_GAP) / 3.0  # 255 mm
HEADER_H = 152.0
HEADER_BOTTOM = PAGE_H - HEADER_H
BODY_TOP = HEADER_BOTTOM - 11.0
FOOTER_Y = 20.0
COL_X = [MARGIN_X + i * (COL_W + COL_GAP) for i in range(3)]


def col_x(i: int) -> float:
    return COL_X[i]


def _hex(c: str) -> str:
    return c


class Poster:
    def __init__(self, title: str, kicker: str, tagline: str, team_line: str, footer_left: str,
                 footer_right: str, badge: str | None = None, title_size: float | None = None,
                 header_accent: str = TEAL):
        self.fig = plt.figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4), dpi=100, facecolor=WHITE)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, PAGE_W)
        self.ax.set_ylim(0, PAGE_H)
        self.ax.axis("off")
        self.fig.canvas.draw()
        self.renderer = self.fig.canvas.get_renderer()
        self._wcache: dict[tuple[str, float, str], float] = {}
        self.image_axes = []
        self.used: dict[int, float] = {}
        self._draw_header(title, kicker, tagline, team_line, badge, title_size, header_accent)
        self._draw_footer(footer_left, footer_right)

    # ---------------- measurement ----------------
    def measure(self, text: str, size: float, weight: str = "normal") -> float:
        key = (text, round(size, 3), weight)
        if key in self._wcache:
            return self._wcache[key]
        if not text:
            return 0.0
        t = self.ax.text(0, 0, text, fontsize=size, fontweight=weight, fontfamily=FONT, alpha=0.0)
        bb = t.get_window_extent(renderer=self.renderer)
        t.remove()
        w_mm = bb.width / self.fig.dpi * 25.4
        self._wcache[key] = w_mm
        return w_mm

    # ---------------- rich-text parsing / wrapping ----------------
    @staticmethod
    def _tokens(text: str) -> list[tuple[str, str]]:
        """Parse **bold** markup into (word, weight) tokens; preserve explicit line breaks as ('\\n','')."""
        out: list[tuple[str, str]] = []
        parts = text.split("**")
        for i, part in enumerate(parts):
            weight = "bold" if i % 2 == 1 else "normal"
            for j, line in enumerate(part.split("\n")):
                if j > 0:
                    out.append(("\n", ""))
                words = line.split(" ")
                for w in words:
                    if w == "":
                        continue
                    out.append((w, weight))
        return out

    def wrap(self, text: str, width: float, size: float) -> list[list[tuple[str, str]]]:
        tokens = self._tokens(text)
        space_w = {w: self.measure(" ", size, w) for w in ("normal", "bold")}
        lines: list[list[tuple[str, str]]] = []
        cur: list[tuple[str, str]] = []
        cur_w = 0.0
        for tok, weight in tokens:
            if tok == "\n":
                lines.append(cur); cur = []; cur_w = 0.0; continue
            ww = self.measure(tok, size, weight)
            add = ww if not cur else space_w[weight] + ww
            if cur and cur_w + add > width:
                lines.append(cur); cur = [(tok, weight)]; cur_w = ww
            else:
                cur.append((tok, weight)); cur_w += add
        if cur:
            lines.append(cur)
        return lines

    @staticmethod
    def _runs(line: list[tuple[str, str]]) -> list[tuple[str, str]]:
        runs: list[tuple[str, str]] = []
        for word, weight in line:
            if runs and runs[-1][1] == weight:
                runs[-1] = (runs[-1][0] + " " + word, weight)
            else:
                runs.append((word, weight))
        return runs

    def text(self, x: float, y_top: float, s: str, size: float, weight: str = "normal", color: str = INK,
             ha: str = "left", va: str = "top", style: str = "normal", zorder: int = 12):
        kw = dict(fontsize=size, fontweight=weight, fontfamily=FONT, color=color, ha=ha, va=va,
                  fontstyle=style, zorder=zorder)
        return self.ax.text(x, y_top, s, **kw)

    def paragraph(self, x: float, y_top: float, width: float, text: str, size: float = 17.0,
                  leading: float = 1.34, color: str = INK, weight: str = "normal", align: str = "left",
                  after: float = 2.6) -> float:
        """Draw rich paragraph (supports **bold** and newlines); return height in mm including after-gap."""
        lines = self.wrap(text, width, size)
        lead_mm = size * leading * MM_PER_PT
        y = y_top
        for line in lines:
            runs = self._runs(line)
            # compute total width for alignment
            if align != "left" and len(runs) == 1:
                w = self.measure(runs[0][0], size, runs[0][1])
                xx = x + (width - w) / 2 if align == "center" else x + width - w
                self.text(xx, y, runs[0][0], size, runs[0][1], color)
            else:
                xx = x
                for k, (run, rw) in enumerate(runs):
                    self.text(xx, y, run, size, rw, color, ha="left")
                    w = self.measure(run, size, rw)
                    xx += w + self.measure(" ", size, rw)
            y -= lead_mm
        return len(lines) * lead_mm + after

    def bullets(self, x: float, y_top: float, width: float, items: Iterable[str], size: float = 16.5,
                leading: float = 1.33, color: str = INK, bullet_color: str | None = None,
                indent: float = 5.2, item_gap: float = 1.2, after: float = 2.6) -> float:
        y = y_top
        lead_mm = size * leading * MM_PER_PT
        bc = bullet_color or TEAL
        for item in items:
            lines = self.wrap(item, width - indent, size)
            self.ax.add_patch(Circle((x + 1.5, y - 0.35 * lead_mm), radius=0.95, color=bc, transform=self.ax.transData, zorder=13))
            for line in lines:
                xx = x + indent
                for run, rw in self._runs(line):
                    self.text(xx, y, run, size, rw, color)
                    xx += self.measure(run, size, rw) + self.measure(" ", size, rw)
                y -= lead_mm
            y -= item_gap
        return (y_top - y) + after

    # ---------------- structural blocks ----------------
    def _draw_header(self, title, kicker, tagline, team_line, badge, title_size, accent):
        """Academic poster header: white page, black Times New Roman typography, thin rules; no banners/badges."""
        self.ax.add_patch(Rectangle((0, 0), PAGE_W, PAGE_H, facecolor=WHITE, edgecolor="none", zorder=0))
        self.text(MARGIN_X, PAGE_H - 17, kicker.upper(), 14.5, "bold", BLACK, zorder=10)
        title_w = PAGE_W - 2 * MARGIN_X
        size = title_size or 54.0
        while size > 34:
            lines = self.wrap(title, title_w, size)
            if len(lines) <= 2:
                break
            size -= 2.0
        lines = self.wrap(title, title_w, size)
        lead = size * 1.06 * MM_PER_PT
        y = PAGE_H - 31
        for line in lines:
            xx = MARGIN_X
            for run, rw in self._runs(line):
                self.text(xx, y, run, size, "bold", BLACK, zorder=10)
                xx += self.measure(run, size, "bold") + self.measure(" ", size, "bold")
            y -= lead
        y -= 1.0
        y -= self.paragraph(MARGIN_X, y, title_w, tagline, size=16.5, leading=1.25, color="#222222", weight="normal", after=1.0)
        self.text(MARGIN_X, y - 1.0, team_line, 13.2, "normal", "#222222", zorder=10)
        # thin black rules above and below the header block (pure academic, no coloured band)
        header_bottom = HEADER_BOTTOM
        self.ax.plot([MARGIN_X, PAGE_W - MARGIN_X], [PAGE_H - 12.5, PAGE_H - 12.5], color="black", lw=1.4, zorder=8)
        self.ax.plot([MARGIN_X, PAGE_W - MARGIN_X], [header_bottom, header_bottom], color="black", lw=1.4, zorder=8)

    def _draw_footer(self, left, right):
        self.ax.plot([MARGIN_X, PAGE_W - MARGIN_X], [FOOTER_Y + 6.5, FOOTER_Y + 6.5], color="#555555", lw=0.6, zorder=3)
        self.text(MARGIN_X, FOOTER_Y + 2.5, left, 10.8, "normal", "#333333", va="top")
        self.text(PAGE_W - MARGIN_X, FOOTER_Y + 2.5, right, 10.8, "normal", "#333333", va="top", ha="right")

    def section(self, x: float, y_top: float, width: float, number: str, title: str, color: str = "#000000",
                accent: str = "#000000", height: float = 11.8, gap: float = 2.2, size: float = 20.0) -> float:
        """Academic section heading: bold black Times New Roman with a thin rule; no coloured bars."""
        h = height
        label = f"{number}.  {title}" if number else title
        self.text(x, y_top - 0.8, label, size, "bold", "#000000", va="top", zorder=10)
        self.ax.plot([x, x + width], [y_top - h + 0.4, y_top - h + 0.4], color="#222222", lw=1.0, zorder=6)
        return h + gap

    def card(self, x: float, y_top: float, width: float, height: float, fill: str = "#FFFFFF", edge: str = "#555555",
             accent: str | None = None, radius: float = 0.0, lw: float = 0.7, zorder: float = 2.0):
        self.ax.add_patch(Rectangle((x, y_top - height), width, height, facecolor=fill, edgecolor=edge, linewidth=lw, zorder=zorder))

    def callout(self, x: float, y_top: float, width: float, title: str, body: str, fill: str = "#FFFFFF",
                accent: str = "#000000", title_size: float = 16.5, body_size: float = 15.2, pad: float = 4.6,
                after: float = 2.8, title_color: str | None = None) -> float:
        inner_w = width - 2 * pad
        tl = self.wrap(title, inner_w, title_size)
        bl = self.wrap(body, inner_w, body_size)
        h = pad + len(tl) * title_size * 1.25 * MM_PER_PT + 1.2 + len(bl) * body_size * 1.33 * MM_PER_PT + pad - 1.5
        self.card(x, y_top, width, h, fill="#FFFFFF", edge="#333333", lw=0.8)
        y = y_top - pad
        y -= self.paragraph(x + pad, y, inner_w, title, size=title_size, leading=1.25, color="#000000", weight="bold", after=0.6)
        y -= self.paragraph(x + pad, y, inner_w, body, size=body_size, leading=1.33, color="#111111", after=0)
        return h + after

    def stat_cards(self, x: float, y_top: float, width: float, items: list[tuple[str, str]], cols: int = 3,
                   value_size: float = 25.0, label_size: float = 11.2, card_h: float | None = None,
                   value_color: str | None = None, gap: float = 2.6, after: float = 3.2, fill: str = CARD_BLUE,
                   accent: str = TEAL) -> float:
        n = len(items)
        rows = math.ceil(n / cols)
        cw = (width - (cols - 1) * gap) / cols
        # compute height per row based on label wrapping
        label_h = max(len(self.wrap(lbl, cw - 4.0, label_size)) for _, lbl in items) * label_size * 1.25 * MM_PER_PT
        ch = card_h or (value_size * 1.12 * MM_PER_PT + label_h + 7.0)
        y = y_top
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                if idx >= n:
                    continue
                val, lbl = items[idx]
                xx = x + c * (cw + gap)
                self.card(xx, y, cw, ch, fill=fill, edge=RULE, accent=accent, radius=1.8)
                self.text(xx + cw / 2, y - 4.2, val, value_size, "bold", value_color or NAVY, ha="center", va="top", zorder=14)
                self.paragraph(xx + 2.6, y - 4.2 - value_size * 1.12 * MM_PER_PT - 1.0, cw - 5.2, lbl, size=label_size,
                               leading=1.22, color=INK, weight="bold", align="center", after=0)
            y -= ch + gap
        self.used.setdefault("stat_cards", y)
        return (y_top - y) + after

    def image(self, path: str | Path, x: float, y_top: float, width: float, max_height: float | None = None,
              border: bool = False, zorder: float = 4.0) -> float:
        path = Path(path)
        with Image.open(path) as im:
            wpx, hpx = im.size
        aspect = hpx / wpx
        w = width; h = w * aspect
        if max_height is not None and h > max_height:
            h = max_height; w = h / aspect
        xx = x + (width - w) / 2.0
        ax_img = self.fig.add_axes([xx / PAGE_W, (y_top - h) / PAGE_H, w / PAGE_W, h / PAGE_H], zorder=zorder)
        ax_img.imshow(Image.open(path))
        ax_img.set_axis_off()
        self.image_axes.append(ax_img)
        if border:
            self.ax.add_patch(Rectangle((xx, y_top - h), w, h, facecolor="none", edgecolor=RULE, linewidth=0.7, zorder=zorder + 1))
        return h

    def figure(self, path: str | Path, x: float, y_top: float, width: float, caption: str, cap_size: float = 13.2,
               max_height: float | None = None, border: bool = False, gap_after: float = 3.0, cap_gap: float = 1.8) -> float:
        h = self.image(path, x, y_top, width, max_height=max_height, border=border)
        y = y_top - h - cap_gap
        hcap = self.paragraph(x, y, width, caption, size=cap_size, leading=1.27, color=MUTED, after=0)
        return h + cap_gap + hcap + gap_after

    def table(self, x: float, y_top: float, width: float, header: list[str], rows: list[list[str]],
              col_fracs: list[float] | None = None, size: float = 13.0, header_size: float | None = None,
              padding: float = 2.2, header_fill: str = "#E6E6E6", after: float = 3.0, align: str = "center",
              highlight_last: bool = False) -> float:
        ncol = len(header)
        if col_fracs is None:
            col_fracs = [1.0 / ncol] * ncol
        col_w = [width * f for f in col_fracs]
        hs = header_size or size
        lead_h = hs * 1.2 * MM_PER_PT

        def row_lines(cells, cw, fsize, weight):
            return [self.wrap(str(c), cw - 2 * padding, fsize) for c, cw in zip(cells, col_w)]

        # header
        hdr_lines = row_lines(header, col_w, hs, "bold")
        hh = max(len(ls) for ls in hdr_lines) * lead_h + 2 * padding
        self.ax.add_patch(Rectangle((x, y_top - hh), width, hh, facecolor=header_fill, edgecolor="none", zorder=5))
        xx = x
        for c, lines in enumerate(hdr_lines):
            yy = y_top - padding
            for line in lines:
                self.text(xx + col_w[c] / 2, yy, " ".join(w for w, _ in line), hs, "bold", "#000000", ha="center", va="top", zorder=12)
                yy -= lead_h
            xx += col_w[c]
        y = y_top - hh
        lead = size * 1.22 * MM_PER_PT
        for ri, row in enumerate(rows):
            rl = row_lines(row, col_w, size, "normal")
            rh = max(len(ls) for ls in rl) * lead + 2 * padding
            fill = WHITE if ri % 2 == 0 else "#F7F7F7"
            if highlight_last and ri == len(rows) - 1:
                fill = "#EDEDED"
            self.ax.add_patch(Rectangle((x, y - rh), width, rh, facecolor=fill, edgecolor="none", zorder=4))
            self.ax.plot([x, x + width], [y - rh, y - rh], color=RULE, lw=0.5, zorder=6)
            xx = x
            for c, lines in enumerate(rl):
                yy = y - padding
                weight = "bold" if (highlight_last and ri == len(rows) - 1) else "normal"
                for line in lines:
                    # reconstruct with proper spacing (bold markup not used in tables)
                    txt = " ".join(w for w, _ in line)
                    if align == "left" and c == 0:
                        self.text(xx + padding, yy, txt, size, weight, "#000000", ha="left", va="top", zorder=12)
                    else:
                        self.text(xx + col_w[c] / 2, yy, txt, size, weight, "#000000", ha="center", va="top", zorder=12)
                    yy -= lead
                xx += col_w[c]
            y -= rh
        # outer border
        self.ax.add_patch(Rectangle((x, y), width, y_top - y, facecolor="none", edgecolor=RULE, linewidth=0.8, zorder=7))
        return (y_top - y) + after

    def flex_space(self, h: float) -> float:
        return h

    def rule(self, x: float, y_top: float, width: float, color: str = RULE, lw: float = 0.7, gap_before: float = 1.0, gap_after: float = 2.5) -> float:
        self.ax.plot([x, x + width], [y_top - gap_before, y_top - gap_before], color=color, lw=lw, zorder=6)
        return gap_before + gap_after

    # ---------------- output ----------------
    def save(self, out_dir: str | Path, stem: str, preview_dpi: int = 120) -> dict:
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        pdf_path = out / f"{stem}.pdf"
        png_path = out / f"{stem}_preview.png"
        self.fig.savefig(pdf_path, format="pdf", dpi=300, facecolor=WHITE, edgecolor="none")
        # preview at modest dpi (layout identical)
        self.fig.savefig(png_path, format="png", dpi=preview_dpi, facecolor=WHITE, edgecolor="none")
        return {"pdf": str(pdf_path), "preview": str(png_path)}
