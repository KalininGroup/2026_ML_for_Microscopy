"""Cascade Hunter pipeline figure: one layout, written as an editable Excalidraw file and as a matching
hand-drawn-style SVG / PNG (rendered here so the build needs no browser)."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

import cairosvg
from PIL import ImageFont

W, H = 1800, 880
FONT_REG = "/usr/share/fonts/opentype/comic-neue/ComicNeue-Regular.otf"
FONT_BOLD = "/usr/share/fonts/opentype/comic-neue/ComicNeue-Bold.otf"
SVG_FONT = "'Comic Neue', 'Comic Sans MS', 'DejaVu Sans', cursive"
INK = "#1e1e1e"
MUTED = "#495057"

# Excalidraw's own palette (stroke, fill)
GREY = ("#495057", "#e9ecef")
BLUE = ("#1971c2", "#a5d8ff")
VIOLET = ("#6741d9", "#d0bfff")
YELLOW = ("#e8590c", "#ffec99")
GREEN = ("#2f9e44", "#b2f2bb")


def text_width(text: str, size: int, bold: bool = False) -> float:
    try:
        font = ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)
        return font.getlength(text)
    except OSError:  # font missing: rough estimate
        return 0.52 * size * len(text)


@dataclass
class Box:
    key: str
    x: int
    y: int
    w: int
    h: int
    title: str
    lines: list[str]
    color: tuple[str, str]
    dashed: bool = False
    title_size: int = 27
    line_size: int = 19
    align: str = "center"
    bound: list[str] = field(default_factory=list)

    @property
    def cx(self):
        return self.x + self.w / 2


@dataclass
class Arrow:
    key: str
    pts: list[tuple[float, float]]
    start: str | None
    end: str | None
    dashed: bool = False
    color: str = MUTED


@dataclass
class Label:
    key: str
    x: float  # centre
    y: float  # top
    text: str
    size: int
    color: str = INK
    bold: bool = False


def layout():
    top = 270
    bw, bh, gap = 300, 200, 60
    xs = [40 + i * (bw + gap) for i in range(5)]
    row = [
        Box("obs", xs[0], top, bw, bh, "Observed map",
            ["tunnelling current I(V, gate)", "and dI/dV", "unknown axes, broadening,", "tip effects"], GREY),
        Box("prop", xs[1], top, bw, bh, "1 · Propose",
            ["cost table: column × filling", "~195 000 gate maps by lookup", "shortlist from all 86 nodes"], BLUE),
        Box("fit", xs[2], top, bw, bh, "2 · Fit exactly",
            ["re-render without noise", "profile column scales and", "transmission; fit tip gating,", "temperature, lock-in"], VIOLET),
        Box("cal", xs[3], top, bw, bh, "3 · Calibrate",
            ["misfit R → probability", "p ∝ exp(−log R / τ)", "τ = 0.44, fitted on dev"], YELLOW),
        Box("dec", xs[4], top, bw, bh, "4 · Decide",
            ["node with the highest", "expected near-hit", "σ from the posterior"], GREEN),
    ]
    low = 610
    gates = Box("gates", 40, low, 640, 200, "Blocking checks, before any fit",
                ["G0  the current channel is noise-free",
                 "G1  our operator = the generator (3 × 10⁻¹⁴)",
                 "G2  the true cascade is recovered on hard maps",
                 "G3  neighbours the scorer punishes fit worse"],
                ("#868e96", "#f8f9fa"), dashed=True, title_size=24, line_size=19, align="left")
    task3 = Box("t3", 740, low, 500, 200, "Task 3 · real STM maps",
                ["same engine, χ² and metadata priors",
                 "Wong 2020: θ 1.08°, ε 4, w0/w1 0.7",
                 "measured twist, read only after: 1.06°",
                 "IPT vs QMC bias measured, not assumed"],
                VIOLET[0:1] + ("#f3f0ff",), title_size=24, line_size=19)
    task2 = Box("t2", 1300, low, 480, 200, "Task 2 · 240 hidden maps",
                ["hunter_test.csv, with σ",
                 "dev near-hit 0.975 (baseline 0.833)",
                 "truth has the lowest misfit",
                 "on 59 of 60 dev maps"],
                GREEN[0:1] + ("#ebfbee",), title_size=24, line_size=19)
    boxes = row + [gates, task3, task2]
    by = {b.key: b for b in boxes}
    mid = top + bh / 2
    arrows = [Arrow(f"a{i}", [(row[i].x + bw + 6, mid), (row[i + 1].x - 6, mid)], row[i].key, row[i + 1].key)
              for i in range(4)]
    f, p = by["fit"], by["prop"]
    arrows.append(Arrow("loop", [(f.cx, top - 6), ((f.cx + p.cx) / 2, top - 70), (p.cx, top - 6)], "fit", "prop",
                        color=VIOLET[0]))
    arrows.append(Arrow("g", [(600, low - 6), (f.x + 70, top + bh + 6)], "gates", "fit", dashed=True,
                        color="#868e96"))
    arrows.append(Arrow("t3a", [(f.x + 210, top + bh + 6), (f.x + 210, low - 6)], "fit", "t3", color=VIOLET[0]))
    d = by["dec"]
    arrows.append(Arrow("t2a", [(d.cx, top + bh + 6), (d.cx, low - 6)], "dec", "t2", color=GREEN[0]))
    labels = [
        Label("title", W / 2, 34, "Cascade Hunter · analysis by synthesis", 46, bold=True),
        Label("sub", W / 2, 100, "We do not guess the cascade: we re-render it and keep the candidate that "
              "reproduces the measurement.", 23, color=MUTED),
        Label("loop", (f.cx + p.cx) / 2, top - 116, "poor fit? widen 10 → 20 → 40 → 86, rescue from new starts",
              19, color=VIOLET[0]),
        Label("foot", W / 2, 836, "A network may propose candidates; only reproducing the measured current decides.",
              20, color=MUTED),
    ]
    return boxes, arrows, labels


# ------------------------------------------------------------------ geometry checks
def check_fit(boxes, labels):
    for b in boxes:
        pad = 22
        assert text_width(b.title, b.title_size, True) <= b.w - 2 * pad, b.title
        for ln in b.lines:
            assert text_width(ln, b.line_size) <= b.w - 2 * pad, (b.key, ln, text_width(ln, b.line_size))
        need = 28 + b.title_size * 1.25 + 18 + len(b.lines) * b.line_size * 1.45
        assert need <= b.h, (b.key, need)
    for lb in labels:
        assert text_width(lb.text, lb.size, lb.bold) <= W - 60, lb.text


def text_rows(b: Box):
    """(y_top, text, size, bold) for each text row of a box."""
    rows = [(b.y + 26, b.title, b.title_size, True)]
    y = b.y + 26 + b.title_size * 1.25 + 16
    for ln in b.lines:
        rows.append((y, ln, b.line_size, False))
        y += b.line_size * 1.45
    return rows


# ------------------------------------------------------------------ Excalidraw
def _base(eid, kind, x, y, w, h, seed, **kw):
    el = dict(id=eid, type=kind, x=x, y=y, width=w, height=h, angle=0, strokeColor=INK,
              backgroundColor="transparent", fillStyle="solid", strokeWidth=2, strokeStyle="solid",
              roughness=1, opacity=100, groupIds=[], frameId=None, roundness=None, seed=seed, version=1,
              versionNonce=seed * 7 + 1, isDeleted=False, boundElements=[], updated=1, link=None, locked=False)
    el.update(kw)
    return el


def _text(eid, x, y, text, size, color, seed, align="center", group=None):
    w = text_width(text, size) * 1.08
    left = x - w / 2 if align == "center" else x
    return _base(eid, "text", left, y, w, size * 1.25, seed, strokeColor=color, text=text, originalText=text,
                 fontSize=size, fontFamily=5, textAlign=align, verticalAlign="top", containerId=None,
                 autoResize=True, lineHeight=1.25, groupIds=[group] if group else [])


def excalidraw(boxes, arrows, labels) -> dict:
    els, seed = [], 1000
    by = {}
    for b in boxes:
        seed += 1
        g = f"grp-{b.key}"
        r = _base(f"box-{b.key}", "rectangle", b.x, b.y, b.w, b.h, seed, strokeColor=b.color[0],
                  backgroundColor=b.color[1], strokeStyle="dashed" if b.dashed else "solid",
                  roundness={"type": 3}, groupIds=[g])
        by[b.key] = r
        els.append(r)
        for i, (y, t, s, bold) in enumerate(text_rows(b)):
            seed += 1
            x = b.cx if b.align == "center" or i == 0 else b.x + 26
            al = "center" if b.align == "center" or i == 0 else "left"
            els.append(_text(f"txt-{b.key}-{i}", x, y, t, s, INK if i == 0 else MUTED, seed, al, g))
    for a in arrows:
        seed += 1
        x0, y0 = a.pts[0]
        pts = [[px - x0, py - y0] for px, py in a.pts]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        el = _base(f"arrow-{a.key}", "arrow", x0, y0, max(xs) - min(xs), max(ys) - min(ys), seed,
                   strokeColor=a.color, strokeStyle="dashed" if a.dashed else "solid",
                   roundness={"type": 2} if len(pts) > 2 else None, points=pts, lastCommittedPoint=None,
                   startArrowhead=None, endArrowhead="arrow", elbowed=False,
                   startBinding={"elementId": f"box-{a.start}", "focus": 0, "gap": 6} if a.start else None,
                   endBinding={"elementId": f"box-{a.end}", "focus": 0, "gap": 6} if a.end else None)
        for k in (a.start, a.end):
            if k:
                by[k]["boundElements"].append({"type": "arrow", "id": el["id"]})
        els.append(el)
    for lb in labels:
        seed += 1
        t = _text(f"label-{lb.key}", lb.x, lb.y, lb.text, lb.size, lb.color, seed)
        els.append(t)
    return {"type": "excalidraw", "version": 2, "source": "https://excalidraw.com", "elements": els,
            "appState": {"viewBackgroundColor": "#ffffff", "gridSize": None}, "files": {}}


# ------------------------------------------------------------------ hand-drawn SVG
def _rough_rect(rng, x, y, w, h, r=22, j=1.6):
    def jit():
        return rng.uniform(-j, j)

    pts = (f"M{x + r + jit():.1f},{y + jit():.1f} "
           f"Q{x + w / 2 + jit():.1f},{y + jit() * 1.5:.1f} {x + w - r + jit():.1f},{y + jit():.1f} "
           f"Q{x + w + jit():.1f},{y + jit():.1f} {x + w + jit():.1f},{y + r + jit():.1f} "
           f"Q{x + w + jit() * 1.5:.1f},{y + h / 2:.1f} {x + w + jit():.1f},{y + h - r + jit():.1f} "
           f"Q{x + w + jit():.1f},{y + h + jit():.1f} {x + w - r + jit():.1f},{y + h + jit():.1f} "
           f"Q{x + w / 2 + jit():.1f},{y + h + jit() * 1.5:.1f} {x + r + jit():.1f},{y + h + jit():.1f} "
           f"Q{x + jit():.1f},{y + h + jit():.1f} {x + jit():.1f},{y + h - r + jit():.1f} "
           f"Q{x + jit() * 1.5:.1f},{y + h / 2:.1f} {x + jit():.1f},{y + r + jit():.1f} "
           f"Q{x + jit():.1f},{y + jit():.1f} {x + r + jit():.1f},{y + jit():.1f}")
    return pts


def _rough_line(rng, pts, j=1.3):
    (x0, y0) = pts[0]
    if len(pts) == 2:
        (x1, y1) = pts[1]
        mx, my = (x0 + x1) / 2 + rng.uniform(-j, j), (y0 + y1) / 2 + rng.uniform(-j, j)
        return f"M{x0 + rng.uniform(-j, j):.1f},{y0:.1f} Q{mx:.1f},{my:.1f} {x1:.1f},{y1:.1f}"
    (cx, cy), (x1, y1) = pts[1], pts[2]
    # quadratic through the middle point: control = 2*mid - (start + end)/2
    qx, qy = 2 * cx - (x0 + x1) / 2, 2 * cy - (y0 + y1) / 2
    return f"M{x0:.1f},{y0:.1f} Q{qx + rng.uniform(-j, j):.1f},{qy:.1f} {x1:.1f},{y1:.1f}"


def _arrow_head(pts):
    import math
    (x1, y1) = pts[-1]
    if len(pts) == 3:
        (x0, y0), (cx, cy) = pts[0], pts[1]
        qx, qy = 2 * cx - (x0 + x1) / 2, 2 * cy - (y0 + y1) / 2
        px, py = qx, qy
    else:
        px, py = pts[0]
    a = math.atan2(y1 - py, x1 - px)
    L = 18
    out = []
    for s in (+0.45, -0.45):
        out.append(f"M{x1:.1f},{y1:.1f} L{x1 - L * math.cos(a + s):.1f},{y1 - L * math.sin(a + s):.1f}")
    return " ".join(out)


def _cmap():
    from fontTools.ttLib import TTFont
    try:
        return set(TTFont(FONT_REG).getBestCmap())
    except Exception:
        return set(range(128))


_CMAP = None


def _esc(text: str) -> str:
    """Escape for SVG; glyphs missing from the hand-drawn font go to a fallback font."""
    global _CMAP
    if _CMAP is None:
        _CMAP = _cmap()
    out = []
    for ch in text:
        e = escape(ch)
        out.append(e)
    return "".join(out)


def svg(boxes, arrows, labels) -> str:
    rng = random.Random(7)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f"<style>text{{font-family:{SVG_FONT};}}</style>"]
    for b in boxes:
        o.append(f'<rect x="{b.x + 3}" y="{b.y + 3}" width="{b.w - 6}" height="{b.h - 6}" rx="20" '
                 f'fill="{b.color[1]}"/>')
        dash = ' stroke-dasharray="10 9"' if b.dashed else ""
        for _ in range(2):
            o.append(f'<path d="{_rough_rect(rng, b.x, b.y, b.w, b.h)}" fill="none" stroke="{b.color[0]}" '
                     f'stroke-width="2.3" stroke-linecap="round"{dash}/>')
        for i, (y, t, s, bold) in enumerate(text_rows(b)):
            left = b.align == "left" and i > 0
            x = b.x + 26 if left else b.cx
            anchor = "start" if left else "middle"
            o.append(f'<text x="{x:.1f}" y="{y + s:.1f}" font-size="{s}" text-anchor="{anchor}" '
                     f'font-weight="{700 if bold else 400}" fill="{INK if i == 0 else MUTED}">{_esc(t)}</text>')
    for a in arrows:
        dash = ' stroke-dasharray="9 8"' if a.dashed else ""
        for _ in range(2):
            o.append(f'<path d="{_rough_line(rng, a.pts)}" fill="none" stroke="{a.color}" stroke-width="2.4" '
                     f'stroke-linecap="round"{dash}/>')
        o.append(f'<path d="{_arrow_head(a.pts)}" fill="none" stroke="{a.color}" stroke-width="2.6" '
                 f'stroke-linecap="round"/>')
    for lb in labels:
        o.append(f'<text x="{lb.x:.1f}" y="{lb.y + lb.size:.1f}" font-size="{lb.size}" text-anchor="middle" '
                 f'font-weight="{700 if lb.bold else 400}" fill="{lb.color}">{_esc(lb.text)}</text>')
    o.append("</svg>")
    return "\n".join(o)


def build(out_dir: Path, stem: str = "cascade_hunter_pipeline") -> Path:
    boxes, arrows, labels = layout()
    check_fit(boxes, labels)
    (out_dir / f"{stem}.excalidraw").write_text(json.dumps(excalidraw(boxes, arrows, labels), indent=1,
                                                            ensure_ascii=False), encoding="utf-8")
    s = svg(boxes, arrows, labels)
    (out_dir / f"{stem}.svg").write_text(s, encoding="utf-8")
    png = out_dir / f"{stem}.png"
    render_png(out_dir / f"{stem}.svg", png, W, H)
    return png


def render_png(svg_path: Path, png: Path, w: int, h: int, scale: int = 2) -> None:
    """Headless Chrome falls back per glyph (Greek, arrows) where the hand-drawn font has none; cairosvg does not."""
    import shutil
    import subprocess
    import tempfile
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome:
        with tempfile.TemporaryDirectory() as tmp:
            html = Path(tmp) / "fig.html"
            html.write_text(f"<html><body style='margin:0'>{svg_path.read_text(encoding='utf-8')}</body></html>",
                            encoding="utf-8")
            subprocess.run([chrome, "--headless", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={tmp}",
                            f"--window-size={w},{h}", f"--force-device-scale-factor={scale}",
                            f"--screenshot={png}", html.as_uri()], check=True, capture_output=True, timeout=120)
            return
    cairosvg.svg2png(url=str(svg_path), write_to=str(png), output_width=w * scale)


if __name__ == "__main__":
    print(build(Path(__file__).resolve().parents[2] / "docs"))
