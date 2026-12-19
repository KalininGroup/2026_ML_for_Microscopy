"""Drawing results onto the micrograph (used by the app window and by the report)."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .analysis import FLAG_COLOR, ImageResult

# a perceptually ordered ramp, blue (thin) to red (thick)
_RAMP = np.array([[49, 54, 149], [69, 117, 180], [116, 173, 209], [171, 217, 233], [254, 224, 144],
                  [253, 174, 97], [244, 109, 67], [215, 48, 39], [165, 0, 38]], float)
CLUSTER_COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75)]


def group_color(k: int) -> tuple:
    return CLUSTER_COLORS[k % len(CLUSTER_COLORS)]


def ramp(v: np.ndarray) -> np.ndarray:
    """Values in 0..1 -> RGB (N, 3) uint8."""
    v = np.clip(np.nan_to_num(v, nan=0.0), 0, 1) * (len(_RAMP) - 1)
    i = np.clip(v.astype(int), 0, len(_RAMP) - 2)
    f = (v - i)[:, None]
    return (_RAMP[i] * (1 - f) + _RAMP[i + 1] * f).astype(np.uint8)


def thickness_range(res: ImageResult) -> tuple[float, float]:
    th = res.sites["thickness_nm"].to_numpy(float) if len(res.sites) else np.zeros(0)
    th = th[np.isfinite(th)]
    if th.size < 5:
        return 0.0, 200.0
    lo, hi = np.percentile(th, (5, 95))
    return float(lo), float(max(hi, lo + 1.0))


def draw_overlay(image: np.ndarray, res: ImageResult | None, box, out_size, mask: np.ndarray | None = None,
                 show_mask=True, show_traces=True, show_flags=True, selected: int | None = None,
                 hidden_kinds=(), scale_bar=True, px_nm: float | None = None, seg: np.ndarray | None = None,
                 legend: bool = False, site: dict | None = None, groups: dict | None = None,
                 n_groups: int = 0) -> Image.Image:
    """Render the region ``box`` = (x0, y0, x1, y1) in image pixels to an RGB picture of ``out_size``.

    ``groups`` (from ``discover.window_groups``) colours the traces by pattern group instead of thickness."""
    x0, y0, x1, y1 = box
    W, H = out_size
    H0, W0 = image.shape
    cx0, cy0, cx1, cy1 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0))), min(W0, int(np.ceil(x1))), min(H0, int(np.ceil(y1)))
    canvas = Image.new("RGB", (W, H), (24, 24, 28))
    if cx1 <= cx0 or cy1 <= cy0:
        return canvas
    sx, sy = W / (x1 - x0), H / (y1 - y0)
    crop = Image.fromarray(image[cy0:cy1, cx0:cx1])
    tw, th = max(1, int(round((cx1 - cx0) * sx))), max(1, int(round((cy1 - cy0) * sy)))
    crop = crop.resize((tw, th), Image.BILINEAR if sx < 3 else Image.NEAREST).convert("RGB")
    if show_mask and mask is not None:
        m = Image.fromarray((mask[cy0:cy1, cx0:cx1] * 255).astype(np.uint8)).resize((tw, th), Image.NEAREST)
        tint = Image.new("RGB", (tw, th), (255, 210, 0))
        crop = Image.composite(Image.blend(crop, tint, 0.28), crop, m)
    if seg is not None:
        part = seg[cy0:cy1, cx0:cx1]
        for value, colour, alpha in ((255, (0, 210, 255), 0.42), (128, (150, 150, 255), 0.22)):
            if (part == value).any():
                m = Image.fromarray(((part == value) * 255).astype(np.uint8)).resize((tw, th), Image.NEAREST)
                crop = Image.composite(Image.blend(crop, Image.new("RGB", (tw, th), colour), alpha), crop, m)
    canvas.paste(crop, (int(round((cx0 - x0) * sx)), int(round((cy0 - y0) * sy))))
    d = ImageDraw.Draw(canvas)

    def to_xy(yx):
        return (yx[:, 1] - x0) * sx, (yx[:, 0] - y0) * sy

    if res is not None and show_traces:
        lo, hi = thickness_range(res)
        px = res.px_nm
        for rb in res.ribbons:
            p = rb.path
            vis = (p.yx[:, 1] >= x0 - 5) & (p.yx[:, 1] <= x1 + 5) & (p.yx[:, 0] >= y0 - 5) & (p.yx[:, 0] <= y1 + 5)
            if not vis.any():
                continue
            xs, ys = to_xy(p.yx)
            step = max(1, int(1.5 / max(sx * p.step_nm / px, 1e-6)))
            idx = np.arange(0, len(xs), step)
            if groups is not None:
                cluster, outlier = groups.get(p.id, (np.full(len(xs), -1), np.zeros(len(xs), bool)))
                for a, b in zip(idx[:-1], idx[1:]):            # white edge under outlier windows, drawn first
                    if (vis[a] or vis[b]) and outlier[a] and cluster[a] >= 0:
                        d.line([(xs[a], ys[a]), (xs[b], ys[b])], fill=(255, 255, 255), width=8)
                for a, b in zip(idx[:-1], idx[1:]):
                    if not (vis[a] or vis[b]):
                        continue
                    if cluster[a] >= 0:
                        d.line([(xs[a], ys[a]), (xs[b], ys[b])], fill=group_color(int(cluster[a])), width=4)
                    elif rb.resolved[a]:                         # measured, but in no window that was grouped
                        d.line([(xs[a], ys[a]), (xs[b], ys[b])], fill=(150, 150, 150), width=2)
                    elif (a // step) % 2 == 0:
                        d.line([(xs[a], ys[a]), (xs[b], ys[b])], fill=(190, 190, 190), width=1)
            else:
                col = ramp((rb.thickness_nm - lo) / (hi - lo))
                for a, b in zip(idx[:-1], idx[1:]):
                    if not (vis[a] or vis[b]):
                        continue
                    if rb.resolved[a]:
                        d.line([(xs[a], ys[a]), (xs[b], ys[b])], fill=tuple(col[a]), width=3)
                    elif (a // step) % 2 == 0:                   # dashed grey: traced but not measured
                        d.line([(xs[a], ys[a]), (xs[b], ys[b])], fill=(190, 190, 190), width=1)
            if sx * 40 / px > 4:                                 # zoomed in: show the two measured boundaries
                for off in (rb.left_nm, rb.right_nm):
                    ok = np.isfinite(off) & vis
                    bx = (p.yx[:, 1] + p.normal[:, 1] * np.nan_to_num(off) / px - x0) * sx
                    by = (p.yx[:, 0] + p.normal[:, 0] * np.nan_to_num(off) / px - y0) * sy
                    for a, b in zip(idx[:-1], idx[1:]):
                        if ok[a] and ok[b]:
                            d.line([(bx[a], by[a]), (bx[b], by[b])], fill=(0, 255, 160), width=1)
    if res is not None and show_flags:
        for f in res.flags:
            if f.kind in hidden_kinds or not (x0 <= f.x <= x1 and y0 <= f.y <= y1):
                continue
            fx, fy = (f.x - x0) * sx, (f.y - y0) * sy
            r = 9 if f.id == selected else 6
            col = FLAG_COLOR.get(f.kind, (255, 255, 255))
            d.ellipse([fx - r, fy - r, fx + r, fy + r], outline=col, width=3 if f.id == selected else 2)
            if f.id == selected:
                d.ellipse([fx - r - 4, fy - r - 4, fx + r + 4, fy + r + 4], outline=(255, 255, 255), width=1)
    if site is not None and res is not None:
        # a white bar across the membrane where the cross-section is being shown
        c, nrm = np.asarray(site["yx"]), np.asarray(site["normal"])
        a = site["left_nm"] if np.isfinite(site["left_nm"]) else -site["half_nm"]
        b = site["right_nm"] if np.isfinite(site["right_nm"]) else site["half_nm"]
        pts = [((c[1] + nrm[1] * t / res.px_nm - x0) * sx, (c[0] + nrm[0] * t / res.px_nm - y0) * sy) for t in (a - 40, b + 40)]
        d.line(pts, fill=(0, 0, 0), width=5)
        d.line(pts, fill=(255, 255, 255), width=2)
    if legend and res is not None and show_traces and len(res.ribbons) and groups is not None:
        k = max(n_groups, 1)
        h = 26 + 15 * (k + 2)
        d.rectangle([8, 8, 176, 8 + h], fill=(20, 20, 24), outline=(90, 90, 90))
        d.text((16, 13), "pattern group", fill=(235, 235, 235))
        y = 30
        for g in range(k):
            d.line([(16, y + 6), (40, y + 6)], fill=group_color(g), width=4)
            d.text((48, y), f"group {g + 1}", fill=(235, 235, 235))
            y += 15
        d.line([(16, y + 6), (40, y + 6)], fill=(255, 255, 255), width=8)
        d.line([(16, y + 6), (40, y + 6)], fill=group_color(0), width=4)
        d.text((48, y), "outlier window", fill=(235, 235, 235))
        y += 15
        d.line([(16, y + 6), (40, y + 6)], fill=(150, 150, 150), width=2)
        d.text((48, y), "not grouped", fill=(190, 190, 190))
    elif legend and res is not None and show_traces and len(res.ribbons):
        lo, hi = thickness_range(res)
        d.rectangle([8, 8, 196, 62], fill=(20, 20, 24), outline=(90, 90, 90))
        bar = Image.fromarray(np.repeat(ramp(np.linspace(0, 1, 120))[None], 9, 0))
        canvas.paste(bar, (16, 30))
        d.text((16, 13), "apparent thickness", fill=(235, 235, 235))
        d.text((16, 43), f"{lo:.0f} nm", fill=(235, 235, 235))
        d.text((106, 43), f"{hi:.0f} nm", fill=(235, 235, 235))
        d.line([(148, 34), (160, 34)], fill=(190, 190, 190), width=1)
        d.line([(166, 34), (178, 34)], fill=(190, 190, 190), width=1)
        d.text((146, 43), "unclear", fill=(190, 190, 190))
    px = px_nm or (res.px_nm if res is not None else None)
    if scale_bar and px:
        target = (x1 - x0) * px * 0.2
        nice = [n * m for m in (1, 10, 100, 1000, 10000) for n in (1, 2, 5)]
        bar = max([n for n in nice if n <= target] or [nice[0]])
        w = bar / px * sx
        d.rectangle([W - w - 16, H - 26, W - 16, H - 20], fill=(255, 255, 255), outline=(0, 0, 0))
        label = f"{bar:g} nm" if bar < 1000 else f"{bar / 1000:g} um"      # the built-in font has no µ
        d.text((W - w - 16, H - 44), label, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    return canvas


def overview(image: np.ndarray, res: ImageResult, mask=None, width=1100) -> Image.Image:
    H, W = image.shape
    return draw_overlay(image, res, (0, 0, W, H), (width, int(width * H / W)), mask, show_mask=False)


def flag_thumbnail(image: np.ndarray, res: ImageResult, flag, size=220, span_nm=None) -> Image.Image:
    span = (span_nm or max(700.0, 2.5 * flag.length_nm)) / res.px_nm
    box = (flag.x - span / 2, flag.y - span / 2, flag.x + span / 2, flag.y + span / 2)
    return draw_overlay(image, res, box, (size, size), None, show_flags=True, selected=flag.id)
