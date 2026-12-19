"""README banner: the real Wong et al. 2020 STM cascade (background removed, as fitted) next to the project title.

    python scripts/make_banner.py            # writes assets/banner.png
"""
import json
from pathlib import Path
import numpy as np
import cairocffi as cairo
from matplotlib import colormaps
from scipy.ndimage import zoom

ROOT = Path(__file__).resolve().parents[1]
W, H = 2400, 760
BG = (12 / 255, 10 / 255, 30 / 255)


def hexrgb(h, a=1.0):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (a,)


def map_rgba(M, w, h):
    """Colour a dI/dV map with magma at the banner's size, brightest at the top (positive bias)."""
    lo, hi = np.percentile(M, 2), np.percentile(M, 99.5)
    Z = np.clip((M - lo) / (hi - lo), 0, 1)[::-1]                      # rows: high bias first
    Z = np.clip(zoom(Z, (h / Z.shape[0], w / Z.shape[1]), order=3), 0, 1)
    rgba = colormaps["magma"](Z)
    return rgba


def to_surface(rgba, alpha):
    """Premultiplied BGRA surface for cairo from float RGBA and a per-pixel alpha."""
    a = np.clip(alpha, 0, 1)[..., None]
    rgb = rgba[..., :3] * a
    buf = np.empty(rgba.shape[:2] + (4,), np.uint8)
    buf[..., 0] = (rgb[..., 2] * 255).round()
    buf[..., 1] = (rgb[..., 1] * 255).round()
    buf[..., 2] = (rgb[..., 0] * 255).round()
    buf[..., 3] = (a[..., 0] * 255).round()
    h, w = buf.shape[:2]
    data = bytearray(buf.tobytes())
    return cairo.ImageSurface.create_for_data(data, cairo.FORMAT_ARGB32, w, h, w * 4), data


def text(ctx, s, x, y, size, rgba, family="Inter", bold=False):
    ctx.select_font_face(family, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    ctx.set_source_rgba(*rgba)
    ctx.move_to(x, y)
    ctx.show_text(s)
    return ctx.text_extents(s)[4]          # x advance


def chip(ctx, s, x, y, size=30, pad=22, h=62):
    ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(size)
    tw = ctx.text_extents(s)[4]
    w, r = tw + 2 * pad, h / 2
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -np.pi / 2, np.pi / 2)
    ctx.arc(x + r, y + r, r, np.pi / 2, 3 * np.pi / 2)
    ctx.close_path()
    ctx.set_source_rgba(*hexrgb("#1F1640"))
    ctx.fill_preserve()
    ctx.set_source_rgba(*hexrgb("#DE4968", 0.85))
    ctx.set_line_width(2.5)
    ctx.stroke()
    ctx.set_source_rgba(*hexrgb("#FFE3D3"))
    ctx.move_to(x + pad, y + h / 2 + size * 0.36)
    ctx.show_text(s)
    return w


def main(out=ROOT / "assets" / "banner.png"):
    z = np.load(ROOT / "results/task3/maps_wong2020_fig1c_low_res.npz")
    rep = json.load(open(ROOT / "results/task3/task3_wong2020.json"))
    bt = rep["bootstrap"]

    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    ctx.set_source_rgb(*BG)
    ctx.paint()

    # the measured cascade, fading in from the left
    x0, mw = 1080, W - 1080
    keep = np.abs(z["bias"]) <= 52.0                                  # drop the high-pass edge rows
    rgba = map_rgba(z["data"][keep], mw, H)
    xs = np.arange(mw)
    alpha = np.clip((xs - 40) / 420.0, 0, 1) ** 1.4
    alpha = np.broadcast_to(alpha[None, :], (H, mw)).copy()
    m_surf, _keep = to_surface(rgba, alpha)
    ctx.set_source_surface(m_surf, x0, 0)
    ctx.paint()
    # integer fillings, faint
    nu = z["nu"]
    for n in range(-3, 4):
        fx = x0 + (n - nu.min()) / (nu.max() - nu.min()) * mw
        if fx < x0 + 380:
            continue
        ctx.set_source_rgba(1, 1, 1, 0.16)
        ctx.set_line_width(1.5)
        ctx.move_to(fx, 0)
        ctx.line_to(fx, H - 70)
        ctx.stroke()
        ctx.set_source_rgba(1, 1, 1, 0.55)
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(22)
        lab = f"ν={n:+d}" if n else "ν=0"
        ctx.move_to(fx - ctx.text_extents(lab)[4] / 2, H - 82)
        ctx.show_text(lab)
    # caption on the map
    cap = (f"Real STM cascade · Wong et al., Nature 2020 · reported θ 1.06° · "
           f"TwistLock, fitted blind: θ {bt['theta_mean']:.2f} ± {bt['theta_sd']:.2f}°")
    ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(23)
    cw = ctx.text_extents(cap)[4]
    ctx.set_source_rgba(*hexrgb("#0C0A1E", 0.72))
    ctx.rectangle(W - cw - 56, H - 56, cw + 36, 40)
    ctx.fill()
    ctx.set_source_rgba(*hexrgb("#F4EEFF", 0.92))
    ctx.move_to(W - cw - 38, H - 28)
    ctx.show_text(cap)

    # title block
    X = 110
    text(ctx, "MIC HACKATHON 3  ·  CHALLENGE 2.3  ·  CASCADE HUNTERS", X, 168, 30, hexrgb("#FE9F6D"), bold=True)
    text(ctx, "TwistLock", X - 6, 330, 172, hexrgb("#FFF7EA"), family="Inter Display", bold=True)
    text(ctx, "Fit the microscope, then read the cascade.", X, 420, 52, hexrgb("#F4EEFF"), bold=True)
    text(ctx, "Twist angle, screening and w0/w1 from magic-angle graphene STM maps", X, 478, 32, hexrgb("#B8ADD9"))
    cx = X
    for s in ("60/60 exact on dev", "600/600 on fresh synthetic", "baseline 0.833 → 1.000"):
        cx += chip(ctx, s, cx, 548) + 18
    text(ctx, "Hanah Rahman", X, 688, 30, hexrgb("#FFF7EA", 0.9), bold=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    surf.write_to_png(str(out))
    print("wrote", out)


if __name__ == "__main__":
    main()
