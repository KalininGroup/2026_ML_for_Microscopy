# Motion primitives for the Pillow renderers: cards that move and grow, figures with slow camera moves,
# wipes, and scene-to-scene crossfades. Any scene can draw into an offscreen card and place it anywhere,
# so a small plot can be introduced beside a figure and then enlarged to fill the frame without redrawing it
# at a second layout.
from PIL import Image, ImageDraw

from v5render import BG, W, H, smooth

CARD = (15, 21, 42)
EDGE = (44, 52, 80)


def lerp(a, b, p):
    return tuple(x + (y - x) * p for x, y in zip(a, b))


def rect_at(r0, r1, p):
    """Rectangle (x, y, w, h) part way from r0 to r1, eased."""
    return lerp(r0, r1, smooth(p))


def card(fn, size, *args):
    """Run fn(img, draw, *args) on a blank card of `size` and return the image."""
    img = Image.new("RGB", size, CARD)
    fn(img, ImageDraw.Draw(img), *args)
    return img


def _mask(size, radius, a):
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius, fill=int(255 * a))
    return m


def place(im, src, rect, a=1.0, radius=18, edge=True):
    """Paste src scaled into rect = (x, y, w, h) with rounded corners, faded by a."""
    if a <= 0:
        return
    x, y, w, h = (int(round(v)) for v in rect)
    if w < 4 or h < 4:
        return
    s = src.convert("RGB").resize((w, h), Image.LANCZOS if w < src.width else Image.BICUBIC)
    im.paste(s, (x, y), _mask((w, h), radius, a))
    if edge:
        c = tuple(int(BG[i] + (EDGE[i] - BG[i]) * a) for i in range(3))
        ImageDraw.Draw(im).rounded_rectangle((x, y, x + w - 1, y + h - 1), radius, outline=c, width=2)


def drift(src, t, z0=1.0, z1=1.12, pan=(0.0, 0.0)):
    """Crop of src for a slow push-in: zoom z0 -> z1 over t in 0..1, center offset by pan (fractions)."""
    z = z0 + (z1 - z0) * smooth(t)
    w, h = src.width / z, src.height / z
    cx = src.width / 2 + pan[0] * src.width * smooth(t)
    cy = src.height / 2 + pan[1] * src.height * smooth(t)
    x0 = min(max(cx - w / 2, 0), src.width - w)
    y0 = min(max(cy - h / 2, 0), src.height - h)
    return src.crop((int(x0), int(y0), int(x0 + w), int(y0 + h)))


def wipe(a_img, b_img, p, line=None):
    """a_img with b_img revealed left to right up to fraction p; returns the new image."""
    out = a_img.copy()
    cut = int(a_img.width * smooth(p))
    if cut > 0:
        out.paste(b_img.crop((0, 0, cut, b_img.height)), (0, 0))
    if line and 0 < cut < a_img.width:
        ImageDraw.Draw(out).line((cut, 0, cut, out.height), fill=line, width=5)
    return out


def crossfade(prev, cur, t, span=0.5):
    """Scene change: blend the outgoing scene's last frame into the incoming one over `span` s."""
    if prev is None or t >= span:
        return cur
    return Image.blend(prev, cur, smooth(t / span))
