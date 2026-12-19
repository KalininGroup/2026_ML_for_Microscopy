"""Pictures to look at: the image with the mask in colour, and beside it the image with the error map, in the colours of the page and with their key.
Made from what the page shows (errormaps.py), so a corrected mask is drawn as corrected. Not for measuring: that is what results/approved and results/error-maps are for."""
import io
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from . import OBJECTS, kinds, look
from .judging import ROW

WIDE, GAP, LINE = 640, 16, 24  # pixels: the least width of one image, between things, and for a line of text


def doubt_colours(level):
    """Red, green and blue for each step of the doubt, 1 to 63. The page has one colour for it, or several steps from light to dark."""
    steps = np.array(look.palette()["doubt"], float)
    return np.stack([np.interp((level - 1) / 62, np.linspace(0, 1, len(steps)), steps[:, k]) if len(steps) > 1 else np.full(np.shape(level), steps[0, k]) for k in range(3)], -1)


def slices(says, level):
    """Of a volume the slice with the most doubt, and two others that show the thing, away from that one."""
    if len(says) == 1:
        return [0]
    there = np.flatnonzero((says > 0).any((1, 2))) if says.any() else np.arange(len(says))
    most = int((level > 0).sum((1, 2)).argmax()) if level.any() else int(there[len(there) // 2])
    others = sorted((int(there[len(there) * n // 6]) for n in (1, 3, 5)), key=lambda z: -abs(z - most))[:2]
    return sorted({most, *others})


def picture(store, c, j, says, level):
    (W, H), blind = c["size"], c["masks"][j].get("blind")
    sheet = np.asarray(Image.open(store.path / "cases" / f"{c['file']}.webp").convert("L"))
    colours = np.array([(0, 0, 0), *look.colours_of(c["classes"], OBJECTS[c["object"]].get("free"))], float)
    big = max(1, round(WIDE / W)) if W < WIDE else 1
    font, small = ImageFont.load_default(17), ImageFont.load_default(14)
    chosen, wide, high = slices(says, level), W * big, H * big
    used = [k for k in np.unique(says[chosen]).tolist() if k]
    page = Image.new("RGB", (2 * wide + 3 * GAP, GAP + LINE + len(chosen) * (LINE + high + GAP) + LINE + GAP), "white")
    pen = ImageDraw.Draw(page)
    source = c["masks"][j]["source"]
    title = f"{c['id']}, mask {j + 1}, {source}"
    pen.text((GAP, GAP - 4), title if len(title) < 90 else title[:87] + "...", "black", font)
    y = GAP + LINE
    for z in chosen:
        grey = sheet[z // ROW * H:z // ROW * H + H, z % ROW * W:z % ROW * W + W] if len(says) > 1 else sheet[:H, :W]
        where = f", slice {z * c['step'][1] + 1} of {c['raw'][2]}" if len(says) > 1 else ""
        base, k, d = np.repeat(grey[..., None], 3, 2).astype(float), says[z].astype(int), level[z]
        edge = np.zeros(k.shape, bool)
        edge[:, :-1] |= k[:, 1:] != k[:, :-1]
        edge[:-1] |= k[1:] != k[:-1]
        line = np.where(k > 0, k, np.maximum(np.roll(k, -1, 1), np.roll(k, -1, 0)))  # a border belongs to the thing and not to the background
        mask = np.where((k > 0)[..., None], .62 * base + .38 * colours[k], base)
        mask[edge] = colours[line[edge]]
        wrong = base.copy()
        if d.any():
            wrong[d > 0] = .2 * base[d > 0] + .8 * doubt_colours(d[d > 0].astype(float))
        for x, a, words in ((GAP, mask, f"The mask{where}"), (2 * GAP + wide, wrong, "The tool cannot say where it is wrong" if blind else f"Where it may be wrong{where}")):
            pen.text((x, y + 2), words, "black", small)
            page.paste(Image.fromarray(a.clip(0, 255).astype(np.uint8)).resize((wide, high), Image.NEAREST), (x, y + LINE))
        y += LINE + high + GAP
    x = GAP
    for k in used:
        pen.rectangle((x, y + 2, x + 14, y + 16), tuple(colours[k].astype(int).tolist()))
        pen.text((x + 20, y), c["classes"][k], "black", small)
        x += 40 + int(pen.textlength(c["classes"][k], small))
    if not blind:
        x = 2 * GAP + wide
        pen.text((x, y), "Doubt 0.5", "black", small)
        x += int(pen.textlength("Doubt 0.5", small)) + 8
        for n in range(63):
            pen.rectangle((x + 2 * n, y + 2, x + 2 * n + 1, y + 16), tuple(doubt_colours(np.array(n + 1.)).astype(int).tolist()))
        pen.text((x + 134, y), "1", "black", small)
    out = io.BytesIO()
    page.save(out, "PNG")
    return out.getvalue()
