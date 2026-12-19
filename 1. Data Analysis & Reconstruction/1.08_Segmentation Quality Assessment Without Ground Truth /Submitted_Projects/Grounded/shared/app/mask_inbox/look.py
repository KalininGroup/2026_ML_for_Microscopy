"""grounded check-folder: did every image find its masks, and do the class numbers mean what the tool thinks? Nothing is judged or changed.
The numbers are the one thing no program can check, so it draws them over the images, for a person to look at."""
import json, pathlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .results import place
from . import HERE, OBJECTS, Problem, kinds, readers

WIDE, ROWS, MASKS = 420, 3, 3  # pixels, images and masks in the picture


def palette():
    """The colours of the page, from its own file."""
    text = (HERE / "web/colours.js").read_text(encoding="utf-8")
    return json.loads(text[text.index("= {") + 2:text.index("};") + 1])


def colours_of(classes, free=False):
    """One for each class but the background, as on the page."""
    p = palette()
    return [tuple(c) for c in ([p["one"]] if len(classes) == 2 else p["other" if free else "classes"])]


def check(folder, object, picture=None, numbers=None, say=print):
    """True if nothing is wrong. Says in words what it found."""
    found, kind = readers.scan(folder), kinds.kind(object, numbers, kinds.before(place(folder)))
    classes, meaning, colours = kind["classes"], kinds.ours(kind), colours_of(kind["classes"], OBJECTS[kind["object"]].get("free"))
    cases, sources, wrong, lacks, share, n, rows = found["cases"], found["sources"], [], [], np.zeros(len(classes)), 0, []
    some = {round(i * (len(cases) - 1) / max(1, ROWS - 1)) for i in range(ROWS)}  # the first, the last and one between them
    for k, case in enumerate(cases):
        there = [s for s, _ in case["masks"]]
        lacks += [f"{case['id']}: no mask from {', '.join(s for s in sources if s not in there)}."] if set(sources) - set(there) else []
        try:
            image = readers.image(case["image"])[0]
        except Problem as e:
            wrong.append(f"{case['id']}: {e}")
            continue
        row = []
        for source, path in case["masks"]:
            try:
                mask = readers.mask(path, source, image.shape, classes, meaning=meaning)
            except Problem as e:
                wrong.append(f"{case['id']}: {e}")
                continue
            share, n = share + np.bincount(mask.ravel(), minlength=len(classes)) / mask.size, n + 1
            if picture and k in some and len(row) < MASKS:
                row.append((source, mask))
        if row:
            rows.append(draw(case["id"], image, row, colours))
    say(f"{len(cases)} images, and masks from {len(sources)} model{'s' * (len(sources) != 1)}: {', '.join(sources) or 'none'}.")
    odd = kinds.unfit(kind["name"], OBJECTS[kind["object"]].get("deep"), cases, len(cases))
    for line in [*([odd] if odd else []), *found["notes"], *lacks, *wrong]:
        say(f"- {line}")
    if n:
        say("How much of an image each class covers:")
        for c, name in enumerate(classes):
            say(f"  {c} {name.lower()}: {100 * share[c] / n:.1f}%{'' if share[c] else '  (never used. Is that right?)'}")
    if picture and rows:
        save(picture, rows, classes, colours)
        say(f"Look at {picture}: is each colour on the right thing? The tool cannot know that.")
    elif n:
        say("Do the numbers mean the right things? Add --picture check.png, and look at it.")
    say(("Every image has a mask from every model, and the tool can read them all." if not odd else "The files are fine, but not for this object.") if not (lacks or wrong) else f"Images that lack a mask: {len(lacks)}. Files that cannot be used: {len(wrong)}. The tool sends such images to a person.")
    return not (lacks or wrong or odd)


def draw(name, image, masks, colours):
    """One row: the image, and the same with each mask over it. Of a volume, the slice with the most in it."""
    if image.ndim == 3:
        z = int((masks[0][1] > 0).sum((1, 2)).argmax())
        image, masks, name = image[z], [(s, m[z]) for s, m in masks], f"{name}, slice {z + 1}"
    step = -(-image.shape[1] // WIDE)
    grey = image[::step, ::step].astype(np.float32)
    lo, hi = np.percentile(grey, (1, 99))
    grey = np.repeat(((grey - lo) / max(hi - lo, 1e-6) * 255).clip(0, 255)[..., None], 3, 2)
    out = [(name, grey.astype(np.uint8))]
    for source, mask in masks:
        small = mask[::step, ::step]
        paint = np.array([(0, 0, 0), *(colours[i % len(colours)] for i in range(int(small.max())))], np.float32)[small]
        out.append((source, np.where(small[..., None] > 0, .5 * grey + .5 * paint, grey).astype(np.uint8)))
    return out


def save(path, rows, classes, colours):
    gap, line, font = 12, 26, ImageFont.load_default(15)
    wide = max(sum(p.shape[1] + gap for _, p in row) for row in rows) + gap
    page = Image.new("RGB", (max(wide, 600), sum(row[0][1].shape[0] + line + gap for row in rows) + 2 * line + gap), "white")
    pen, y = ImageDraw.Draw(page), gap
    for row in rows:
        x = gap
        for name, p in row:
            pen.text((x, y), name if len(name) < 46 else f"{name[:43]}...", "black", font)
            page.paste(Image.fromarray(p), (x, y + line - 4))
            x += p.shape[1] + gap
        y += row[0][1].shape[0] + line + gap
    x = gap
    pen.text((x, y), f"No colour: 0 {classes[0].lower()}", "black", font)
    x += 190
    for c, name in enumerate(classes[1:], 1):
        pen.rectangle((x, y + 2, x + 15, y + 17), colours[(c - 1) % len(colours)])
        pen.text((x + 21, y), f"{c} {name.lower()}", "black", font)
        x += 40 + int(pen.textlength(f"{c} {name.lower()}", font))
    try:
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        page.save(path)
    except (OSError, ValueError) as e:
        raise Problem(f"The picture could not be saved as {path}. {e}")
