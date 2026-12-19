"""A corrected copy of a mask: every place where the person saw something else is filled with what they saw. The lab's own file is only read.

The page shows the same on its small copy (fixes() and corrected() in app.js). What is written here has the size of the original.
"""
import gzip, io, math, pathlib
import numpy as np
import tifffile
from scipy import ndimage as ndi
from . import Problem, readers
from .judging import as_word, swap_in


def small(store, c):
    """(masks, height, width) as the page has them: class | place << 4 | how likely wrong << 10."""
    W, H = c["size"]
    try:
        return np.frombuffer(gzip.decompress((store.path / "cases" / f"{c['file']}.masks.gz").read_bytes()), "<u2").reshape(len(c["masks"]), H, W)
    except (OSError, ValueError, EOFError):
        raise Problem("The results of this image cannot be read any more. Run the tool again on this folder.")


def inside(path, width, height, scale=1):
    """The pixels with their middle inside an outline that a person drew, also where it crosses itself. The same sum as within() in app.js, so
    that the file is what they saw."""
    turn, path = np.zeros((height, width), np.int32), [(x / scale, y / scale) for x, y in path]
    for (x0, y0), (x1, y1) in zip(path, path[1:] + path[:1]):
        a, b, e, d = (x0, y0, x1, y1) if y1 > y0 else (x1, y1, x0, y0)
        ys = np.arange(max(0, math.ceil(b - .5)), min(height, math.ceil(d - .5)))
        xs = np.maximum(0, np.ceil(a + (ys + .5 - b) / ((d - b) or 1) * (e - a) - .5)).astype(int)
        turn[ys[xs < width], xs[xs < width]] += 1 if y1 > y0 else -1
    return turn.cumsum(1) != 0


def _by_class(vals, says):
    """The class a mask has inside a drawn outline. If says is given, a mask matches only when under 2% of pixels disagree; otherwise return its main wrong class."""
    n = np.bincount(vals, minlength=16)
    if says is not None:
        if int(len(vals) - n[says]) >= max(1, math.ceil(0.02 * len(vals))):
            n[says] = 0
            return int(n.argmax())
        return says
    return int(n.argmax())


def look(store, c, path, says=None):
    """An outline the way the page needs it, and which class each mask has inside it."""
    (W, H), f = c["size"], c["step"][0]
    region = inside(path, W, H, f)
    if region.sum() < 4:
        raise Problem("That is too small. Zoom in and draw it again.")
    ys, xs = np.nonzero(region)
    by = {m["source"]: _by_class(a[region] & 15, says) for m, a in zip(c["masks"], small(store, c))}
    return {"z": 0, "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], "size": int(region.sum()),
            "path": "M" + "L".join(f"{x / f:.1f} {y / f:.1f}" for x, y in path) + "Z"}, by


def means(f, v, classes):
    """The class a person named for place f, or None: "not sure", or only what it is not."""
    if v == "others":
        return f["others"] if f["others"] is not None else 1 - f["says"] if classes == 2 else None
    return v if type(v) is int else f["says"] if v == "mask" else None


def fixes(c, said, j):
    """What the person saw that mask j does not have: [(which, place or outline, class)], in the order they said it. Also as a word, so
    that the page and the tool are sure to mean the same."""
    out = []
    if c.get("slices") != 1:
        return out, ""
    for key, v in said.get("flags", {}).items():
        m, i = map(int, key.split(":"))
        f = c["masks"][m]["flags"][i]
        k = means(f, v, len(c["classes"]))
        if k is not None and f["by"][j] != k:
            out.append((key, f, k))
    out += [(f"s:{n}", f, f["says"]) for n, f in said.get("spots", {}).items() if f["by"][j] != f["says"]]
    return out, ";".join(f"{key}={k}" for key, _, k in out)


def number_of(k, old, c, numbers):
    """How this lab writes class k: the number it explained (kinds.py), or ours. Of several, the one this mask has most of, as a mask of one
    thing may be written with 255."""
    if numbers:
        mine = [int(n) for n, name in numbers.items() if name == c["classes"][k]]
        if not mine:
            raise Problem(f"Your masks have no number for {as_word(c['classes'][k])}, so the corrected mask cannot be written. Accept it as it came in, or open the folder again and say which number means {as_word(c['classes'][k])}.")
        return max(mine, key=lambda n: (np.count_nonzero(old == n), -n))
    if len(c["classes"]) == 2 and k and (old > 0).any():
        there, many = np.unique(old[old > 0], return_counts=True)
        return there[many.argmax()].item()
    return k


def write(store, c, j, key):
    """Make the corrected copy of mask j. Returns what the results say about it."""
    said = store.said(c["id"]).get(c["id"], {})
    todo, now = fixes(c, said, j)
    if not todo or now != key:
        raise Problem("Your answers changed in another window. Look at the image again before you accept it.")
    source = c["masks"][j]["source"]
    case = next((x for x in readers.scan(pathlib.Path(store.run["folder"]), empty=True)["cases"] if x["id"] == c["id"]), None)
    file = dict(case["masks"]).get(source) if case else None
    if not file or readers.stamp(file) != readers.content(c["files"], source):
        raise Problem("The file of this mask changed or is gone, so it cannot be corrected. Run the tool again on this folder.")
    old, about = readers._read(file, f"The mask from {source}")
    new, (X, Y, _), f = old.copy(), c["raw"], c["step"][0]
    page = small(store, c)
    try:
        marks = np.unpackbits(np.frombuffer(gzip.decompress((store.path / "cases" / f"{c['file']}.marks.gz").read_bytes()), np.uint8), count=len(page) * Y * X).reshape(len(page), Y, X).astype(bool)
    except (OSError, ValueError, EOFError):
        raise Problem("The results of this image cannot be read any more. Run the tool again on this folder.")
    theirs = [number_of(k, old, c, store.run.get("numbers") or {}) for _, _, k in todo]
    new = new.astype(np.promote_types(new.dtype, np.min_scalar_type(max(theirs))))
    changes, lines = np.zeros(old.shape, bool), {str(x["spot"]): x for x in store.lines if x["kind"] == "spot" and x.get("case") == c["id"]}
    for (which, place, k), number in zip(todo, theirs):
        a, b = which.split(":")
        if a == "s":
            region = inside(lines[b]["path"], X, Y)
        else:
            # The small copy says which place, and the marks at full size where exactly. One pixel of the copy further out, as it
            # rounds the edge away, but never into another place. A copy of full size rounds nothing: the place is what they saw
            at = page[int(a)] >> 4 & 63
            near = (at == int(b) + 1) | ndi.binary_dilation(at == int(b) + 1, np.ones((3, 3))) & (at == 0)
            grow = lambda x: np.repeat(np.repeat(x, f, 0), f, 1)[:Y, :X]
            region = at == int(b) + 1 if f == 1 else grow(near) & marks[int(a)] | grow((at == int(b) + 1) & (page[int(a)] >> 10 == 0))  # the last: small holes that places() closed
        new[region] = number
        changes |= region
    to = store.path / "corrected" / source / (file.name if file.suffix.lower() in readers.TIFF else f"{file.stem}.tif")  # always a TIFF
    to.parent.mkdir(parents=True, exist_ok=True)
    data = io.BytesIO()
    tifffile.imwrite(data, new, compression="zlib", description=about if about.isascii() else None, metadata=None)
    swap_in(to, data.getvalue())
    return {"file": f"corrected/{source}/{to.name}", "places": len(todo), "pixels": int((new != old).sum()), "key": key, "digest": readers.stamp(to),
            "changes": [{"place": which, "box": [min(v * f, c["raw"][i % 2]) for i, v in enumerate(place["box"])], "to": c["classes"][k]} for which, place, k in todo]}
