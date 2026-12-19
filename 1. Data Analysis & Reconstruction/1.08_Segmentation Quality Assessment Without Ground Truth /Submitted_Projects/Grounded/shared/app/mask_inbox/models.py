"""Where each model goes wrong, and which images to correct first, for the person who builds the models.

A model counts as wrong where all the other masks agree with each other and it differs. Where a person answered or drew, their word
counts instead. Every rule here was checked against the corrected masks of our dev images, and what did not hold is not on the page.

It works on the small copies in the results folder, so it opens at once and never reads the lab's own files.
"""
import collections, json, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as ndi
from scipy.sparse.csgraph import connected_components
from skimage.measure import find_contours
from . import Problem, correct
from .judging import fewer_points
from .upnext import ALIKE, tiny

IMAGES, OFTEN, FIRST = 10, 5, 5  # fewest images to say anything, fewest for one kind of mistake, and how many to correct first
LEAST = 60                       # fewest pixels of the small copy for a mistake to count in an image
SCENES, MOSTLY = 4, .6           # "mostly in dark parts": seen in this many scenes, and this share of it there. By luck it is .2


def nameless(source):
    """The organisers' volumes number their masks for each volume anew, so pred_3 is not one model."""
    return bool(re.fullmatch(r"pred_\w+", source))


def answers(c, said, packed):
    """What a person said about this image: [(where, the place, the right class or None)]."""
    told = []
    for key, v in said.get("flags", {}).items():
        m, i = map(int, key.split(":"))
        told.append((packed[m] >> 4 & 63 == i + 1, c["masks"][m]["flags"][i], correct.means(c["masks"][m]["flags"][i], v, len(c["classes"]))))
    for f in said.get("spots", {}).values():
        told.append((correct.inside([[float(v) for v in p.split()] for p in f["path"][1:-1].split("L")], *c["size"]), f, f["says"]))
    return told


def mistakes(masks, j, told):
    """Where mask j is wrong: (where the others agree, [(the right classes, where it has another one, did a person say so)])."""
    mine, others = masks[j], np.delete(masks, j, 0)
    agreed = (others == others[0]).all(0) if len(others) > 1 else np.zeros(mine.shape, bool)  # with two masks nobody can tell which one is wrong
    right = np.where(agreed, others[0] if len(others) else 0, mine)
    wrong = ndi.binary_opening(mine != right, np.ones((3, 3)))  # without the thin slivers along borders
    pieces = [(right, wrong, False)]
    for region, f, k in told:
        wrong &= ~region
        if k is not None and f["by"][j] != k:
            pieces.append((np.full_like(mine, k), region & (mine == f["by"][j]), True))
    return agreed, pieces


def look(store, c, said):
    """One image: what it looks like in small, and per model its mistakes as {(right class, what it marks): [pixels, of those in
    dark parts, in bright parts, and known from a person]}."""
    packed, grey = correct.small(store, c), Image.open(store.path / "cases" / f"{c['file']}.webp").convert("L")
    masks, told, out = packed & 15, answers(c, said, packed), {}
    soft = np.asarray(grey.filter(ImageFilter.GaussianBlur(2)))
    for j, m in enumerate(c["masks"]):
        mine, (agreed, pieces) = masks[j], mistakes(masks, j, told)
        found = collections.defaultdict(lambda: [0, 0, 0, 0])
        for right, where, person in pieces:
            pairs = np.bincount(right[where].astype(int) * 16 + mine[where], minlength=256)
            for pair in np.flatnonzero(pairs if person else pairs >= LEAST):
                k, marks = divmod(int(pair), 16)
                here = soft[where & (right == k) & (mine == marks)]
                dark, bright = ends(soft[agreed & (pieces[0][0] == k)])
                for n, v in enumerate((len(here), (here <= dark).sum(), (here >= bright).sum(), person * len(here))):
                    found[k, marks][n] += int(v)
        out[m["source"]] = dict(found)
    return tiny(grey), out


def ends(greys):
    """Up to which grey lies the darkest fifth of these pixels, and from which the brightest. Out of reach where so many have the
    same grey that it would be no fifth."""
    n = np.cumsum(np.bincount(greys, minlength=256))
    if not n[-1]:
        return -1, 256
    dark, bright = int(np.searchsorted(n, .2 * n[-1])), int(np.searchsorted(n, .8 * n[-1]))
    return dark if n[dark] < .4 * n[-1] else -1, bright if not bright or n[bright - 1] > .6 * n[-1] else 256


def report(store):
    """{"images", "answers", "models": [{"model", "says", "more", "first": [...]}]}, the one with the largest wrong area first, or {"nothing": why}."""
    with store.lock:
        said = store.said()
        cases = [c for c in store.cases.values() if c["status"] == "done" and c.get("slices") == 1]
        volumes = any(c.get("slices", 1) > 1 for c in store.cases.values())
    names = {m["source"] for c in cases for m in c["masks"]}
    if volumes and not cases:
        return {"nothing": "This does not work for volumes yet."}
    if len(names) < 2 or any(map(nameless, names)):
        return {"nothing": "This needs the masks of two or more models, each in a folder with its name."}
    if len(cases) < IMAGES:
        return {"nothing": f"This needs {IMAGES} images or more."}
    kept = store.__dict__.setdefault("looked", {})  # worked out once, until the files, the judge or the answers change

    def once(c):
        s = {k: said.get(c["id"], {}).get(k, {}) for k in ("flags", "spots")}
        key = c["files"], c["judge"], json.dumps(s, sort_keys=True)
        if kept.get(c["id"], (None,))[0] != key:
            try:
                kept[c["id"]] = key, look(store, c, s)
            except (Problem, OSError, ValueError):  # it is being judged again this moment, or its files are gone
                return None
        return kept[c["id"]][1]

    with ThreadPoolExecutor(4) as pool:
        seen = [(c, x) for c, x in zip(cases, pool.map(once, cases)) if x]
    if not seen:
        return {"nothing": "The results of these images cannot be read any more. Run the tool again on this folder."}
    small = np.stack([x[0] for _, x in seen])
    group = connected_components(small @ small.T >= ALIKE)[1]
    models = [about(name, [(c, x[1].get(name), g) for (c, x), g in zip(seen, group)], len(seen)) for name in names]
    if not any(m["wrong"] for m in models):
        return {"nothing": "With two models, nobody can tell which one is wrong. Answer questions first, then look here again." if len(names) == 2 else "The masks are nearly the same everywhere, so there is nothing to compare."}
    models.sort(key=lambda m: (-m["wrong"], m["model"]))
    for i, m in enumerate(models):
        if m["says"].startswith("Too few") and any(x["first"] for x in models[i + 1:]):  # it stands above one that has a pattern, so its area is the larger
            m["says"] = "Its mistakes are large, but in too few images to see a pattern."
        for x in m["first"]:
            try:
                x["marks"] = marks(store, store.cases[x["case"]], said.get(x["case"], {}), x["mask"])
            except (Problem, OSError, ValueError, KeyError):
                x["marks"] = []
    return {"images": len(seen), "answers": sum(len(said.get(c["id"], {}).get("flags", {})) + len(said.get(c["id"], {}).get("spots", {})) for c, _ in seen), "models": models}


def marks(store, c, said, j):
    """The outlines of the mistakes, for the small picture."""
    packed = correct.small(store, c)
    masks = packed & 15
    wrong = np.any([where for _, where, _ in mistakes(masks, j, answers(c, said, packed))[1]], 0)
    piece, _ = ndi.label(wrong, np.ones((3, 3)))
    big = np.bincount(piece.ravel()) >= LEAST
    big[0] = False
    fat = ndi.binary_dilation(np.pad(big[piece], 4), iterations=3)  # so that it can be seen in a small picture
    return ["M" + "L".join(f"{x - 4:.0f} {y - 4:.0f}" for y, x in fewer_points(line, .8)) + "Z" for line in find_contours(fat.astype(float), .5)]


def about(name, rows, images):
    """What can be said about one model. rows: (case, its mistakes there or None, which images look alike)."""
    kinds, rows = collections.defaultdict(list), [(c, f, g) for c, f, g in rows if f]
    for c, found, g in rows:
        for kind, n in found.items():
            kinds[kind].append((g, *n))
    total = sum(n[1] for k in kinds.values() for n in k)
    out = {"model": name, "wrong": total, "says": "", "more": "", "first": []}
    often = sorted(((sum(n[1] for n in v), k) for k, v in kinds.items() if len(v) >= OFTEN), reverse=True)
    if not often:
        return {**out, "says": "Too few mistakes found to say where it goes wrong."}
    classes = rows[0][0]["classes"]
    (n, top), where = often[0], {k: light(kinds[k]) for _, k in often}
    if n >= .3 * total:
        out.update(says=f"{words(classes, top, kinds[top])}{where[top]}.", more=f"In {len(kinds[top])} of {images} images{scenes(kinds[top])}.")
    else:
        out["says"] = "No single kind of mistake stands out."
    second = next((k for n, k in often if where[k] and n >= .05 * total and (k != top or not out["more"])), None)
    if second:
        out["more"] += f" It also marks{words(classes, second, kinds[second])[5:]}{where[second]}."
    # One from each group of images that look alike, as the others would teach the model the same
    size = lambda found: sum(n[0] for n in found.values())
    for c, found, g in sorted(rows, key=lambda r: -size(r[1])):
        like = next((x for x in out["first"] if x["group"] == g), None)
        if like:
            like["like"].append(c["id"])
        elif len(out["first"]) < FIRST:
            kind = max(found, key=lambda k: found[k][0])
            out["first"].append({"case": c["id"], "mask": next(j for j, m in enumerate(c["masks"]) if m["source"] == name), "group": g, "like": [],
                                 "why": words(classes, kind, [(g, *found[kind])]), "from": "your answers" if found[kind][3] * 2 > found[kind][0] else "the other masks"})
    for x in out["first"]:
        del x["group"]
    return out


def words(classes, kind, found):
    """found: (group, pixels, dark, bright, from a person) for each image."""
    right, marks = (classes[k] for k in kind)
    return f"Marks {marks} where {'you' if 2 * sum(n[4] for n in found) > sum(n[1] for n in found) else 'the others'} say {right}"


def scenes(found):
    """Many images of few scenes: a problem with those samples more than with the model."""
    n = len({f[0] for f in found})
    return f", which show only {n} different scene{'s' if n > 1 else ''}" if n * 3 <= len(found) or n == 1 else ""


def light(found):
    """Is this mistake mostly in dark or bright parts? Only if it is over all pixels, and also when each scene counts the same."""
    groups = collections.defaultdict(list)
    for g, *n in found:
        groups[g].append(n[:3])
    sums = np.array([np.sum(v, 0) for v in groups.values()])
    for k, word in ((1, "dark"), (2, "bright")):
        if len(sums) >= SCENES and sums[:, k].sum() >= MOSTLY * sums[:, 0].sum() and (sums[:, k] / sums[:, 0]).mean() >= MOSTLY:
            return f", mostly in {word} parts of the image"
    return ""


def table(store):
    """The images to correct first, one row for each model and image."""
    rows = [["model", "order", "case", "why", "compared_with", "images_like_it"]]
    for m in report(store).get("models", []):
        rows += [[m["model"], n, x["case"], x["why"], x["from"], " ".join(x["like"])] for n, x in enumerate(m["first"], 1)]
    return rows
