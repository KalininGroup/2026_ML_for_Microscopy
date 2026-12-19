"""The judge for an object nobody described. What is judged like tissue has no quality, and very big images are judged on a smaller copy (LARGE).

Three or more masks: ordered by how far each agrees with the others. With five or more masks of one thing, by the vote of volumes.py. One or two: by loose pieces, and by whether the borders lie on edges in
the image. No limit was ever set for such an object, so a person decides about every image."""
import numpy as np
import scipy.ndimage as ndi
from . import back, between, checks, one_mask, person, smaller, volumes

MANY = 5  # masks for a vote, one fewer than for vesicles: on two other kinds of volumes it was better from five on
LARGE = {2: 4e6, 3: 40e6}  # an image with more pixels is made smaller first
PERSON = "The tool knows no limits for this kind of object, so a person always decides."


def bites(masks):
    """Do these masks of a volume look like one big one from which each leaves out some parts, as those of tissue do? Then a plain vote puts the worst first."""
    if len(masks) < 5 or masks[0].ndim != 3:
        return False
    on = [m > 0 for m in masks]; size = np.array([int(m.sum()) for m in on], float); big = int(size.argmax())
    if np.mean([m.mean() for m in on]) < .15:
        return False
    inside = [float((m & on[big]).sum() / size[j]) for j, m in enumerate(on) if j != big and size[j] > 10]
    return bool(inside) and np.mean(inside) >= .88 and np.median(size) / max(size[big], 1) <= .92


def as_tissue(out):
    """Judged like placenta, but the limits of placenta say nothing about another object. So without a quality, and a person decides."""
    for m in out["masks"]: m["quality"] = None
    return {"masks": out["masks"], **person(out["masks"]), "why": f"The masks are only compared with each other. {PERSON}"}


def overlap(a, b, classes):
    """The average over the classes of the overlap (Dice) of two masks."""
    each = [2 * ((a == c) & (b == c)).sum() / s for c in classes if (s := (a == c).sum() + (b == c).sum())]
    return float(np.mean(each)) if each else 1.0


def loose_pieces(mask, classes):
    """The pieces smaller than 1% of the biggest one of their class: (score, how many, where)."""
    n, where = 0, np.zeros(mask.shape, bool)
    for c in classes:
        lab, pieces = ndi.label(mask == c)
        if pieces <= 1: continue
        sizes = np.bincount(lab.ravel())[1:]; tiny = sizes < max(sizes.max() * 0.01, 1)
        n += int(tiny.sum()); where |= np.r_[False, tiny][lab]
    return float(np.exp(-np.log1p(n / (max(np.isin(mask, classes).sum(), 1) / 1e4)))), n, where


def on_edges(mask, grad, strong):
    """How strong the edges of the image are at the borders of the mask, next to the strong ones of this image: (score, where they are weak)."""
    b = checks._border(mask)
    if not b.any(): return 0.0, np.zeros(mask.shape, np.float32)
    return float(grad[b].mean() / strong), np.where(b, 1 - np.clip(grad / strong, 0, 1), 0).astype(np.float32)


def stretches(mask, weak):
    """Ours, only for the map: where a whole stretch of border is weak. Single weak pixels are noise, and each would become a place to ask about."""
    b, size = checks._border(mask), 15 if mask.ndim == 2 else 7
    share = ndi.uniform_filter(weak, size) / np.maximum(ndi.uniform_filter(b.astype(np.float32), size), 1e-6)
    return np.where(ndi.binary_dilation(b, iterations=2) & (mask > 0), np.clip(share, 0, 1), 0)  # on the marked side, or each place would come twice


def any_object(image, masks, spacing=None):
    down = 1
    while image.size / down ** image.ndim > LARGE[image.ndim]: down += 1
    image, ms = smaller(np.asarray(image, np.float32), masks, down); n, shape = len(ms), masks[0].shape
    classes = sorted(set().union(*(np.unique(m).tolist() for m in ms)) - {0}) or [1]
    if n > 2:
        if len(classes) == 1 and n >= MANY:
            found, _ = volumes.by_vote(ms, MANY)
        else:
            found = []
            for i, m in enumerate(ms):
                v = float(np.median([overlap(m, o, classes) for j, o in enumerate(ms) if j != i]))
                found.append(dict(rank=v, map=volumes.apart(ms, i), others=(v, f"It overlaps {100 * v:.0f}% with the other {n - 1} masks.")))
        return {"masks": [one_mask(f["rank"], None, back(f.pop("map"), down, shape), others=f["others"]) for f in found], **person(ms), "why": f"The masks are only compared with each other. {PERSON}"}
    s = np.asarray((1,) * image.ndim if spacing is None else spacing, float); grad = ndi.gaussian_gradient_magnitude(between(image), 1.5 / (s / s.min())); strong = np.percentile(grad, 90) + 1e-9
    out = []
    for i, m in enumerate(ms):
        whole, pieces, where = loose_pieces(m, classes); edge, weak = on_edges(m, grad, strong); clear = edge / (1 + edge); other = None
        if n == 2:
            alike = float((m == ms[1 - i]).mean())
            other = alike, f"{100 * alike:.1f}% of its pixels are the same as in the other mask. This does not say which of the two is right."
        out.append(one_mask((whole + clear) / 2, None, back(np.maximum(where, stretches(m, weak)), down, shape), others=other,
                            fit=(clear, f"At the mask's borders, the edges in the image are {edge:.1f} times as strong as its other strong edges." if edge else checks.NO_BORDER),
                            shape=(whole, f"The mask has {pieces or 'no'} small loose piece{'s' * (pieces != 1)}.")))
    return {"masks": out, **person(ms), "why": f"{person(ms)['why']} {PERSON}"}
