"""The judge for an object nobody described.

Three or more masks: ordered by how far each agrees with the others. One or two: by loose pieces, and by whether the borders lie on edges in
the image. No limit was ever set for such an object, so a person decides about every image."""
import numpy as np
import scipy.ndimage as ndi
from . import checks

LARGE = {2: 4e6, 3: 40e6}  # an image with more pixels is made smaller first
PERSON = "The tool knows no limits for this kind of object, so a person always decides."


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


def any_object(image, masks, spacing, one_mask, back):
    """one_mask, back: the helpers of the judge beside this file."""
    down = 1
    while image.size / down ** image.ndim > LARGE[image.ndim]: down += 1
    ms = [m[(slice(None, None, down),) * m.ndim] for m in masks]; n = len(ms)
    classes = sorted(set().union(*(np.unique(m).tolist() for m in ms)) - {0}) or [1]
    full = lambda mp: back(mp, down, image.shape)
    if n >= 3:
        out = []
        for i, m in enumerate(ms):
            others = ms[:i] + ms[i + 1:]; v = float(np.median([overlap(m, o, classes) for o in others]))
            apart = np.zeros(m.shape, np.float32)
            for o in others: apart += o != m
            out.append(one_mask(v, None, full(apart / len(others)), others=(v, f"It overlaps by {v:.2f} with the other {n - 1} masks, where 1 is a perfect match. This is the middle one of the {n - 1} overlaps.")))
        return out, f"The masks are only compared with each other. {PERSON}"
    img = np.asarray(image, np.float32)
    if down > 1:
        img = img[tuple(slice(0, s // down * down) for s in img.shape)]; img = img.reshape(sum(([s // down, down] for s in img.shape), [])).mean(tuple(range(1, 2 * img.ndim, 2)))
        ms = [m[tuple(map(slice, img.shape))] for m in ms]
    s = np.asarray(spacing or (1,) * img.ndim, float); grad = ndi.gaussian_gradient_magnitude(img, 1.5 / (s / s.min())); strong = np.percentile(grad, 90) + 1e-9
    out = []
    for m in ms:
        whole, pieces, where = loose_pieces(m, classes); edge, weak = on_edges(m, grad, strong)
        out.append(one_mask((whole + min(edge, 1)) / 2, None, full(np.maximum(where, stretches(m, weak))),
                            fit=(edge, f"At the mask's borders, the edges in the image are {edge:.1f} times as strong as its other strong edges."),
                            shape=(whole, f"The mask has {pieces or 'no'} small loose piece{'s' * (pieces != 1)}.")))
    return out, ("There is only one mask, so there is nothing to compare it with. " if n == 1 else "There are only two masks, too few to say which one is right. ") + PERSON
