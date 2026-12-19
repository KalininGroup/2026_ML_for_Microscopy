"""Judge v7, the judge of the tool. No neural network, and nothing is trained. How good it is: card.json.

    lamella.py   flat images of lamellae
    volumes.py   vesicles and placenta
    general.py   any other object. A person decides about every image
    checks.py    the single checks that v5 does not have: one number, or one map, for one mask

We also tried small networks that draw a mask of their own to compare with. They helped with one or two masks of a volume, and are left out: the tool
has to work on any computer, with nothing to download, and say why."""
import hashlib
import numpy as np
from ..v5 import CFG, MODES, N, NEVER_ACCEPT, ONE_PIECE, undecided  # the limits have not changed since


def unit(x):
    return float(min(max(float(x), 0.0), 1.0))


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return float(2 * int((a & b).sum()) / s) if s else 1.0


def smaller(image, masks, down):
    """Image and masks, down times as small. The image is averaged, and of the masks every second (third, ...) pixel is taken."""
    if down == 1 or min(image.shape) < down:
        return image, [np.ascontiguousarray(m) for m in masks]
    whole = tuple(slice(0, n // down * down) for n in image.shape)
    a = image[whole]
    a = a.reshape(sum(([n // down, down] for n in a.shape), [])).mean(tuple(range(1, 2 * a.ndim, 2)))
    return a, [np.ascontiguousarray(m[tuple(slice(s.start, s.stop, down) for s in whole)]) for m in masks]


def between(a, low=1, high=99):
    """Grey values as 0 to 1, between the darkest and the brightest percent of the image."""
    lo, hi = np.percentile(a, [low, high])
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)


def back(mp, down, shape):
    """A map at the size of the image again. In 2 bytes a pixel, as ten of them for a big volume would fill a laptop otherwise."""
    mp = np.clip(np.nan_to_num(mp), 0, 1).astype(np.float16)
    for ax in range(mp.ndim if down > 1 and mp.shape != shape else 0):
        mp = np.repeat(mp, down, ax)
    full = np.zeros(shape, np.float16); s = tuple(slice(0, min(a, b)) for a, b in zip(full.shape, mp.shape)); full[s] = mp[s]
    return full


def one_mask(rank, quality, map, fit=None, shape=None, others=None):
    said = lambda p: p and {"score": unit(p[0]), "reason": p[1]}
    return {"rank_score": unit(rank), "quality": quality, "map": map, "pillars": {"image_fit": said(fit), "physics": said(shape), "disagreement": said(others)}}


def squash(values):
    """The average of some values around 0, as a score from 0 to 1."""
    return float(1 / (1 + np.exp(-np.mean(values))))


def person(masks):
    """The verdict and the reason where nobody has limits for one or two masks."""
    return {"verdict": dict.fromkeys(MODES, "review"), "why": "There is only one mask, so there is nothing to compare it with." if len(masks) == 1 else "There are only two masks. Where they differ, the tool cannot be sure which one is right."}


from . import lamella, volumes, general  # noqa: E402  they use what is above


def careful(out, object):
    if object in NEVER_ACCEPT and "accept" in out["verdict"].values():
        out.update(verdict=dict.fromkeys(MODES, "review"), why=out["why"] + " But for this kind of image that has not proved safe, so the tool asks you.")
    return out


def key(mask, object):
    """The same for two masks that mark the same, also if one file says 1 and the other 255."""
    data = np.packbits(mask > 0) if object in ("vesicle", "placenta") else np.ascontiguousarray(mask)
    return hashlib.sha1(str(mask.shape).encode() + data.tobytes()).hexdigest()


def judge(image, masks, object, spacing=None):
    """Copies of a mask are judged once, or they would vote for each other. They share the result."""
    bites = object not in CFG and general.bites(masks)
    if bites:
        object = "placenta"
    keys = [key(m, object) for m in masks]; first = {k: i for i, k in reversed([*enumerate(keys)])}
    some = sorted(first, key=None if object == "placenta" else first.get)  # tissue in an order of its own, so that equal scores do not depend on which file came first
    out = one_each(image, [masks[first[k]] for k in some], object, spacing); n = len(masks) - len(some)
    out["masks"] = [dict(out["masks"][some.index(k)]) for k in keys]
    if n:
        out["why"] += f" {n} of the {len(masks)} masks {'is a copy of another one and counts' if n == 1 else 'are copies of another one and count'} once."
    return general.as_tissue(out) if bites else out


def one_each(image, masks, object, spacing):
    if object not in CFG:
        return general.any_object(image, masks, spacing)
    bits16, image = image.dtype == np.uint16 or image.max(initial=0) > 255, np.asarray(image, np.float32)
    if object == "lamella":
        if image.ndim == 3 and image.shape[-1] in (3, 4):
            image = image[..., :3].mean(-1)
        return lamella.several(image, masks, bits16) if len(masks) > 2 else lamella.few(image, masks)
    masks = [(m > 0).astype(np.uint8) for m in masks]
    return careful(volumes.several(image, masks, object), object) if len(masks) > 2 else undecided(masks)


def cuts(object, masks):
    """The limits on the score, for the page to draw. Only lamella with three or more masks has them: for volumes the limit is on the overlap."""
    L = N["lamella"]
    return {m: (L["accept_from"][m], L["reject_below"]) for m in MODES} if object == "lamella" and masks > 2 else None


judge.placeholder, judge.cuts = False, cuts
