"""Vesicles and placenta: volumes with one thing in them.

Vesicles, six or more masks: each is compared with a vote of the others, in which a mask that is often right counts for more (the method is
called STAPLE). With three to five there is too little to learn that from, so it is the middle one of the overlaps with the others.
Placenta: each is compared with a vote of the others, in which masks that fit the image count for more. One third of the votes is enough, as these
masks rather leave tissue out than add some.
The first one is accepted if it agrees with the others at least as much as the good ones we have seen.
One or two masks: no order and no Accept (undecided in v5), as our checks could not tell a good mask from a bad one there."""
import numpy as np
from . import MODES, N, CFG, back, between, checks, dice, one_mask, smaller, unit

ENOUGH = 6  # masks, from which a vote can learn how often each is right


def odds(a, b):
    """The chance of the first, from the logarithms of two weights."""
    m = np.maximum(a, b); a, b = np.exp(a - m), np.exp(b - m)
    return a / (a + b)


def vote(masks, rounds=30, quiet=2.0):
    """(the overlap of each mask with the vote of the others, the middle of its overlaps with each other mask, the map of mask i as a function).
    Pixels in which the masks say the same are counted together, so it takes a second and not minutes. The empty part of a volume is
    counted as at most quiet times the rest, or it alone would decide how good a mask is."""
    n = len(masks)
    if n <= 16:
        code = np.zeros(masks[0].shape, np.uint16)
        for j, m in enumerate(masks): code |= (m > 0).astype(np.uint16) << np.uint16(j)
        counts = np.bincount(code.ravel(), minlength=1 << n).astype(float)
        B = (np.arange(1 << n)[:, None] >> np.arange(n) & 1).astype(float)  # what each mask says in each of the patterns
    else:
        B, code, counts = np.unique(np.stack([(m > 0).ravel() for m in masks], 1).astype(np.uint8), axis=0, return_inverse=True, return_counts=True)
        B, code, counts = B.astype(float), code.reshape(masks[0].shape), counts.astype(float)
    size, pairs = (counts[:, None] * B).sum(0), np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            pairs[i, j] = pairs[j, i] = 2 * (counts * B[:, i] * B[:, j]).sum() / max(size[i] + size[j], 1e-9) if size[i] + size[j] > 0 else 1
    middle = [float(np.median([pairs[i, j] for j in range(n) if j != i])) for i in range(n)]
    there = counts > 0; c, b = counts[there], B[there]; votes = b.sum(1)
    if len(c) > 1 and votes.min() < n / 2:
        empty = votes == votes.min(); rest = c[~empty].sum()
        if rest > 0 and c[empty].sum() > quiet * rest: c[empty] *= quiet * rest / c[empty].sum()
    # p: how often each mask marks what is there. q: how often it leaves out what is not. share: how much there is
    p, q, total, share = np.full(n, .85), np.full(n, .85), c.sum(), float(np.clip((c[:, None] * b).sum() / (c.sum() * n + 1e-12), 1e-4, 1 - 1e-4))
    yes = lambda b: np.log(share) + (b * np.log(p) + (1 - b) * np.log(1 - p)).sum(1)
    no = lambda b: np.log(1 - share) + (b * np.log(1 - q) + (1 - b) * np.log(q)).sum(1)
    for _ in range(rounds):
        w = odds(yes(b), no(b)); on, off = (c * w).sum(), (c * (1 - w)).sum()
        share = float(np.clip(on / (total + 1e-12), 1e-4, 1 - 1e-4))
        p, q = (np.clip(((c * v)[:, None] * k).sum(0) / (s + 1) + 1e-4, .05, .9995) for v, k, s in ((w, b, on), (1 - w, 1 - b, off)))
    y, z, scores, says = yes(B), no(B), [], []
    for i in range(n):  # the same without mask i, so that no mask votes for itself
        k = B[:, i]; w = odds(y - (k * np.log(p[i]) + (1 - k) * np.log(1 - p[i])), z - (k * np.log(1 - q[i]) + (1 - k) * np.log(q[i])))
        both = size[i] + (counts * w).sum(); says.append(w.astype(np.float32)); scores.append(float(2 * (counts * k * w).sum() / max(both, 1e-9)) if both > 1e-9 else 1.0)
    return scores, middle, lambda i: np.abs(B[:, i].astype(np.float32) - says[i]).astype(np.float16)[code]


def apart(masks, i):
    """The share of the other masks that say something else, for each pixel."""
    out = np.zeros(masks[i].shape, np.float32)
    for j, o in enumerate(masks):
        if j != i: out += o != masks[i]
    return (out / (len(masks) - 1)).astype(np.float16)


def by_vote(masks, enough=ENOUGH):
    """The entries of some masks of one thing, compared with each other only. Also the middle of the overlaps of each."""
    scores, middle, map = vote(masks); n, enough = len(masks), len(masks) >= enough
    says = (lambda i: f"It overlaps {100 * scores[i]:.0f}% with the vote of the other {n - 1} masks.") if enough else (
        lambda i: f"It overlaps {100 * middle[i]:.0f}% with the other {n - 1} masks.")
    rank = scores if enough else [.9995 * a + .0005 * float(np.mean([dice(m > 0, o > 0) for j, o in enumerate(masks) if j != i])) for i, (m, a) in enumerate(zip(masks, middle))]  # the average decides between equals
    return [dict(rank=rank[i], map=map(i) if enough else apart(masks, i), others=(rank[i], says(i))) for i in range(n)], middle


def by_image(image, masks, spacing):
    """The entries of some masks of tissue: how well each overlaps with a vote of the others, in which masks that fit the image count for more."""
    n = len(masks); ctx = checks.features(image, spacing); fits = [checks.fit_self(m, ctx, stride=2) for m in masks]; del ctx
    trust, out = np.clip([f["value"] for f in fits], 1e-3, None) ** 4, []
    for i, m in enumerate(masks):
        rest = [j for j in range(n) if j != i]
        p = sum(trust[j] * (masks[j] > 0).astype(np.float32) for j in rest) / max(float(sum(trust[j] for j in rest)), 1e-9); rank = dice(m > 0, p >= 1 / 3)
        out.append(dict(rank=rank, map=np.abs((m > 0).astype(np.float32) - p), fit=(fits[i]["value"], fits[i]["reason"]), others=(rank, f"It overlaps {100 * rank:.0f}% with the vote of the other {n - 1} masks.")))
    return out, [float(np.median([dice(m > 0, o > 0) for j, o in enumerate(masks) if j != i])) for i, m in enumerate(masks)]


def several(image, masks, object):
    cfg, V = CFG[object], N["volumes"][object]["several"]; down = cfg["down"] if object == "placenta" else 1
    if object == "placenta":
        img, ms = smaller(image, masks, down); found, agree = by_image(between(img), ms, cfg["spacing"])
    else:
        found, agree = by_vote(masks)
    out = [one_mask(f["rank"], unit(np.interp(a, V["x"], V["y"])), back(f.pop("map"), down, image.shape), fit=f.get("fit"), others=f["others"]) for f, a in zip(found, agree)]
    top = int(np.argmax([r["rank_score"] for r in out])); ok = agree[top] >= V["accept_floor"]
    d = next((d for d in (1, 2) if f"{100 * agree[top]:.{d}f}" != f"{100 * V['accept_floor']:.{d}f}"), 3)  # close to the limit they would look the same
    return {"masks": out, "verdict": dict.fromkeys(MODES, "accept" if ok else "review"),
            "why": f"The best mask overlaps {100 * agree[top]:.{d}f}% with a typical other one. " + (f"The tool accepts from {100 * V['accept_floor']:.{d}f}%." if ok else f"Below {100 * V['accept_floor']:.{d}f}% the tool asks you.")}
