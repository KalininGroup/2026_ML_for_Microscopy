"""Estimate foreground from mask containment, local consensus and image evidence."""
import numpy as np
from scipy import ndimage as nd

RULE = dict(
    local_weight=0.40,
    appearance_ceiling=0.48,
    anchor=0.75,
    separation_scale=2.5,
    half_window=1,
)


def expand(a, shape):
    m = np.unpackbits(a, axis=2, count=int(shape[2])).view(np.bool_)
    assert m.shape == tuple(shape)
    return m


def strengths(smooth, votes, n):
    # Estimate the contrast visible on this single input stack. No fitted corpus statistics.
    step = max(1, round((votes.size / 3e6) ** (1 / 3)))
    sl = (slice(None, None, step),) * 3
    c = votes[sl]
    a = smooth[sl]
    h = a[c >= RULE["anchor"] * n]
    l = a[c <= (1 - RULE["anchor"]) * n]
    if min(h.size, l.size) < 64:
        return dict(fg=0.0, bg=0.0, variance=1.0, appearance_weight=0.0)
    fg, bg = float(h.mean(dtype="float64")), float(l.mean(dtype="float64"))
    var = max(
        1e-14, (float(h.var(dtype="float64")) + float(l.var(dtype="float64"))) * 0.5
    )
    weight = RULE["appearance_ceiling"] * min(
        1.0, abs(fg - bg) / np.sqrt(var) / RULE["separation_scale"]
    )
    return dict(fg=fg, bg=bg, variance=var, appearance_weight=float(weight))


def fuse(smooth, votes, n, params):
    fg, bg, var, w = (params[k] for k in ("fg", "bg", "variance", "appearance_weight"))
    local = nd.uniform_filter(
        votes, size=2 * RULE["half_window"] + 1, mode="nearest", output=np.float32
    )
    out = np.empty_like(votes, dtype=bool)
    for i in range(0, len(votes), 16):
        sl = slice(i, i + 16)
        c = votes[sl].astype("float32")
        lm = RULE["local_weight"]
        v = ((1 - lm) * c + lm * local[sl]) / n
        image = 0.5 + 0.5 * np.tanh(
            (smooth[sl] - 0.5 * (fg + bg)) * (0.5 * (fg - bg) / var)
        )
        out[sl] = ((1.0 - w) * v + w * image) > 0.5
    return out


def grouped(counts, bits, kind):
    # Count mask A foreground supported by no foreground in B. Deduplicate for inference only.
    sizes = bits.T @ counts
    diff = bits.T @ (counts[:, None] * (~bits))
    same = (diff == 0) & (diff.T == 0)
    unique = [i for i in range(len(sizes)) if not same[i, :i].any()]
    single = same.sum(1) == 1
    b = bits[:, unique]
    subset = ((diff == 0) & (sizes[:, None] < sizes[None, :]))[np.ix_(unique, unique)]
    if kind == "ct":
        paired = subset.any(0) | subset.any(1)
        ok = paired.sum() == 6 and len(unique) == 9 and single.sum() == 8
        lower = b[:, paired].any(1)
        upper = bits[:, single].any(1)
        base = lower | (b.sum(1) >= 2)
        return ok, lower, upper, base, b[:, ~paired].sum(1)
    inside = subset.sum(1) >= 2
    outside = subset.sum(0) >= 4
    other = ~(inside | outside)
    ok = (inside.sum(), outside.sum(), other.sum(), len(unique)) == (4, 2, 2, 8)
    lower = b[:, inside].any(1)
    upper = b[:, outside].all(1)
    mid = b[:, other].sum(1)
    return ok, lower, upper, lower | (upper & (mid >= 2)), mid


def shape_gate(d, intersection):
    sizes = np.diag(intersection)
    same = (intersection == sizes[:, None]) & (intersection == sizes[None, :])
    ids = np.array([j for j in range(len(sizes)) if not same[j, :j].any()])
    sub = ((intersection == sizes[:, None]) & (sizes[:, None] < sizes[None, :]))[
        np.ix_(ids, ids)
    ]
    inside = sub.sum(1) >= 2
    outside = sub.sum(0) >= 4
    paired = sub.any(1) | sub.any(0)
    if d == "cryo":
        ok = (
            len(ids) == len(sizes) == 8
            and inside.sum() == 4
            and outside.sum() == 2
            and not (inside & outside).any()
        )
    else:
        # Only consider the observed three disjoint proper-containment pairs
        # plus two other masks and one duplicated, unpaired mask.
        ok = (
            len(sizes) == 10
            and len(ids) == 9
            and sub.sum() == 3
            and paired.sum() == 6
            and not np.any(paired & (same[ids].sum(1) > 1))
        )
    return ok


def cryo(image, pat, x, lo, hi, base, mid):
    # All mask roles are determined by strict containment. Mid masks are the
    # two between the lower and upper groups when sorted by positive volume.
    ids = np.flatnonzero((~lo & hi)[pat])
    pos = pat.ravel()[ids]
    small = x[:, :4].any(1)
    large = x[:, 6:].all(1)
    if not (np.array_equal(small, lo) and np.array_equal(large, hi)):
        raise ValueError("Unfamiliar ordering of nested roles")
    a = x[:, 4:6]
    overlap = a.all(1) & hi & ~lo
    neither = ~a.any(1) & hi & ~lo

    # Exact 5 x 5 x 5 densities, zero padding including at image edges.
    def local(code):
        v = nd.uniform_filter(
            code[pat], size=5, mode="constant", cval=0, output="float32"
        )
        return np.rint(v.ravel()[ids] * 125) / 125

    ring = local(x[:, 7] & ~x[:, 6])
    balance = local(overlap) - local(neither)
    a0 = local(~a[:, 0] & lo)
    a1 = local(~a[:, 1] & lo)
    b0 = local(a[:, 0] & ~hi)
    b1 = local(a[:, 1] & ~hi)
    contrast = a0 + a1 - b0 - b1
    # Normalize using high and low vote regions of this stack only.
    sm = nd.uniform_filter(image, size=3, mode="nearest")
    stride = (slice(None, None, 3),) * 3
    v = x.mean(1)[pat[stride]]
    fg = sm[stride][v >= 0.75]
    bg = sm[stride][v <= 0.25]
    center = (np.median(fg) + np.median(bg)) / 2
    sign = 1 if np.median(fg) > np.median(bg) else -1
    scale = max(np.sqrt((fg.var() + bg.var()) / 2), 1.0e-6)
    intensity = (
        ((sm.ravel()[ids] - center) * sign / scale)
        .astype("float16")
        .astype("float32")
        .clip(-2, 2)
    )
    out = lo[pat]
    out.ravel()[ids] = (
        ring < 0.05 * mid[pos] + 0.02 * intensity + 0.2 * balance + 0.25 * contrast
    )
    return out


def ct(pat, lo, hi, base):
    # hi = union of masks present exactly once. base = core or >=2 distinct positives.
    # Among the 342 neighbors in a 7-cube, accept mean support of at least 60%.
    def support(code):
        a = code[pat]
        f = nd.uniform_filter(a, size=7, mode="nearest", output="float32")
        return (np.rint(f * 343) - a).astype(np.uint16)

    return lo[pat] | ((support(base) + support(hi)) >= 411)


def estimate(kind, image, packed, fallback):
    """Packed inputs sorted by size and content. Decode only one proposal at a time."""
    n = len(packed)
    if n != (8 if kind == "cryo" else 10):
        return fallback(), "base"
    codes = np.zeros(image.shape, np.uint8 if n <= 8 else np.uint16)
    for j, p in enumerate(packed):
        layer = expand(p, image.shape)
        np.bitwise_or(codes, 1 << j, where=layer, out=codes)
        del layer
    counts = sum(
        np.bincount(z.ravel(), minlength=1 << n) for z in np.array_split(codes, 16)
    )
    bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(bool)
    recognized = shape_gate(kind, bits.T @ (counts[:, None] * bits))
    ok, lo, hi, base, mid = grouped(counts, bits, kind)
    if not recognized or not ok:
        del codes
        return fallback(), "base"
    if kind == "cryo":
        if not (
            np.array_equal(bits[:, :4].any(1), lo)
            and np.array_equal(bits[:, 6:].all(1), hi)
        ):
            return fallback(), "base"
        return cryo(image, codes, bits, lo, hi, base, mid), "mixed2"
    return ct(codes, lo, hi, base), "smooth_high"
