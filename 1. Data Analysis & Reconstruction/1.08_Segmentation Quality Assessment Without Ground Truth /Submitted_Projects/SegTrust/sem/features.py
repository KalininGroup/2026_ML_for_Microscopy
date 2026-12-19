"""Image statistics, shape descriptors and native-resolution boundary features."""

import cv2
import numpy as np

cv2.setNumThreads(1)


def normalize(x):
    low, hi = np.percentile(x[::3, ::3], [1, 99])
    return np.clip((x.astype(np.float32) - low) / max(hi - low, 1), 0, 1)


def context(img):
    x = normalize(img)
    sm = [x, cv2.GaussianBlur(x, (0, 0), 1.0), cv2.GaussianBlur(x, (0, 0), 3.0)]
    grads = [
        cv2.magnitude(cv2.Sobel(z, cv2.CV_32F, 1, 0), cv2.Sobel(z, cv2.CV_32F, 0, 1))
        for z in sm
    ]
    return sm, grads


def surface(mask):
    e = np.zeros_like(mask)
    e[1:] = mask[1:] != mask[:-1]
    e[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    return e


def describe(mask, ctx):
    sm, grads = ctx
    feats = {}

    def add(name, *v):
        for j, t in enumerate(v):
            feats[name + "_" + str(j)] = float(t)

    def summary(name, x):
        if not x.size:
            add(name, 0, 0, 0, 0, 0)
        else:
            add(name, x.mean(), x.std(), *np.percentile(x, [10, 50, 90]))

    hist = np.bincount(mask.ravel(), minlength=5)
    assert len(hist) == 5
    ys, xs = np.nonzero(surface(mask))
    if len(ys) > 16000:
        sub = np.linspace(0, len(ys) - 1, 16000).astype(int)
        ys, xs = ys[sub], xs[sub]
    for j, g in enumerate(grads):
        v = g[ys, xs]
        summary(f"edge{j}", v)
        for s in (3, 9):
            peaks = cv2.dilate(g, np.ones((s, s), "uint8"))[ys, xs]
            rel = v / (peaks + 1.0e-6)
            add(
                f"align{j}_{s}",
                rel.mean() if len(v) else 0,
                np.mean(rel > 0.9) if len(v) else 0,
            )
    for k in range(5):
        binary = (mask == k).astype(np.uint8)
        n, labels, stats, centers = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        area = stats[1:, 4]
        size = hist[k]
        add(
            f"morph{k}",
            size,
            n - 1,
            (area <= 8).sum(),
            (area <= 32).sum(),
            (area > 128).sum(),
            np.sum(area * (area < 100)),
            (area.max() / size if size else 0),
        )
        if size:
            idx = np.argmax(area) + 1
            add(f"box{k}", *stats[idx, :4], *centers[idx])
        else:
            add(f"box{k}", 0, 0, 0, 0, 0, 0)
        coarse = sm[0][::4, ::4][binary[::4, ::4] != 0]
        summary(f"gray{k}", coarse)
        conts, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        # Fixed cost cap for highly fragmented early checkpoints.
        main = sorted(conts, key=len, reverse=True)[:16]
        per = sum(cv2.arcLength(v, True) for v in main)
        corners = sum(len(v) for v in main)
        add(
            f"outline{k}",
            len(conts),
            per,
            corners,
            corners / (per + 1),
            per / (size**0.5 + 1),
            *[
                sum(len(cv2.approxPolyDP(v, eps, True)) for v in main) / (per + 1)
                for eps in (0.7, 2.0, 5.0)
            ],
        )
    # Local boundary evidence, measured independently along the two axes.
    for ax in [0, 1]:
        z = mask if ax == 0 else mask.T
        yy, xx = np.where(z[:-1] != z[1:])
        a, b = z[yy, xx], z[yy + 1, xx]
        code = np.minimum(a, b) * 5 + np.maximum(a, b)
        add(f"trans{ax}", len(yy), *np.bincount(code, minlength=25))
        if len(yy) > 18000:
            take = np.linspace(0, len(yy) - 1, 18000).astype(int)
            yy, xx, code = yy[take], xx[take], code[take]
        # Fractions of boundaries surviving displacement along the tangent.
        for dist in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]:
            u = np.minimum(xx + dist, z.shape[1] - 1)
            same = z[yy, u] != z[yy + 1, u]
            add(f"run{ax}_{dist}", same.mean() if len(same) else 0)
        for s, x in enumerate(sm[:2]):
            arr = x if ax == 0 else x.T

            def diff(offset):
                y = np.clip(yy + offset, 0, z.shape[0] - 2)
                return np.abs(arr[y + 1, xx] - arr[y, xx])

            here = diff(0)
            for delta in [1, 3, 7]:
                l, r = diff(-delta), diff(delta)
                add(
                    f"contrast{ax}_{s}_{delta}",
                    np.mean(here > np.maximum(l, r)) if len(here) else 0,
                    np.mean(here - 0.5 * (l + r)) if len(here) else 0,
                )
            for pair in (1, 2, 4, 7, 9, 12 + 1, 14):
                summary(f"interface{ax}_{s}_{pair}", here[code == pair])
    return feats


def confusion(a, b):
    return np.bincount((a * 5 + b).ravel(), minlength=25).reshape(5, 5)


def metrics(c):
    overlap = np.diag(c)[1:]
    den = (c.sum(0) + c.sum(1))[1:]
    valid = den > 0
    d = 2 * overlap / np.maximum(den, 1)
    j = overlap / np.maximum(den - overlap, 1)
    return np.array([d[valid].mean(), j[valid].mean(), d[1], j[1]])


def profile(mask, img, blurred):
    out = []

    def collect(a):
        # Row-wise means and standard deviation of local intensity/shape measurements.
        if not a.shape[1]:
            out.extend([0.0] * (2 * len(a)))
        else:
            out.extend(np.r_[a.mean(1), a.std(1)])

    for dim in (0, 1):
        m = mask if not dim else mask.T
        yy, xx = np.where(m[1:] != m[:-1])
        ok = (yy >= 12) & (xx >= 6) & (yy < m.shape[0] - 13) & (xx < m.shape[1] - 7)
        yy, xx = yy[ok], xx[ok]
        if len(yy) > 14000:
            ids = np.linspace(0, len(yy) - 1, 14000, dtype=int)
            yy, xx = yy[ids], xx[ids]
        top = m[yy, xx]
        bottom = m[yy + 1, xx]
        step = np.where(top < bottom, 1, -1)
        code = np.minimum(top, bottom) * 5 + np.maximum(top, bottom)
        at = yy + (step > 0)
        offsets = np.array([-10, -6, -4, -3, -2, -1, 0, 1, 2, 3, 5, 9])
        pos = at + offsets[:, None] * step
        profiles = []
        for im in (img, blurred):
            z = im if not dim else im.T
            vals = z[pos, xx]
            dx = np.diff(vals, axis=0)
            d1 = vals[6] - vals[5]
            d4 = vals[9] - vals[2]
            profiles.extend(
                [
                    vals,
                    dx,
                    abs(dx),
                    np.stack(
                        [
                            d4,
                            np.abs(d4),
                            d4 * d1,
                            (d4 * d1 > 0).astype(float),
                            np.abs(d1) / (np.max(np.abs(dx), axis=0) + 1.0e-4),
                            (np.argmax(np.abs(dx), axis=0) == 5).astype(float),
                        ]
                    ),
                ]
            )
        shape = []
        for gap in (1, 2, 3, 5):
            left = m[yy, xx - gap] != m[yy + 1, xx - gap]
            right = m[yy, xx + gap] != m[yy + 1, xx + gap]
            shape.extend([left & right, left | right])
        desc = np.vstack([*profiles, shape])
        for typ in (-1, 4, 2, 1, 7, 9, 14):
            keep = code == typ if typ != -1 else np.ones(len(code), dtype=bool)
            collect(desc[:, keep])
        # Compare direction and roughness of local contour changes.
        for k in (1, 2, 4):
            side = np.minimum(top, bottom) == k
            keep = side | (np.maximum(top, bottom) == k)
            h = m[yy[:, None], xx[:, None] + np.arange(-5, 6)] == k
            v = m[yy[:, None] + 1, xx[:, None] + np.arange(-5, 6)] == k
            changes = h != v
            sym = (changes[:, :5] == changes[:, 10:5:-1]).astype(np.float32)
            collect(
                np.stack(
                    [
                        h.sum(1),
                        v.sum(1),
                        changes.sum(1),
                        sym.mean(1),
                        (h[:, 1:] != h[:, :-1]).sum(1),
                        (v[:, 1:] != v[:, :-1]).sum(1),
                    ]
                )[:, keep]
            )
    return np.array(out, dtype=np.float32)


SOURCES = ("proofread", "model_1", "model_2", "model_3")


def relative(x):
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-10)


def flatten(x):
    return x.reshape(-1, x.shape[-1])


def peers(cm):
    n, k = cm.shape[:2]
    # Each row uses only the other candidates in this subset.
    return np.array(
        [[[metrics(c[j, l]) for l in range(k) if l != j] for j in range(k)] for c in cm]
    )


def trio_features(x, cm):
    peer = peers(cm)
    return flatten(
        np.concatenate(
            [x, relative(x), peer.mean(2), peer.min(2), peer.max(2)], axis=-1
        )
    )


def border(a):
    z = np.zeros_like(a)
    x = a[1:] != a[:-1]
    z[1:] |= x
    z[:-1] |= x
    x = a[:, 1:] != a[:, :-1]
    z[:, 1:] |= x
    z[:, :-1] |= x
    return z


def boundaries(ms):
    # Both sides of each label change along either axis, no exterior frame.
    e = np.zeros_like(ms[0], dtype="uint8")
    for a in ms:
        u = a[1:] != a[:-1]
        v = a[:, 1:] != a[:, :-1]
        e[1:] |= u
        e[:-1] |= u
        e[:, 1:] |= v
        e[:, :-1] |= v
    return cv2.distanceTransform(1 - e, cv2.DIST_C, 3)


def eligible(ms, q):
    near = cv2.dilate((ms == 3).any(0).astype("uint8"), np.ones((13, 13), np.uint8)) > 0
    fallback = (q["image"][3] >= 80) & (
        (q["individual"][3] >= 40) | (q["real"][3] >= 40)
    )
    return near, fallback


P = 24


def indices(m):
    diff = (m != m[:1]).any(0)
    edge = np.logical_or.reduce([border(a) != 0 for a in m])

    def take(where, n):
        pos = np.flatnonzero(where)
        if not len(pos):
            pos = np.flatnonzero(diff)
        if not len(pos):
            pos = np.flatnonzero(edge)
        if not len(pos):
            pos = np.arange(diff.size)
        return pos[np.linspace(0, len(pos) - 1, n).round().astype(int)]

    # Half natural disagreements, a third balanced by foreground class, one sixth unanimous edges.
    return np.concatenate(
        [
            take(diff, 192),
            *[take(diff & (m == k).any(0), 32) for k in range(1, 5)],
            take(~diff & edge, 64),
        ]
    )


def fields(img):
    x = normalize(img)
    a = [255 * x]
    for sigma in (1.25, 6.0):
        mean = cv2.GaussianBlur(x, (0, 0), sigma)
        var = cv2.GaussianBlur(x * x, (0, 0), sigma) - mean * mean
        a.append(127.5 + 50 * (x - mean) / np.sqrt(np.maximum(0, var) + 0.0004))
    return np.stack([np.rint(v).clip(0, 255).astype(np.uint8) for v in a])


def windows(a, ids):
    y, x = np.unravel_index(ids, a.shape[-2:])
    offset = np.arange(P) - P // 2
    return np.ascontiguousarray(
        a[
            :,
            (y[:, None, None] + offset[None, :, None]).clip(0, 1023),
            (x[:, None, None] + offset[None, None, :]).clip(0, 1535),
        ].transpose(1, 0, 2, 3)
    )


def extract(img, m):
    assert m.shape[0] in (3, 4) and m.shape[1:] == img.shape == (1024, 1536)
    idx = indices(m)
    patches = windows(np.concatenate([fields(img), m]), idx)
    return patches, idx
