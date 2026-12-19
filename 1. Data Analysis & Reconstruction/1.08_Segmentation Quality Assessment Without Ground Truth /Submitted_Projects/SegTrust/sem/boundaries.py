"""Score boundary agreement and refine label probabilities using local image evidence."""

import json

import cv2
import joblib
import numpy as np

from sem.common import sha
from sem.expert_vote import matching
from sem.features import border, boundaries, normalize, relative
from sem.profiles import DEST, context, features

VIEWS = ["image", "real", "individual", "coarse", "shared"]


def boundary_features(image, m, q, rng=None):
    a, b, c = m
    disagree = (a != b) | (a != c)
    dist = boundaries(m)
    roi = disagree | (dist <= 4)
    idx = np.flatnonzero(roi)
    if rng is not None:
        idx = np.sort(rng.choice(idx, max(1, len(idx) // 22), replace=False))
    yy, xx = np.unravel_index(idx, image.shape)
    columns = []

    def add(*arrs):
        columns.extend(t[..., yy, xx] for t in arrs)

    for view in VIEWS + ["crack", "shift"]:
        add(q[view])
    add(dist, disagree)
    for k in range(5):
        votes = (m == k).sum(0).astype("float32")
        add(votes)
        for w in (5, 17):
            add(cv2.blur(votes, (w, w)))
        add(cv2.blur(q["shared"][k], (7, 7)), cv2.blur(q["image"][k], (7, 7)))
    for w in (3, 11, 41):
        add(cv2.blur(disagree.astype("float32"), (w, w)))
    x = normalize(image)
    for level in (x, cv2.GaussianBlur(x, (0, 0), 1.4)):
        add(level)
        mag = cv2.magnitude(
            cv2.Sobel(level, cv2.CV_32F, 1, 0), cv2.Sobel(level, cv2.CV_32F, 0, 1)
        )
        add(mag, mag / (cv2.dilate(mag, np.ones((7, 7), "uint8")) + 1e-4))
        for d in (1, 3, 6):
            up = level[np.maximum(0, yy - d), xx]
            down = level[np.minimum(1023, yy + d), xx]
            l = level[yy, np.maximum(0, xx - d)]
            r = level[yy, np.minimum(1535, xx + d)]
            columns.extend([up, down, l, r, abs(up - down), abs(l - r)])
    return idx, np.vstack(columns).T.astype("float32")


def support(image, masks, q, rng=None):
    # Sum of local support conditional on a label. No ordering, slots or generator identifiers.
    idx, x = boundary_features(image, masks, q, rng)
    yy, xx = np.unravel_index(idx, image.shape)

    def at(v):
        return v[yy, xx].astype("float32")

    def average(v, k):
        return cv2.blur(v, (k, k))

    def comp(u):
        _, lab, stats, _ = cv2.connectedComponentsWithStats(
            u.astype("uint8"), connectivity=8
        )
        stats[0] = 0
        s = stats[lab[yy, xx]]
        return s[:, 4], s[:, 4] / np.maximum(s[:, 2] * s[:, 3], 1)

    def dist(v):
        return cv2.distanceTransform((v == 0).astype("uint8"), cv2.DIST_L2, 3)

    img = cv2.GaussianBlur(normalize(image), (0, 0), 1.4)
    strength = cv2.magnitude(
        cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1)
    )
    relative = strength / (cv2.dilate(strength, np.ones((7, 7), "uint8")) + 1e-5)
    dis = (masks[0] != masks[1]) | (masks[0] != masks[2])
    extra = [*comp(dis), at(dist(dis))]
    labels = masks[:, yy, xx]
    per = []
    for j, a in enumerate(masks):
        b, c = [masks[k] for k in range(3) if k != j]
        edge = border(a).astype("float32")
        minor = ((a != b) & (a != c)).astype("float32")
        gap = (a != b).astype("float32") + (a != c)
        # Shape and local image fit of this supporting mask, including nearby disagreements.
        z = 255 - np.take_along_axis(q["individual"], a[None], axis=0)[0].astype(
            "float32"
        )
        here = labels[j]
        area = np.bincount(a.ravel(), minlength=5)[here]
        mean = (
            area
            + np.bincount(b.ravel(), minlength=5)[here]
            + np.bincount(c.ravel(), minlength=5)[here]
        ) / 3
        feats = [
            at(dist(edge)),
            at(dist(minor)),
            *comp(minor),
            area / (mean + 1),
            at(strength * edge),
        ]
        for size in (7, 31, 127):
            n = at(average(edge, size))
            feats.extend(
                [
                    at(average(minor, size)),
                    at(average(gap, size)),
                    at(average(z, size)),
                    n,
                    at(average(relative * edge, size)) / (n + 1.0e-5),
                ]
            )
        per.append(np.column_stack(feats).astype("float32"))
    per = np.stack(per)
    for k in range(5):
        present = labels == k
        # Sum in float64 so permutations do not change the features.
        avg = (per * present[..., None]).sum(0, dtype=np.float64) / np.maximum(
            1, present.sum(0)
        )[:, None]
        extra.extend(avg.astype("float32").T)
    return idx, np.column_stack([x, *extra]).astype("float32")


def apply_support(image, ms, q, model):
    idx, x = support(image, ms, q)
    out = np.stack([(ms[0] == k).astype("uint8") * 255 for k in range(5)])
    if len(idx):
        out.reshape(5, -1)[:, idx] = np.rint(model.predict_proba(x).T * 255).astype(
            "uint8"
        )
    return out


def additional(m, weights, idx):
    y, x = np.unravel_index(idx, m.shape[1:])
    data = []

    def add(per):
        # Marginalize candidate identity. Every row depends on label maps and SEM-derived likelihoods only.
        a = (weights.T @ np.stack(per).astype("float64")).astype("float32")
        data.extend(a)

    for k in range(5):
        binary = [(a == k).astype("float32") for a in m]
        add([a[y, x] for a in binary])
        for w in (5, 19, 73):
            add([cv2.blur(a, (w, w))[y, x] for a in binary])
        add([np.full(len(idx), np.mean(a)) for a in binary])
    unequal = (m[0] != m[1]) | (m[0] != m[2])
    minor = [
        ((m[j] != m[(j + 1) % 3]) & (m[j] != m[(j + 2) % 3])).astype("float32")
        for j in range(3)
    ]
    for w in (9, 55):
        add([cv2.blur(a, (w, w))[y, x] for a in minor])
    add([np.full(len(idx), a.sum() / max(1, int(unequal.sum()))) for a in minor])
    return np.stack(data, 1)


def apply(image, ms, q, weights, model):
    idx, x = support(image, ms, q)
    p = np.stack([(ms[0] == k).astype("uint8") * 255 for k in range(5)])
    if len(idx):
        x = np.column_stack([x, additional(ms, weights, idx)])
        p.reshape(5, -1)[:, idx] = np.rint(model.predict_proba(x).T * 255).astype(
            "uint8"
        )
    return p


def conditional(x):
    """Group evidence for the proposed class and its best competitor. Deduplicate identical proposals."""
    n = len(x)
    assert x.shape == (n, 296)
    votes = x[:, 34:59].reshape(n, 5, 5)
    count = votes[:, :, 0]
    assert np.all(count.sum(1) == 3)
    ids, label = np.nonzero(count)
    strength = count * 10 + votes[:, :, 1] * 2 + votes[:, :, 2]
    closest = strength[ids].copy()
    closest[np.arange(len(ids)), label] = -1
    other = closest.argmax(1)
    # Channel boundaries correspond to design(), support(), then additional().
    common = x[:, np.r_[25:27, 32:34, 59:107, 287:296]]
    cnn = x[:, :25].reshape(n, 5, 5).transpose(0, 2, 1)
    shift = x[:, 27:32, None]
    boundary = x[:, 107:212].reshape(n, 5, 21)
    source = x[:, 212:287].reshape(n, 5, 15)
    evidence = np.concatenate([cnn, shift, votes, boundary, source], axis=2)
    primary = evidence[ids, label]
    rival = evidence[ids, other]
    a = np.column_stack(
        [
            label,
            other,
            common[ids],
            primary,
            rival,
            primary[:, :11] - rival[:, :11],
            primary[:, -15:] - rival[:, -15:],
        ]
    )
    return ids, label, other, a.astype("float32"), count[ids, label]


def posterior(x, prior, clf):
    i, k, other, a, _ = conditional(x)
    prob = 1.0 - clf.predict_proba(a)[:, 1]
    y = np.zeros((len(x), 5), np.float32)
    y[i, k] = prob
    total = y.sum(1, keepdims=True)
    y /= np.maximum(1.0, total)
    # Allocate any residual probability to unproposed classes, including unanimous mistakes.
    unoffered = prior.astype("float32").copy()
    unoffered[i, k] = 0
    mass = unoffered.sum(1, keepdims=True)
    unoffered /= np.maximum(1.0, mass)
    absent = (mass[:, 0] == 0) & (total[:, 0] < 1.0)
    if absent.any():
        votes = x[:, 34:59].reshape(len(x), 5, 5)
        possible = votes[:, :, 0] == 0
        affinity = (votes[:, :, 2] + votes[:, :, 1] + 1e-5) * possible
        alternatives = affinity.argmax(1)
        unoffered[absent, alternatives[absent]] = 1.0
    y += np.maximum(1.0 - total, 0) * unoffered
    assert np.allclose(y.sum(1), 1.0, atol=1e-5)
    return np.rint(y * 255).astype("uint8")


def transform(image, m, q, w, p, clf):
    idx, x = support(image, m, q)
    if not len(idx):
        return p.copy()
    x = np.column_stack([x, additional(m, w, idx)])
    counts = x[:, 34:59].reshape(len(x), 5, 5)[:, :, 0]
    for k in range(5):
        np.testing.assert_array_equal(
            counts[:, k], (m.reshape(3, -1)[:, idx] == k).sum(0)
        )
    pred = p.copy()
    sub = p.reshape(5, -1)[:, idx].T
    pred.reshape(5, -1)[:, idx] = posterior(x, sub, clf).T
    return pred


def check_profile_model():
    sel = json.loads((DEST / "roles_fit.json").read_text())
    cfg = json.loads((DEST / "local_lock.json").read_text())
    qual = json.loads((DEST / "quality_lock.json").read_text())
    if not (
        cfg["advance"]
        and cfg["source"] == sha(DEST / "roles_fit.json")
        and cfg["model"] == sha(DEST / "weighted.joblib") == qual["model"]
        and sel["selected"]["3"] == "profiles"
        and sha(DEST / "roles.joblib") == sel["model"]
        and qual["overlap"] == qual["area"] == 0
    ):
        raise ValueError("Inconsistent boundary model or calibration")
    return cfg["validation"]["threshold"]


def assignment(image, ms, model):
    if len(ms) != 3:
        raise ValueError("Expected exactly three predictions")
    ctx = context(image)
    pooled = np.stack([features(m, ctx)[0] for m in ms])
    x = relative(pooled.astype(float)[None])[0]
    return matching(model[3][1].decision_function(x)[None])[0]


def localize(image, ms, q):
    t = check_profile_model()
    weights = assignment(image, ms, joblib.load(DEST / "roles.joblib"))
    p = apply(image, ms, q, weights, joblib.load(DEST / "weighted.joblib"))
    return p, t
