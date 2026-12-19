"""Estimate Dice, IoU, class error rates and error direction from candidate features."""

import json
from itertools import permutations

import cv2
import joblib
import numpy as np

from sem.common import DST, LABELS, ROOT, TYPES, sha
from sem.features import boundaries, confusion, metrics, normalize, trio_features


def quality_features(m, q, X):
    cm = np.array([[confusion(a, b) for b in m] for a in m])
    base = trio_features(X[None], cm[None])
    features = [[] for _ in m]
    for key in ("image", "real", "individual", "shared"):
        z = q[key].argmax(0).astype("uint8")
        for j, candidate in enumerate(m):
            c = confusion(z, candidate)
            features[j].extend([*metrics(c), *c.ravel(), c.sum() - np.trace(c)])
            for k in range(5):
                a = c[k].sum()
                b = c[:, k].sum()
                features[j].extend(
                    [(a - c[k, k]) / max(a, 1), (b - c[k, k]) / max(b, 1)]
                )
    for j, a in enumerate(m):
        risk = 255 - np.take_along_axis(q["shared"], a[None], axis=0)[0]
        for k in range(5):
            v = risk[a == k]
            features[j].extend(
                [v.sum() / 255, *(int((v > t).sum()) for t in (32, 64, 128, 192, 224))]
            )
    return np.column_stack([base, np.array(features)])


def estimates(bundle, X, areas):
    metrics_hat = bundle["quality"].predict(X)
    classes = [reg.predict(X) for reg in bundle["classes"]]
    results = []
    for j, area in enumerate(areas):
        class_out = []
        for k, name in enumerate(LABELS):
            v = classes[k][j]
            votes = v[3:].copy()
            if area[k] == 0:
                votes[[1, 3, 4]] = 0
            else:
                votes[0] = 0
            class_out.append(
                dict(
                    region=name,
                    type=TYPES[votes.argmax()],
                    presence=v[2],
                    missed_if_present=100.0
                    if not area[k]
                    else 100 * min(1.0, v[0] / max(1.0e-9, v[2])),
                    extra=100 * v[1] if area[k] else None,
                )
            )
        results.append(
            (
                dict(
                    zip(["dice", "iou", "lamella_dice", "lamella_iou"], metrics_hat[j])
                ),
                class_out,
            )
        )
    return results


def describe(image, m, q):
    same = (m[0] == m[1]) & (m[1] == m[2])
    roi = (~same) | (boundaries(m) <= 4)
    a = m[:, roi]
    height, width = image.shape
    img = normalize(image)
    grad = cv2.GaussianBlur(img, (0, 0), 1.25)
    mag = cv2.magnitude(
        cv2.Sobel(grad, cv2.CV_32F, 1, 0), cv2.Sobel(grad, cv2.CV_32F, 0, 1)
    )
    evidence = np.stack(
        [
            img[roi],
            grad[roi],
            mag[roi],
            (mag / (cv2.dilate(mag, np.ones((7, 7), "uint8")) + 1e-5))[roi],
        ]
    )
    qq = np.stack(
        [q[name][:, roi] for name in ["image", "individual", "real", "shared"]]
    ).astype("float32")
    qq /= np.maximum(qq.sum(1, keepdims=True), 1)
    area = np.stack([np.bincount(b.ravel(), minlength=5) for b in m])
    # Class-specific comparisons always present the two peers as an unordered pair.
    mat = []
    for k in range(5):
        binary = a == k
        votes = binary.sum(0)
        avg_vote = votes / 3
        total = (votes > 0) & (votes < 3)
        dis = total.sum()
        per = []
        for j, b in enumerate(binary):
            count = area[j, k]
            others = [h for h in range(3) if h != j]
            rare = (votes == 1) & b
            missing = (votes == 2) & ~b
            x = [float(k == v) for v in range(5)]
            x.extend(
                [
                    count,
                    count == 0,
                    count - area[:, k].mean(),
                    np.ptp(area[:, k]),
                    dis,
                    (count - area[:, k].mean()) / (dis + 1),
                    dis / (count + 1),
                    np.mean(area[:, k] > 0),
                ]
            )

            def balance(fn, fp):
                mass = fn + fp
                return [
                    fn,
                    fp,
                    mass,
                    fn / (mass + 1),
                    (fn - fp) / (mass + 1),
                    fn / (count + 1),
                    fp / (count + 1),
                    mass / (count + 1),
                ]

            peer = []
            for h in others:
                u = binary[h]
                peer.append(balance((u & ~b).sum(), (~u & b).sum()))
            x.extend(np.min(peer, axis=0))
            x.extend(np.max(peer, axis=0))
            x.extend(balance(missing.sum(), rare.sum()))
            x.extend(balance(avg_vote[~b].sum(), (1 - avg_vote[b]).sum()))
            for mask in [missing, rare, ~b & (votes > 0), b & (votes < 3)]:
                z = evidence[:, mask]
                x.extend(z.mean(1) if z.shape[1] else np.zeros(4))
                x.extend(z.std(1) if z.shape[1] else np.zeros(4))
            # Neighboring label determines the interface. Retain direction of every transition.
            for k2 in range(5):
                x.extend(
                    [((a[j] == k2) & missing).sum(), ((a == k2).any(0) & rare).sum()]
                )
            for prob in qq[:, k, :]:
                x.extend(balance(prob[~b].sum(), (1 - prob[b]).sum()))
                x.extend(balance((prob[~b] > 0.5).sum(), (prob[b] < 0.5).sum()))
                x.extend(balance(prob[~b & total].sum(), (1 - prob[b & total]).sum()))
            per.append(x)
        t = np.array(per, float)
        mat.append(np.column_stack([t, (t - t.mean(0)) / (t.std(0) + 1e-5)]))
    return np.stack(mat, axis=1).astype("float32")


def interactions(x):
    return np.concatenate(
        [x.mean(axis=2), x.max(axis=2), x.min(axis=2), x.reshape(len(x), 3, -1)],
        axis=-1,
    )


def pairs(x):
    comparisons = list(permutations(range(3), 2))
    left = x[:, [i for i, j in comparisons]]
    right = x[:, [j for i, j in comparisons]]
    return np.concatenate([left - right, left, right], -1).reshape(len(x) * 6, -1)


def rank(model, x):
    score = model.predict_proba(pairs(interactions(x)))[:, 1].reshape(len(x), 6)
    out = np.zeros((len(x), 3))
    for pos, (i, j) in enumerate(permutations(range(3), 2)):
        out[:, i] += score[:, pos]
        out[:, j] -= score[:, pos]
    return out


def forward(bundle, x):
    n = len(x)
    a = x.reshape(n * 15, -1)
    votes = np.zeros((len(a), 5))
    t = bundle["direction"]
    votes[:, t.classes_] = t.predict_proba(a)
    absent = a[:, 5] == 0
    votes[absent[:, None] & np.isin(np.arange(5), [1, 3, 4])[None, :]] = 0
    votes[~absent, 0] = 0
    d = votes.argmax(1)
    z = bundle["skew"].predict(a)
    skewed = np.where(z > 1 / 3, 2, np.where(z < -1 / 3, 3, 4))
    skewed = np.where(absent | (d < 2), d, skewed)
    return dict(
        classifier=d.reshape(n, 3, 5),
        ratio=skewed.reshape(n, 3, 5),
        rank=rank(bundle["pairwise"], x),
    )


def vector(quality, classes):
    return np.array(
        [
            float(quality["dice"]),
            float(quality["iou"]),
            *[
                v
                for r in classes
                for v in (
                    float(r["missed_if_present"]),
                    float(r["extra"] or 0),
                    TYPES.index(r["type"]),
                )
            ],
        ]
    )


def expected_cms(ms, q, method):
    # Compute only nondeterministic entries at full precision. Every other pixel contributes one count.
    idx = q.max(axis=0) < 255
    if method == "hard":
        idx = np.zeros_like(idx)
    hard = q.argmax(axis=0).astype("uint8")
    p = q[:, idx].astype("float64") / 255
    if method == "sharp":
        p = p**2
    p = p / np.maximum(p.sum(0), 1.0e-12)
    result = []
    for a in ms:
        c = (
            np.bincount((5 * hard[~idx] + a[~idx]), minlength=25)
            .reshape(5, 5)
            .astype(float)
        )
        for k in range(5):
            c[k] += np.bincount(a[idx], weights=p[k], minlength=5)
        result.append(c)
    return np.array(result)


def decode(c, present):
    # One common reference area across the three candidates, estimated from the spatial distribution.
    actual = c.sum(1)
    pred = np.rint(c.sum(0))
    overlap = np.diag(c)
    missed = np.maximum(0, actual - overlap)
    extra = np.maximum(0, pred - overlap)
    missed_pct = np.where(pred > 0, 100 * missed / np.maximum(actual, 1e-10), 100.0)
    extra_pct = 100 * extra / np.maximum(pred, 1)
    direction = np.where(missed > 2 * extra, 2, np.where(extra > 2 * missed, 3, 4))
    direction = np.where(missed + extra < 0.5, 1, direction)
    direction = np.where(pred == 0, np.where(present, 2, 0), direction)
    direction = np.where((pred > 0) & ~present, 3, direction)
    sums = actual + pred
    valid = (present | (pred > 0)) & (np.arange(5) > 0)
    dice = 2 * overlap / np.maximum(sums, 1e-10)
    iou = overlap / np.maximum(sums - overlap, 1e-10)
    return np.r_[
        np.mean(dice[valid]) if valid.any() else 0.0,
        np.mean(iou[valid]) if valid.any() else 0.0,
        np.column_stack((missed_pct, extra_pct, direction)).ravel(),
    ]


def posterior_estimates(ms, q, direct, presence):
    base = np.stack(direct)
    out = {"direct": base}
    for method in ["expected", "sharp", "hard"]:
        c = expected_cms(ms, q, method)
        assert np.allclose(c.sum(2), c.sum(2)[0]) and np.allclose(
            c.sum((1, 2)), ms[0].size
        )
        present = c[0].sum(1) >= 0.5
        present[3] = np.mean(presence) >= 0.5
        out[method] = np.stack([decode(cm, present) for cm in c])
    mix = 0.5 * base + 0.5 * out["expected"]
    mix[:, 4::3] = out["expected"][:, 4::3]
    out["blend"] = mix
    return out


def combine(fields, cfg):
    p = fields[cfg["area"]].copy()
    p[:, :2] = fields[cfg["overlap"]][:, :2]
    p[:, 4::3] = fields[cfg["types"]][:, 4::3]
    return p


def checks():
    counts = json.loads((DST / "counts_freeze.json").read_text())
    direction = json.loads((DST / "direction_freeze.json").read_text())
    if counts["quality"] != sha(ROOT / "quality.joblib") or counts["support"] != sha(
        ROOT / "support.joblib"
    ):
        raise ValueError("Quality model mismatch")
    if direction["model"] != sha(DST / "direction.joblib"):
        raise ValueError("Direction model mismatch")
    if (
        counts["overlap"] != direction["rank_method"]
        or counts["overlap"] != "blend"
        or direction["type_method"] != "classifier"
    ):
        raise ValueError("Unexpected validation selection")
    return counts, direction


def enhance(image, ms, variants, p, direct, cutoff):
    cfg, heads = checks()
    if cfg["cutoff"] != cutoff:
        raise ValueError("Incorrect cutoff for support")
    y = combine(
        posterior_estimates(
            ms,
            p,
            [vector(d, c) for d, c in direct],
            [c[3]["presence"] for _, c in direct],
        ),
        cfg,
    )
    features = describe(image, ms, variants)
    bundle = joblib.load(DST / "direction.joblib")
    types = forward(bundle, features[None])[heads["type_method"]][0]
    results = []
    for j, (d, cs) in enumerate(direct):
        new = []
        for k, row in enumerate(cs):
            miss, extra = y[j, 2 + 3 * k : 4 + 3 * k]
            new.append(
                {
                    **row,
                    "type": TYPES[int(types[j, k])],
                    "missed_if_present": float(miss),
                    "extra": float(extra) if row["extra"] is not None else None,
                }
            )
        results.append(({**d, "dice": float(y[j, 0]), "iou": float(y[j, 1])}, new))
    return results


def direction_features(x, w):
    # x is candidate x class x features. w is the soft assignment inferred from three masks.
    count = x[:, :, 5].astype("float64")
    disagreement = x[:, :, 9].astype("float64")
    signed = []
    for j in range(3):
        per = [np.broadcast_to(w[j], (5, 3))]
        for column in [5, 7, 29, 30, 31, 37, 38, 39, 40]:
            v = x[:, :, column]
            weighted = v.T @ w
            delta = weighted - v[j, :, None]
            d = 1 + disagreement[j, :, None]
            per.extend([delta, delta / d, weighted / d])
        per.append((count.T @ w - count[j, :, None]) / (np.sqrt(1 + count[j, :, None])))
        signed.append(np.concatenate(per, axis=1))
    return np.concatenate([x, np.stack(signed)], axis=2).astype("float32")


def run_model(net, x, w):
    a = direction_features(x, w).reshape(15, -1)
    votes = np.zeros((len(a), 5))
    votes[:, net.classes_] = net.predict_proba(a)
    zero = a[:, 5] == 0
    votes[zero[:, None] & np.isin(np.arange(5), [1, 3, 4])[None, :]] = 0
    votes[~zero, 0] = 0
    return votes.argmax(1).reshape(3, 5)
