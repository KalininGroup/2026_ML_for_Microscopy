"""Four-mask vote from the assignment, pair comparison and source classifiers."""

from itertools import combinations, permutations

import cv2
import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sem.common import DST, ROOT
from sem.features import context as basic
from sem.features import describe, profile, relative
from sem.profiles import DEST
from sem.profiles import PAIR_SAMPLES as N
from sem.profiles import context, features, pairs


def fit_pair(x, ref):
    # Compare the expert with each of three peers, including both orders.
    pairs = np.stack([a[k] - a[j] for a, k in zip(x, ref) for j in range(4) if j != k])
    reg = LogisticRegression(C=0.01, fit_intercept=False, max_iter=400, random_state=17)
    reg.fit(np.vstack((pairs, -pairs)), np.repeat([1, 0], len(pairs)))
    return reg.coef_[0]


ORDERS = np.array(list(permutations(range(4))))

ASSIGN = np.eye(4)[ORDERS]


def probabilities(logits):
    score = np.einsum("nic,pic->np", logits, ASSIGN)
    return softmax(score, axis=1) @ ASSIGN[:, :, 0]


def fit_joint(x, y, C):
    # Each training image contributes once, with only valid assignments in the denominator.
    n, k, p = x.shape
    flat = x.reshape(-1, p)
    gold = np.eye(4)[y]

    def objective(w):
        z = (flat @ w.reshape(p, 4)).reshape(n, 4, 4)
        scores = np.einsum("nic,pic->np", z, ASSIGN)
        loss = logsumexp(scores, axis=1).sum() - (z * gold).sum() + 0.5 * (w @ w) / C
        avg = np.einsum("np,pic->nic", softmax(scores, axis=1), ASSIGN)
        grad = (flat.T @ (avg - gold).reshape(-1, 4)).ravel() + w / C
        return loss, grad

    res = minimize(
        objective,
        np.zeros(p * 4),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-9, "maxiter": 300},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x.reshape(p, 4)


def model(x, y, method):
    if method == "pair":
        return fit_pair(x, (y == 0).argmax(1))[:, None]
    if method.startswith("joint_"):
        return fit_joint(x, y, float(method[6:]))
    clf = LogisticRegression(
        C=0.01, fit_intercept=False, max_iter=500, random_state=17
    ).fit(x.reshape(-1, x.shape[-1]), y.ravel())
    return clf.coef_.T


METHODS = ["previous", "profiles", "complete", "local", "pooled", "constrained"]


def subset(data, index):
    return tuple(a[index] for a in data)


def groups(data):
    x, y, z = data
    x = relative(x.astype(float))
    y = relative(y.astype(float))
    return [x, y, np.concatenate([x, y], axis=-1)]


def fit(data, y):
    result = {}
    for n in (3, 4):
        sel = (
            np.where(y != 0)[1].reshape(-1, 3)
            if n == 3
            else np.tile(np.arange(4), (len(y), 1))
        )
        idx = np.arange(len(y))[:, None]
        sample = tuple(a[idx, sel] for a in data)
        target = y[idx, sel].ravel()
        result[n] = []
        for f in groups(sample):
            reg = LogisticRegression(C=0.01, max_iter=600, random_state=101)
            reg.fit(f.reshape(len(target), -1), target)
            result[n].append(reg)
    z = data[2][:, :, ::2]
    clf = ExtraTreesClassifier(
        n_estimators=72,
        min_samples_leaf=36,
        max_depth=18,
        max_features=0.11,
        random_state=194,
        n_jobs=3,
    )
    clf.fit(z.reshape(-1, z.shape[-1]), np.repeat(y.ravel(), z.shape[2]))
    clf.n_jobs = 1
    result["local"] = clf
    return result


def local_logits(model, samples):
    b, k, n, p = samples.shape
    # One distribution per boundary sample. Center before aggregation to remove shared case effects.
    probs = model["local"].predict_proba(samples.reshape(-1, p)).reshape(b, k, n, 4)
    a = np.log(np.maximum(probs, 0.006)).mean(2)
    a = a[:, :, 4 - k :]
    a = a - a.mean(1, keepdims=True)
    return a - a.mean(2, keepdims=True)


def matching(logits):
    k = logits.shape[1]
    perm = np.array(list(permutations(range(k))))
    onehot = np.eye(k)[perm]
    z = np.einsum("nij,pij->np", logits, onehot)
    return np.einsum("np,pij->nij", softmax(z, axis=1), onehot)


def infer(model, data):
    n, k = data[0].shape[:2]
    raw = [
        reg.decision_function(x.reshape(n * k, -1)).reshape(n, k, k)
        for reg, x in zip(model[k], groups(data))
    ]
    weak = local_logits(model, data[2])
    fused = (raw[0] + raw[1] + raw[2]) / 3 + 12 * weak
    scores = [*raw, 25 * weak, fused]
    if k == 4:
        return {key: softmax(v, axis=2) for key, v in zip(METHODS[:-1], scores)} | {
            "constrained": matching(fused)
        }
    return {key: matching(v) for key, v in zip(METHODS[:-1], scores)} | {
        "constrained": matching(fused / 2)
    }


PAIR = list(combinations(range(4), 2))


def summary(x):
    a, b = x[:, 0], x[:, 1]
    f = []
    for v in (slice(0, N // 2), slice(N // 2, None)):
        left, right = a[:, v], b[:, v]
        diff = left - right
        f.extend(
            [
                diff.mean(1),
                np.sign(diff).mean(1),
                left.std(1) - right.std(1),
                diff.mean(1) / (diff.std(1) + 0.1),
            ]
        )
    return np.concatenate(f, axis=1)


def train(x, y):
    summary_x = summary(x)
    linear = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.003, max_iter=500, fit_intercept=False, random_state=333
        ),
    )
    linear.fit(np.vstack([summary_x, -summary_x]), np.r_[y, 1 - y])
    a, b = x[:, 0], x[:, 1]
    features = np.concatenate([a, b, a - b], -1)
    leaf = ExtraTreesClassifier(
        n_estimators=68,
        max_features=0.055,
        min_samples_leaf=24,
        max_depth=18,
        n_jobs=3,
        random_state=155,
    )
    leaf.fit(features.reshape(-1, features.shape[-1]), np.repeat(y, N))
    leaf.n_jobs = 1
    return linear, leaf


def compare(x, model):
    linear, leaf = model
    u, v = x[:, 0], x[:, 1]

    def local(a, b):
        z = np.concatenate([a, b, a - b], -1)
        pr = leaf.predict_proba(z.reshape(-1, z.shape[-1]))[:, 1].reshape(len(a), N)
        return pr[:, : N // 2].mean(1) * 0.7 + pr[:, N // 2 :].mean(1) * 0.3

    return np.stack(
        [linear.decision_function(summary(x)), local(u, v) - local(v, u)], -1
    )


def totals(values, n):
    out = np.zeros((len(values), n, 2))
    for j, (a, b) in enumerate(combinations(range(n), 2)):
        out[:, a] += values[:, j]
        out[:, b] -= values[:, j]
    z = out / (out.std(1, keepdims=True) + 1.0e-6)
    return np.concatenate([z, z.mean(2, keepdims=True)], axis=2)


def fitted():
    return dict(
        pair=np.load(ROOT / "ranker.npy"),
        assignment=np.load(DST / "assignment.npy"),
        roles=joblib.load(DEST / "roles.joblib"),
        duel=joblib.load(DEST / "duel.joblib")[4],
    )


def vote(raw):
    # First-choice plurality, then reciprocal ranks. Residual ties use the original pairwise rank.
    ranks = 1 + (raw[:, :, :, None] < raw[:, :, None, :]).sum(3)
    return (ranks == 1).sum(1) + 0.1 * (1.0 / ranks).sum(1) + 0.0001 / ranks[:, 0]


def combine(model, old, profiles, points, patches):
    x = relative(old)
    pair = x @ model["pair"]
    assignment = probabilities(x @ model["assignment"])
    p = infer(model["roles"], (old, profiles, points))["constrained"][:, :, 0]
    z = compare(patches.reshape(-1, *patches.shape[2:]), model["duel"])
    duel = totals(z.reshape(len(x), 6, 2), 4)[:, :, 1]
    raw = np.stack([pair, assignment, p, duel], 1)
    return vote(raw), raw


def score_pixels(image, ms, model):
    c = basic(image)
    a = np.array([list(describe(m, c).values()) for m in ms])
    g = c[0][0]
    b = cv2.GaussianBlur(g, (0, 0), 1.5)
    p = np.stack([profile(m, g, b) for m in ms])
    signals = context(image)
    pooled, z = zip(*(features(m, signals) for m in ms))
    data = (np.concatenate([a, p], -1), np.stack(pooled), np.stack(z), pairs(image, ms))
    scores, _ = combine(model, *(v[None] for v in data))
    return scores[0]


def expected_files():
    return [
        ROOT / "ranker.npy",
        DST / "assignment.npy",
        DEST / "roles.joblib",
        DEST / "duel.joblib",
    ]
