"""Full-pilot comparison. Choose a single subset of columns per scan and budget."""

import numpy as np

from .metrics import errors as score
from .metrics import passed


def sapod(z, a, r):
    mean = z.mean(0, dtype=float)
    centered = z - mean
    u, s, vt = np.linalg.svd(centered[:, a], full_matrices=False)
    r = min(r, int((s > s[0] * 1e-12).sum()))
    matrix = (vt[:r].T / s[:r]) @ (u[:, :r].T @ centered)
    return matrix.astype("f"), (mean - mean[a] @ matrix).astype("f")


def apply(x, matrix, offset, a):
    y = x @ matrix + offset
    y[:, a] = x
    return y


def rank(k):
    return min(k, 64 if k == 75 else 32)


def protected(Y):
    n = Y.shape[1]
    h = n // 2
    lists = []
    for loc in (Y.argmax(1), h + Y[:, h:].argmin(1)):
        count = np.bincount(loc, minlength=n)
        order = np.argsort(-count, kind="stable")
        top = order[: 1 + np.searchsorted(count[order].cumsum(), 0.99 * len(Y))]
        lists.append([(int(j), int(count[j])) for j in top])
    # Ensure both features have a representative before prioritizing by frequency.
    pairs = [r[0] for r in lists] + sorted(
        lists[0][1:] + lists[1][1:], key=lambda p: -p[1]
    )
    return list(dict.fromkeys(j for j, _ in pairs))


def design(Y, k):
    p = protected(Y)
    C = np.cov(Y.T)
    candidates = {}
    for name, b in [
        ("variance", 0),
        ("third", max(2, k // 3)),
        ("half", max(2, k // 2)),
        ("two_thirds", max(2, 2 * k // 3)),
        ("full", len(p)),
    ]:
        if b > k:
            continue
        a = p[:b].copy()
        R = C.copy()

        def observe(j, R=R):
            if R[j, j] <= 1e-14:
                return
            R[:] -= np.outer(R[:, j], R[j]) / R[j, j]

        for j in a:
            observe(j)
        while len(a) < k:
            gain = (R * R).sum(0) / np.maximum(np.diag(R), 1e-12)
            gain[a] = -np.inf
            u = int(np.argmax(gain))
            a.append(u)
            observe(u)
        candidates[name] = np.sort(a)
    return candidates


def select(Y, k):
    """Tune the number of protected extrema on four folds of the pilot rows."""
    if len(Y) % 2 or len(Y) < 16 or not 2 <= k < Y.shape[1] or not np.isfinite(Y).all():
        raise ValueError(
            "Use an even number of finite pilots (at least 16) and 2 <= k < width"
        )
    cand = design(Y, k)
    # Choose the cap on pilots only. Keep matching rows from both directions in one fold.
    valid = {j: [0, 0.0] for j in cand}
    for test in np.array_split(np.arange(len(Y) // 2), 4):
        m = np.zeros(len(Y), bool)
        m[test] = True
        m[test + len(Y) // 2] = True
        t, v = Y[~m], Y[m]
        options = design(t, k)
        for j in cand:
            if j not in options:
                valid[j][0] += len(v)
                continue
            a = options[j]
            q = apply(v[:, a], *sapod(t, a, rank(k)), a)
            e = score(v, q)
            valid[j][0] += int((~passed(e)).sum())
            valid[j][1] += float(e[:, 0].sum())
    # Always retain physics anchors. Variance-only remains an independent control.
    best = min((j for j in cand if j != "variance"), key=lambda j: valid[j])
    cand["adaptive"] = cand[best]
    return {
        "choice": best,
        "validation": valid,
        "cols": {m: a.tolist() for m, a in cand.items()},
    }


def fit(train, a):
    return sapod(train, a, rank(len(a)))


def reconstruct(pilots, curves, k, adaptive=True, offset=0):
    """Offline evaluation. The predictor receives only the selected columns."""
    n = pilots.shape[1]
    if curves.shape[1] != n or not 2 <= k < n:
        raise ValueError("Invalid curve width or budget")
    if adaptive:
        cols = np.array(select(pilots, k)["cols"]["adaptive"])
    else:
        cols = (np.arange(k) * n // k + offset) % n
    return cols, apply(curves[:, cols], *fit(pilots, cols), cols)
