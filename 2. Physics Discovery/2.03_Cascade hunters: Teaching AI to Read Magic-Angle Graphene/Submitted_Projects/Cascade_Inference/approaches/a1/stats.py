"""Training-only scoring. Validate physical hit indicators against the pinned scorer."""
import numpy as np
from cascade_hunters.score import score

from .method import FIELDS, triple


def flags(estimate, truth):
    error = np.abs(np.asarray(estimate) - truth)
    return error <= np.array([.02 + 1e-12, 1. + 1e-12, 0.])


def metrics(pred, truth):
    answer = score(dict(enumerate(pred)), dict(enumerate(truth)))
    delta = np.abs(np.array(list(map(triple, pred))) - list(map(triple, truth)))
    passed = flags(delta, 0)
    near, exact = passed.all(axis=1), (delta == 0).all(axis=1)
    levels = np.array([t["level"] for t in truth])
    for level in set(levels):
        subset = levels == level
        row = answer[level]
        assert row["n"] == subset.sum() and not row["missing"]
        assert row["near"] == near[subset].mean() and row["exact"] == exact[subset].mean()
        row.update(near_n=int(near[subset].sum()), exact_n=int(exact[subset].sum()))
    confusion = dict(zip(FIELDS, (~passed).sum(axis=0).tolist()))
    return answer, dict(near=near, exact=exact), confusion


def transitions(base, test):
    return {k: dict(rescue=int((~base[k] & test[k]).sum()),
                    loss=int((base[k] & ~test[k]).sum())) for k in ("near", "exact")}


def describe(values):
    x = np.asarray(values)
    return dict(mean=float(x.mean()), median=float(np.median(x)),
                min=float(x.min()), max=float(x.max()))
