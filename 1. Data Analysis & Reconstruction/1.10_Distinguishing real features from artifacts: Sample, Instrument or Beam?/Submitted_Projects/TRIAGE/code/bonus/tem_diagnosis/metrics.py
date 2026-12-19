"""Scoring identical to score_origin.py, plus the usual per-class metrics and resampling tools."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ORIGINS = ("sample", "instrument", "beam")
CONTESTED = ("gr", "bio")


def macro_f1(t, p):
    f = []
    for o in ORIGINS:
        tp = np.sum((t == o) & (p == o)); fp = np.sum((t != o) & (p == o)); fn = np.sum((t == o) & (p != o))
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return 100 * np.mean(f)


def challenge_score(truth, pred, specimen):
    t, p, s = np.asarray(truth), np.asarray(pred), np.asarray(specimen)
    a = macro_f1(t, p)
    m = np.isin(s, CONTESTED)
    b = macro_f1(t[m], p[m])
    return {"all": a, "contested": b, "final": (a + b) / 2, "accuracy": 100 * np.mean(t == p)}


def per_class(truth, pred) -> pd.DataFrame:
    pr, rc, f1, n = precision_recall_fscore_support(truth, pred, labels=list(ORIGINS), zero_division=0)
    return pd.DataFrame({"precision": pr, "recall": rc, "f1": f1, "n": n}, index=list(ORIGINS))


def confusion(truth, pred) -> pd.DataFrame:
    return pd.DataFrame(confusion_matrix(truth, pred, labels=list(ORIGINS)),
                        index=[f"true {o}" for o in ORIGINS], columns=[f"pred {o}" for o in ORIGINS])


def bootstrap_ci(truth, pred, specimen, n=2000, seed=0):
    """Case-level bootstrap of the challenge score (final, all, contested)."""
    rng = np.random.default_rng(seed)
    t, p, s = map(np.asarray, (truth, pred, specimen))
    out = []
    for _ in range(n):
        i = rng.integers(0, len(t), len(t))
        out.append([challenge_score(t[i], p[i], s[i])[k] for k in ("final", "all", "contested")])
    q = np.percentile(np.array(out), [2.5, 97.5], axis=0)
    return {k: (q[0, j], q[1, j]) for j, k in enumerate(("final", "all", "contested"))}


def permutation_p(truth, pred, specimen, n=5000, seed=0):
    """How often do shuffled labels score as well as the real ones, for these fixed predictions?
    Labels are shuffled within specimen so the specimen/class structure is kept."""
    rng = np.random.default_rng(seed)
    t, p, s = map(np.asarray, (truth, pred, specimen))
    obs = challenge_score(t, p, s)["final"]
    null = []
    for _ in range(n):
        tt = t.copy()
        for sp in np.unique(s):
            m = s == sp
            tt[m] = rng.permutation(tt[m])
        null.append(challenge_score(tt, p, s)["final"])
    null = np.array(null)
    return obs, float((np.sum(null >= obs) + 1) / (n + 1)), null
