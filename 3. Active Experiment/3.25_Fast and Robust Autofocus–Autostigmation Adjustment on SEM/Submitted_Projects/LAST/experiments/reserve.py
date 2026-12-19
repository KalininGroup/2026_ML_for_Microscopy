"""Verify-before-stopping on a frozen search path (Option E), evaluated exactly from saved ledgers.

The search is deterministic and does not know about the rule, so its path is identical up to the
moment it requests a scan with one scan left. Rule E1 intercepts that request: among the frames
already acquired, pick the setting a scorer ranks highest; return there (one paid scan) unless it
is the current setting, then stop. Rule E2 additionally applies the same check at a normal stop
when a scan remains. Scorers see only acquired frames (by their relative commanded setting)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

NB = [
    (-1, 0, 0),
    (1, 0, 0),
    (0, -1, 0),
    (0, 1, 0),
    (0, 0, -1),
    (0, 0, 1),
    (-2, 0, 0),
    (2, 0, 0),
    (0, -2, 0),
    (0, 2, 0),
    (0, 0, -2),
    (0, 0, 2),
]
TEN, LMIN = 16, 0


def frames_of(ev):
    """[(rel, charge)] for every returned frame, in order."""
    return [
        (tuple(e["acquired"]), e["charged"])
        for e in ev
        if e["kind"] in ("reset", "acquire")
    ]


def decision_point(row):
    """Return ('intercept', frames_before) | ('stop', frames) | ('fixed', None)."""
    cap, ev = row["cap"], row["events"]
    fr = []
    for e in ev:
        k = e["kind"]
        if k in ("acquire", "left_area") and e["charged"] - 1 == cap - 1:
            return "intercept", fr
        if k in ("reset", "acquire"):
            fr.append((tuple(e["acquired"]), e["charged"]))
        if k == "stop":
            return "stop", fr
        if k in ("left_area", "truncated"):
            return "fixed", None
    return "fixed", None


def context(A, feats, ch, q):
    """Recogniser input for candidate q given acquired set A (dict rel -> feature vector)."""
    F = np.stack([A[p] for p in A])
    f = A[q]
    ten = F[:, TEN]
    lm = F[:, LMIN]
    parts = [
        f[ch],
        f[ch] - F[:, ch].max(0),
        f[ch] - F[:, ch].mean(0),
        [
            np.mean(ten < f[TEN]),
            np.mean(lm < f[LMIN]),
            len(A),
            f[TEN] - ten.max(),
            f[LMIN] - lm.max(),
        ],
    ]
    nb = np.zeros((len(NB), 1 + len(ch)))
    for k, d in enumerate(NB):
        g = A.get((q[0] + d[0], q[1] + d[1], q[2] + d[2]))
        if g is not None:
            nb[k, 0] = 1
            nb[k, 1:] = g[ch] - f[ch]
    parts.append(nb.ravel())
    return np.concatenate([np.ravel(p) for p in parts])


def acquired_set(row, fr, table):
    s = row["start"]
    return {rel: table[tuple(a + b for a, b in zip(s, rel))] for rel, _ in fr}


def apply(row, table, score, variant="E1"):
    """Exact outcome of the rule on this logged episode. score(A) -> {q: float}, or a precomputed {id(row): {q: float}}."""
    kind, fr = decision_point(row)
    s, cap = row["start"], row["cap"]

    def hit(rel):
        return all(a + b == 0 for a, b in zip(s, rel, strict=True))

    if kind == "fixed" or (kind == "stop" and variant == "E1"):
        return row["success"], row["charges"], row["outcome"], "unchanged"
    A = acquired_set(row, fr, table)
    cur, charged = fr[-1][0], fr[-1][1]
    sc = score(A) if callable(score) else score[id(row)]
    best = max(A, key=lambda q: sc[q])
    if kind == "stop" and charged >= cap:
        return row["success"], row["charges"], row["outcome"], "no_budget"
    if best == cur:
        return hit(cur), charged, ("success" if hit(cur) else "wrong_stop"), "stay"
    return hit(best), charged + 1, ("success" if hit(best) else "wrong_stop"), "return"


def load_ledgers(folder, arm="history"):
    rows = []
    for f in sorted(Path(folder).glob("vol_*.jsonl.gz")):
        for line in gzip.open(f, "rt", encoding="utf-8"):
            r = json.loads(line)
            if r["arm"] == arm:
                r.pop("logical_path", None)
                rows.append(r)
    return rows


def training_rows(rows, tables, ch, mean, std):
    X, y, g = [], [], []
    for r in rows:
        kind, fr = decision_point(r)
        if kind == "fixed":
            fr = frames_of(r["events"])
        table = tables[r["volume"]]
        A = acquired_set(r, fr, table)
        for q in A:
            x = context(A, None, ch, q)
            X.append(x)
            y.append(all(a + b == 0 for a, b in zip(r["start"], q)))
            g.append(r["volume"])
    return np.array(X), np.array(y), np.array(g)


def batch_scores(rows, tables, model, ch):
    """Score every acquired setting at each row's decision point in one model call."""
    keys, X = [], []
    for r in rows:
        kind, fr = decision_point(r)
        if kind == "fixed":
            continue
        A = acquired_set(r, fr, tables[r["volume"]])
        for q in A:
            keys.append((id(r), q))
            X.append(context(A, None, ch, q))
    P = model.predict_proba(np.array(X))[:, 1] if X else []
    out = {}
    for (i, q), p in zip(keys, P):
        out.setdefault(i, {})[q] = float(p)
    return out
