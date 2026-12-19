"""Historical offline table policy and DAgger fitting helpers."""

from __future__ import annotations

import numpy as np

from .observations import MOVES, Episode, observe, oracle_action


def episode_gen(table, half, start, cap, ch, mean, std, reserve=False, rscore="pstop"):
    """Table-backed twin of the raw SEMSimulator ledger (training/dev only).
    Yields (x, oracle_label); receives (action, p_stop). Returns (outcome, Episode)."""
    pos = tuple(start)
    ep = Episode(table[pos], cap)
    while True:
        x = observe(ep, ch, mean, std)
        a, p = yield x, oracle_action(pos), ep
        ep.pstop[ep.u] = p
        if reserve and a != 0 and ep.steps == cap - 1:
            best = (
                max(ep.pstop, key=ep.pstop.get)
                if rscore == "pstop"
                else max(ep.seen, key=lambda q: ep.seen[q][0])
            )
            if best != ep.u:
                d = tuple(b - c for b, c in zip(best, ep.u))
                pos = tuple(q + e for q, e in zip(pos, d))
                ep.acquired(best, table[pos])
            return ("success" if pos == (0, 0, 0) else "wrong_stop"), ep
        if a == 0:
            return ("success" if pos == (0, 0, 0) else "wrong_stop"), ep
        if ep.steps >= cap:
            return "truncated", ep
        d = MOVES[a]
        npos = tuple(q + e for q, e in zip(pos, d))
        if any(abs(npos[i]) > half[i] + 2 for i in range(3)):
            ep.steps += 1
            return "left_area", ep
        pos = npos
        ep.acquired(tuple(q + e for q, e in zip(ep.u, d)), table[pos])


def batch_rollout(
    jobs,
    cap,
    ch,
    mean,
    std,
    model=None,
    reserve=False,
    collect=False,
    beta=0.0,
    rng=None,
    norevisit=False,
    rscore="pstop",
):
    """jobs: list of (vid, table, half, start). model None => oracle drives. Returns outcomes and data."""
    gens, cur = {}, {}
    for i, (vid, table, half, start) in enumerate(jobs):
        g = episode_gen(table, half, start, cap, ch, mean, std, reserve, rscore)
        gens[i] = g
        cur[i] = next(g)
    X, Y, res = [], [], {}
    cls = list(model.classes_) if model is not None else None
    while gens:
        ids = list(gens)
        xs = np.stack([cur[i][0] for i in ids])
        ys = [cur[i][1] for i in ids]
        if collect:
            X.append(xs)
            Y.extend(ys)
        if model is None:
            acts = ys
            ps = [1.0 if a == 0 else 0.0 for a in ys]
        else:
            P = model.predict_proba(xs)
            if norevisit:
                P = P.copy()
                for r, i in enumerate(ids):
                    ep = cur[i][2]
                    for c, act in enumerate(cls):
                        if (
                            act
                            and tuple(q + d for q, d in zip(ep.u, MOVES[act]))
                            in ep.seen
                        ):
                            P[r, c] = -1.0
            acts = [cls[k] for k in P.argmax(1)]
            ps = P[:, cls.index(0)] if 0 in cls else np.zeros(len(ids))
            if beta > 0:
                mix = rng.random(len(ids)) < beta
                acts = [y if m else a for a, y, m in zip(acts, ys, mix)]
        for i, a, p in zip(ids, acts, ps):
            try:
                cur[i] = gens[i].send((int(a), float(p)))
            except StopIteration as e:
                res[i] = e.value
                del gens[i]
                del cur[i]
    out = [
        (jobs[i][0], jobs[i][3], res[i][0], res[i][1].steps) for i in range(len(jobs))
    ]
    return out, (np.concatenate(X) if X else None), np.array(Y)


def fit(X, y, seed=0, iters=150):
    from sklearn.ensemble import HistGradientBoostingClassifier

    m = HistGradientBoostingClassifier(
        max_iter=iters,
        learning_rate=0.15,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=seed,
        early_stopping=False,
    )
    m.fit(X, y)
    return m
