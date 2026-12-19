"""Neighbour-verified stopping (training-free) for SEM-FASTGym search baselines.

Idea
----
Classical searches often end one lattice step away from the expert optimum
(Table 3 of the SEM-FASTGym preprint: "wrong stop within 1"). Before accepting a
final setpoint we check its six axis neighbours and only stop when the current
setpoint is the sharpest of the seven. Otherwise we move to the best neighbour
and check again. Sharpness is a rank-sum over one or two measures (no fitted
standardisation, so nothing is learned from the training volumes).

Fairness rules
--------------
* Every new acquisition is charged through ``Episode.acquire`` (one step each).
* Values of frames already acquired in this episode are re-read from memory for
  free, the same way the RL agent remembers its visited neighbours.
* If the step budget runs out, the method stops at the sharpest setpoint it has
  already imaged (``v_budget_stop=True``) instead of being truncated. STOP itself
  costs no step, so this never uses an image beyond the budget.
* Only frames this episode acquired are ever read; the optimum is never used.
"""

from __future__ import annotations

import numpy as np

from .episode import OutOfFrames

AXES = (0, 1, 2)


def _neighbours(pos):
    out = []
    for axis in AXES:
        for sign in (-1, 1):
            q = list(pos)
            q[axis] += sign
            out.append(tuple(q))
    return out


def _seen_value(ep, measure: str, key) -> float:
    """Memory read of a frame this episode already acquired (no extra cost)."""
    if key not in ep.seen:
        raise KeyError(key)
    return float(ep.table["measure__" + measure][ep.index(key)])


def _rank_scores(ep, measures, keys) -> dict:
    """Rank-sum score per key (higher = sharper); ties share the mean rank."""
    keys = list(keys)
    total = np.zeros(len(keys))
    for m in measures:
        vals = np.array([_seen_value(ep, m, k) for k in keys])
        order = vals.argsort(kind="mergesort")
        ranks = np.empty(len(vals))
        ranks[order] = np.arange(len(vals), dtype=float)
        for v in np.unique(vals):  # average ties
            mask = vals == v
            ranks[mask] = ranks[mask].mean()
        total += ranks
    return dict(zip(keys, total))


def _measures(p) -> tuple:
    ms = p.get("v_measures") or (p.get("measure", "polar_total"),)
    return tuple(dict.fromkeys(ms))  # dedupe, keep order


def best_seen(ep, p):
    """Sharpest setpoint acquired so far in this episode (inside the open area)."""
    keys = [k for k in ep.seen if ep.in_area(k)]
    if not keys:
        return ep.pos
    scores = _rank_scores(ep, _measures(p), keys)
    return max(keys, key=lambda k: scores[k])


def verify_and_finish(ep, p, pos):
    """Climb to a setpoint that is the sharpest among itself and its 6 neighbours."""
    measures = _measures(p)
    pos = ep.clip(pos)
    centres = set()
    for _ in range(int(p.get("v_rounds", 20))):
        cands = [pos] + [q for q in _neighbours(pos) if ep.in_area(q)]
        for c in cands:
            if c not in ep.seen:
                try:
                    ep.acquire(c)
                except OutOfFrames:
                    if p.get("v_budget_stop", True):
                        return best_seen(ep, p)
                    raise
        scores = _rank_scores(ep, measures, cands)
        best = max(cands, key=lambda k: (scores[k], k == pos))  # ties keep current
        if best == pos:
            return pos
        if best in centres:  # loop guard: stop at the sharpest frame seen
            return best_seen(ep, p)
        centres.add(pos)
        pos = ep.move(best)
    return pos


def _travel(ep, p, answer):
    """Strict mode: pay one step to drive the lens back to a previously imaged answer."""
    answer = ep.clip(answer)
    if p.get("v_strict") and answer != ep.pos:
        ep.budget += 1  # release the reserved step
        ep.acquire(answer)  # costs one step, like the RL agent stepping back
        ep.move(answer)
    return answer


FOCUS_FIRST = [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)]


def verify_adaptive(ep, p, pos):
    """Adaptive verified stop: check focus neighbours first, move greedily to the first
    sharper neighbour, and stop early when the current setpoint beats both focus
    neighbours by a relative margin >= v_tau (v_tau selected on training volumes;
    v_tau = inf means always check all six neighbours)."""
    m = _measures(p)[0]
    tau = float(p.get("v_tau", float("inf")))
    pos = ep.clip(pos)
    centres = set()

    def val(k):
        if k not in ep.seen:
            ep.acquire(k)
        return _seen_value(ep, m, k)

    for _ in range(int(p.get("v_rounds", 30))):
        try:
            v0 = val(pos)
            margins, moved = [], False
            for i, (axis, sign) in enumerate(FOCUS_FIRST):
                q = list(pos); q[axis] += sign; q = tuple(q)
                if not ep.in_area(q):
                    continue
                vq = val(q)
                if vq > v0:
                    if q in centres:
                        return best_seen(ep, p)
                    centres.add(pos)
                    pos = ep.move(q)
                    moved = True
                    break
                margins.append((v0 - vq) / (abs(v0) + 1e-12))
                if i == 1 and len(margins) == 2 and min(margins) >= tau:
                    return pos
            if not moved:
                return pos
        except OutOfFrames:
            if p.get("v_budget_stop", True):
                return best_seen(ep, p)
            raise
    return pos


def make_verified(base_fn):
    """Wrap a baseline with neighbour-verified stopping (v_strict=True charges the trip back)."""

    def fn(ep, p, rng):
        if p.get("v_strict"):
            ep.budget -= 1  # reserve one step for travelling back
        base_p = {k: val for k, val in p.items() if not k.startswith("v_")}
        try:
            pos = base_fn(ep, base_p, rng)
        except OutOfFrames:
            if p.get("v_budget_stop", True):
                return _travel(ep, p, best_seen(ep, p))
            raise
        try:
            finish = verify_adaptive if p.get("v_adaptive") else verify_and_finish
            return _travel(ep, p, finish(ep, p, pos))
        except OutOfFrames:
            return _travel(ep, p, best_seen(ep, p))

    fn.__name__ = f"{base_fn.__name__}_verified"
    return fn
