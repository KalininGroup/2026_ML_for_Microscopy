"""v4 under recorded-images-only rules: Kohen G's controller from koandgo/untrained-search (untrained_search/code/v4_fair.py,
commit 3a85fc5), copied with only the episode interface adapted. Their wrapper also retrains v4 without simulated frames;
the playground uses its existing held-out models instead (see README)."""
import numpy as np


def V4R_of(V4):
    return V4.V4R

def controller(m, V4, env, walk_limit=None):
    V3, V4R = V4.V3, V4R_of(V4)
    walk_limit = V4.WALK_LIMIT if walk_limit is None else walk_limit
    """v4/ctrl.controller line for line, with the refusal handling of points 2-4 above (marked 'fair')."""
    jump, rank, dirs = m["jump"], m["rank"], m["dirs"]
    DIRS, keep, LV, ND, PTHR, PHI = V4R.DIRS, V4R.keep, V4R.LV, V4R.ND, V4R.PTHR, V4R.PHI

    def ctrl(ep):
        feats = {(0, 0, 0): ep.feat}
        here = [(0, 0, 0)]
        info = {"jumped": 0, "landed_refused": 0}

        def look(p):
            if p not in feats:
                feats[p] = ep.move_to(*p)
                if np.isfinite(feats[p][LV]):              # fair: only a recorded image moves 'here'
                    here[0] = p
            return feats[p]

        def sharpest():
            return max((q for q in feats if np.isfinite(feats[q][LV])), key=lambda q: feats[q][LV])

        try:
            for p in V3.CROSS:
                look(tuple(int(c) for c in p))
            f0 = feats[(0, 0, 0)]
            X = np.hstack([feats[tuple(int(c) for c in p)][V3.DIFF] - f0[V3.DIFF] for p in V3.CROSS]).astype(np.float32)[None]
            first = True
            if np.isfinite(X).all():
                u = np.array([j.predict(X)[0] for j in jump])
                b = tuple(int(q) for q in -np.rint(u))
                land = b
                look(b)
                hint = (-u) - np.array(b)
                info["jumped"] = 1
                if not np.isfinite(feats[b][LV]):          # fair: landed on an unrecorded setting
                    info["landed_refused"] = 1
                    b = land = sharpest(); hint = np.zeros(3); first = False
            else:                                          # fair: a probe was refused, no jump
                b = land = sharpest(); hint = np.zeros(3); first = False
            rejected = set()
            while True:
                cand = [(d, (b[0] + int(DIRS[d][0]), b[1] + int(DIRS[d][1]), b[2] + int(DIRS[d][2]))) for d in range(6)]
                cand = [(d, p) for d, p in cand if p not in rejected]
                if walk_limit is not None:
                    cand = [(d, p) for d, p in cand if max(abs(p[k] - land[k]) for k in range(3)) <= walk_limit]
                if not cand or ep.steps_remaining <= 1:
                    break
                free = [(d, p) for d, p in cand if p in feats]
                if free:
                    d, p = free[0]
                elif first:
                    d, p = max(cand, key=lambda q: abs(hint[q[0] // 2]) + (10 if (hint[q[0] // 2] >= 0) == (q[0] % 2 == 0) else 0))
                    first = False
                else:
                    fb = feats[b][:ND]
                    x = np.full((6, ND), np.nan, np.float32)
                    for k in range(6):
                        q = (b[0] + int(DIRS[k][0]), b[1] + int(DIRS[k][1]), b[2] + int(DIRS[k][2]))
                        if q in feats:
                            x[k] = feats[q][:ND] - fb
                    xx = x.reshape(1, 6 * ND)
                    rate = {k: dirs[k].predict_proba(xx[:, keep(k)])[0, 1] for k, _ in cand}
                    d, p = max(cand, key=lambda q: rate[q[0]])
                fp, fb = look(p), feats[b]
                pr = np.float32(rank.predict_proba(V3.rank_x(fb[None], fp[None], DIRS[d][None]))[0, 1])
                if (fp[LV] > fb[LV] and pr > PTHR) or pr > PHI:
                    rejected.add(b)
                    hint = hint - DIRS[d]
                    b = p
                else:
                    rejected.add(p)
            if here[0] != b:
                ep.move_to(*b)
        except env.Done:
            pass
        return b, info
    return ctrl
