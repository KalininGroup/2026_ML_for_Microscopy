# the corrector alignment, written against the instrument layer (scope.py) so it runs unchanged on the sim
# and on hardware. coarse stage: two-image shadow-shift fit at 60 nm, step 5 nm (Akima & Yoshida). fine stage:
# per-segment Lupini ring fits at 300/350/400 nm. guarded=False is the exp26 loop, for the A/B.
#
# the guard decides from the Thon rings, not from the coarse stage's own numbers. exp29 tried those twice:
#   v1, undo when a correction grows: 7 of 12 runs at 5 A still ended worse than the start (the coarse fit
#     drifts the wrong way with shrinking steps), and jitter near convergence cost good runs (0 A: 9 vs 12).
#   v2, revert the coarse stage unless its correction halves: safe at 2 and 5 A, but it reverted runs Lupini
#     would have rescued (0.5 A: 1 of 12 aligned vs 10 unguarded). size alone can't tell slow from diverging.
# v3: ring match q of one 300 nm pair at the start (q0) and after the coarse stage (q1, which is also fine
# round 1). rings only sharpen as the column comes into alignment, so q1 <= q0 + 0.01 means the coarse stage
# didn't help: revert it and stop. otherwise run the fine rounds, undoing a correction that more than doubles.
# costs 2 images.
import numpy as np
import measure as M, lupini as L
from exp27_guard import fit_q

D, DNM, QGAIN = 60, 5, 0.01


def size(c):
    return float(np.max(np.abs(c / L.TU)))


def pair(scope, d):
    return fit_q({d * 10: scope.ronchigram(d), -d * 10: scope.ronchigram(-d)}, half=48, step=16)


def align(scope, guarded=True):
    out = dict(coarse=[], fine=[], stop="done")
    if guarded:
        q0 = pair(scope, 300)[1]
        out["q0"] = round(q0, 3)
    for r in range(4):
        t1, t2, w = M.match(scope.ronchigram(D), scope.ronchigram(D + DNM), half=24, up=50)
        c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
        out["coarse"].append(size(c))
        scope.apply(-c, f"coarse {r + 1}")
    prev = None
    for r in range(6):
        d = (300, 350, 400)[r % 3]
        c, q = pair(scope, d)
        out["fine"].append((d, round(q, 3), size(c)))
        if guarded and r == 0 and q <= q0 + QGAIN:
            scope.undo(len(scope.steps)); out["stop"] = "coarse reverted: rings no sharper"
            break
        if guarded and prev is not None and size(c) > max(2 * prev, 1):
            scope.undo(); out["stop"] = f"fine undo at round {r + 1}"
            break
        scope.apply(-c, f"fine {r + 1}"); prev = size(c)
    return out
