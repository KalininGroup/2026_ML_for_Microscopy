import sys
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
# det cols: x,y,eqd,a,de,dA,L,W,dark ; P cols: x,y,eqd,aspect,L,d,a,r/D,shape(0 cube 1 sphere 2 rod)
for s in sys.argv[1:]:
    z = np.load(LAB + "exp4_seed%s.npz" % s, allow_pickle=True)
    det, mj, P, params, sh = z['det'], z['mj'], z['P'], z['params'], z['shapes']
    lo, hi, alo, ahi = params
    print("=== seed", s, params, "n true all", len(P), "n det", len(det))
    want = (P[:, 2] >= lo) & (P[:, 2] <= hi) & (P[:, 3] >= alo) & (P[:, 3] <= ahi)
    print(" true in window", want.sum(), "by shape", {k: int((want & (sh == k)).sum()) for k in set(sh)})
    print(" all true by shape", {k: int((sh == k).sum()) for k in set(sh)})
    det_of = {}
    for i, j in enumerate(mj):
        if j >= 0:
            det_of.setdefault(j, []).append(i)
    for k in sorted(set(sh)):
        sel = np.where(want & (sh == k))[0]
        hit = [j for j in sel if j in det_of]
        print("  shape %s: wanted %d, detected(any) %d (%.2f)" % (k, len(sel), len(hit), len(hit) / max(len(sel), 1)))
        if hit:
            ratio = np.array([det[det_of[j][0], 2] / P[j, 2] for j in hit])
            asp = np.array([det[det_of[j][0], 3] / P[j, 3] for j in hit])
            print("     eqd_est/eqd_true p10/50/90 %s ; aspect_est/aspect_true %s" % (
                np.round(np.percentile(ratio, [10, 50, 90]), 2), np.round(np.percentile(asp, [10, 50, 90]), 2)))
            # fraction of hits whose estimated window membership is right
            inw = [(lo <= det[det_of[j][0], 2] <= hi) and (alo <= det[det_of[j][0], 3] <= ahi) for j in hit]
            print("     hits in window by estimate: %.2f" % np.mean(inw))
    # detections: how many matched to nothing, to other class
    ok = mj >= 0
    inw = (det[:, 2] >= lo) & (det[:, 2] <= hi) & (det[:, 3] >= alo) & (det[:, 3] <= ahi)
    print(" detections in window:", inw.sum(), " matched wanted:", int((inw & ok & want[np.where(ok, mj, 0)]).sum()),
          " matched other-class:", int((inw & ok & ~want[np.where(ok, mj, 0)]).sum()), " unmatched:", int((inw & ~ok).sum()))
    # true particles of any class vs detections: overall detection rate by size bin
    for a, b in [(0, 10), (10, 20), (20, 30), (30, 45), (45, 60), (60, 90), (90, 130), (130, 1000)]:
        sel = np.where((P[:, 2] >= a) & (P[:, 2] < b))[0]
        if len(sel):
            hit = sum(1 for j in sel if j in det_of)
            print("  true eqd %3d-%3d: n %3d detected %.2f" % (a, b, len(sel), hit / len(sel)))
    # unmatched detections stats
    um = ~ok
    print(" unmatched dets: n", um.sum(), " dark p10/50/90", np.round(np.percentile(det[um, 8], [10, 50, 90]), 2) if um.any() else None,
          " dA", np.round(np.percentile(det[um, 5], [10, 50, 90]), 1) if um.any() else None)
    # same for several dets matched to one truth (splits)
    multi = sum(1 for j, l in det_of.items() if len(l) > 1)
    print(" truths with >1 detection:", multi, "of", len(det_of))
