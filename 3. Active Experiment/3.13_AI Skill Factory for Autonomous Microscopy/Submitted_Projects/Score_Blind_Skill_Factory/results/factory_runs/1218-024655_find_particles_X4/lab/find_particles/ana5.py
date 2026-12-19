import sys
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
# det cols: x,y,eqd,a,de,dA,L,W,dark
for s in sys.argv[1:]:
    z = np.load(LAB + "exp4_seed%s.npz" % s, allow_pickle=True)
    det, mj, P, params, sh = z['det'], z['mj'], z['P'], z['params'], z['shapes']
    lo, hi, alo, ahi = params
    inw = (det[:, 2] >= lo) & (det[:, 2] <= hi) & (det[:, 3] >= alo) & (det[:, 3] <= ahi)
    ok = mj >= 0
    want = (P[:, 2] >= lo) & (P[:, 2] <= hi) & (P[:, 3] >= alo) & (P[:, 3] <= ahi)
    good = ok & want[np.where(ok, mj, 0)]
    print("=== seed", s, params)
    for name, sel in [("TP in window", inw & good), ("FP matched-other-class", inw & ok & ~good), ("FP nomatch", inw & ~ok)]:
        d = det[sel]
        if len(d) == 0:
            continue
        q = lambda v: "%.2f/%.2f/%.2f" % tuple(np.percentile(v, [10, 50, 90]))
        print("  %-24s n %3d dark(p10/50/90) %s  dA %s  W %s  de %s" % (name, len(d), q(d[:, 8]), q(d[:, 5]), q(d[:, 7]), q(d[:, 4])))
    # F1 with a dark threshold (dark is negative for dark blobs; require dark < t or bright blobs)
    for t in [None, 0.5, 0.0, -0.3, -0.6, -1.0]:
        keep = inw if t is None else inw & (det[:, 8] < t)
        used = set(); tp = 0
        for i in np.where(keep & good)[0]:
            if mj[i] not in used:
                used.add(mj[i]); tp += 1
        nf = keep.sum(); p = tp / max(nf, 1); r = tp / want.sum()
        print("   dark<%s: found %d tp %d P %.2f R %.2f F1 %.3f" % (t, nf, tp, p, r, 2 * p * r / max(p + r, 1e-9)))
    # nomatch inside edge zone?
    print("  FP-nomatch distance-from-tile-edge de<40:", int(((inw & ~ok) & (det[:, 4] < 40)).sum()), "of", int((inw & ~ok).sum()))
