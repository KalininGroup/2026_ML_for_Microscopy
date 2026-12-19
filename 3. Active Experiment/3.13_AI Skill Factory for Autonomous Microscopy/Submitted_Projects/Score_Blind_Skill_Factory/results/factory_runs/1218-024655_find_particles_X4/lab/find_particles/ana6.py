import sys
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
# det cols: x,y,eqd,a,de,dA,L,W,dark ; round ones: asp<=1.6 of moments (L/W)
for s in sys.argv[1:]:
    z = np.load(LAB + "exp4_seed%s.npz" % s, allow_pickle=True)
    det, mj, P, params = z['det'], z['mj'], z['P'], z['params']
    lo, hi, alo, ahi = params
    want = (P[:, 2] >= lo) & (P[:, 2] <= hi) & (P[:, 3] >= alo) & (P[:, 3] <= ahi)
    ok = mj >= 0
    good = ok & want[np.where(ok, mj, 0)]
    asp_m = det[:, 6] / np.maximum(det[:, 7], 1e-6)
    print("=== seed", s, params)
    for f_au in [0.48, 0.44, 0.41]:
        for mlo, mhi in [(1.0, 1.0), (1.1, 1.1), (1.15, 1.15)]:
            eq = det[:, 2].copy()
            au = (asp_m <= 1.6) & (det[:, 8] < -1.5) & (det[:, 5] < 36.0)
            eq[au] = f_au * det[au, 5]
            inw = (eq >= lo / mlo) & (eq <= hi * mhi) & (det[:, 3] >= alo) & (det[:, 3] <= ahi)
            used = set(); tp = 0
            for i in np.where(inw & good)[0]:
                if mj[i] not in used:
                    used.add(mj[i]); tp += 1
            nf = inw.sum(); p = tp / max(nf, 1); r = tp / want.sum()
            print("  f_au %.2f margin %.2f/%.2f: found %d tp %d P %.2f R %.2f F1 %.3f" % (f_au, mlo, mhi, nf, tp, p, r, 2 * p * r / max(p + r, 1e-9)))
