import sys
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"


def f1_of(det, mj, P, want, lo, hi, alo, ahi):
    inw = (det[:, 2] >= lo) & (det[:, 2] <= hi) & (det[:, 3] >= alo) & (det[:, 3] <= ahi)
    ok = mj >= 0
    good = ok & want[np.where(ok, mj, 0)]
    used = set(); tp = 0
    for i in np.where(inw & good)[0]:
        if mj[i] not in used:
            used.add(mj[i]); tp += 1
    nf = int(inw.sum())
    p = tp / max(nf, 1); r = tp / max(want.sum(), 1)
    return (2 * p * r / (p + r) if p + r else 0.0), tp, nf, p, r


for s in sys.argv[1:]:
    z = np.load(LAB + "exp4_seed%s.npz" % s, allow_pickle=True)
    det, mj, P, params, sh = z['det'], z['mj'], z['P'], z['params'], z['shapes']
    lo, hi, alo, ahi = params
    want = (P[:, 2] >= lo) & (P[:, 2] <= hi) & (P[:, 3] >= alo) & (P[:, 3] <= ahi)
    print("=== seed", s, "query", params, "true wanted", want.sum(), "detections", len(det))
    ok = mj >= 0
    print(" any-detection recall of wanted: %d / %d" % (len({mj[i] for i in np.where(ok)[0] if want[mj[i]]}), want.sum()))
    print(" baseline F1 %.3f tp %d found %d P %.2f R %.2f" % f1_of(det, mj, P, want, lo, hi, alo, ahi))
    # per-shape stats for matched detections of wanted + near-wanted
    for name in ["cube", "sphere", "rod"]:
        sel = ok & (sh[np.where(ok, mj, 0)] == name)
        if sel.sum() < 5:
            continue
        T = P[mj[sel]]; d = det[sel]
        ratio = d[:, 2] / T[:, 2]
        print("  %-6s matched %3d  est/true eqd median %.2f  IQR %.2f-%.2f  asp est median %.2f true %.2f" % (
            name, sel.sum(), np.median(ratio), *np.percentile(ratio, [25, 75]), np.median(d[:, 3]), np.median(T[:, 3])))
    # sweep margins
    best = None
    for m_lo in [1.0, 1.1, 1.2, 1.3, 1.5]:
        for m_hi in [1.0, 1.1, 1.2, 1.3]:
            for a_f in ([1.0, 1.2, 1.5, 1.8] if alo > 1.5 else [1.0]):
                r = f1_of(det, mj, P, want, lo / m_lo, hi * m_hi, alo / a_f, ahi * (a_f if alo < 1.5 else 1.0))
                if best is None or r[0] > best[0][0]:
                    best = (r, m_lo, m_hi, a_f)
    print("  best margin", best)
    # wrong returned (baseline) by true class
    inw = (det[:, 2] >= lo) & (det[:, 2] <= hi) & (det[:, 3] >= alo) & (det[:, 3] <= ahi)
    good = ok & want[np.where(ok, mj, 0)]
    wrong = inw & ~good
    cnt = {}
    for i in np.where(wrong)[0]:
        key = 'nomatch' if mj[i] < 0 else (sh[mj[i]] + '_eqd%d' % (P[mj[i], 2] // 20 * 20))
        cnt[key] = cnt.get(key, 0) + 1
    print("  wrong returned by true class:", sorted(cnt.items(), key=lambda kv: -kv[1])[:8])
    # wanted detected (match) but estimate outside window
    miss = ok & good & ~inw
    print("  wanted+detected but cut by est window: %d ; est eqd/true median %.2f ; est asp median %.2f (window asp %s)" % (
        miss.sum(), np.median(det[miss, 2] / P[mj[miss], 2]) if miss.sum() else 0, np.median(det[miss, 3]) if miss.sum() else 0, (alo, ahi)))
    # duplicates: several detections matched to one truth
    vals, cn = np.unique(mj[ok], return_counts=True)
    print("  truth matched by >1 detection: %d" % (cn > 1).sum())
    # nomatch detections stats
    nm = mj < 0
    print("  unmatched detections: %d, of which in est window %d; median dA %.1f dark %.1f" % (nm.sum(), (nm & inw).sum(), np.median(det[nm, 5]), np.median(det[nm, 8])))
