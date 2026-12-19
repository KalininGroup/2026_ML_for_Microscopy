"""Evaluate size-model variants on dumped detections (stored seeds 273 / 189), 6 queries each.
Detection row (after x, y): eqd, a, de, e_lo, e_hi, a_lo, a_hi, dA, L, W, dark, tn, ring, area"""
import pickle, math, itertools
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
QUERIES = [([10, 30], [3, 50]), ([20, 60], [3, 50]), ([40, 120], [3, 50]),
           ([10, 30], [1, 1.6]), ([20, 60], [1, 1.6]), ([40, 120], [1, 1.6])]
DATA = {s: pickle.load(open(LAB + 'b1_det%d.pkl' % s, 'rb')) for s in (273, 189)}
PXN = 2.936


def classify(dA, L, W, t, tk, fc, wfac, rod_asp=1.6, lmax=300.0, slack=0.0):
    """tk: multiple of measured t removed per dimension; fc: compact factor; slack in px (+-) acceptance interval."""
    if L > lmax:
        return None
    tt = tk * t
    asp = L / max(W, 1e-6)
    if asp > rod_asp:
        def rod(dd):
            w = max(W / 1.155 - tt + dd, 2.0)
            ell = max(L / 1.155 - tt + dd, w)
            return (1.5 * w * w * ell) ** (1 / 3), ell / w
        e0, a0 = rod(0)
        if slack:
            e1, a1 = rod(-slack * PXN); e2, a2 = rod(slack * PXN)
            return e0, a0, min(e1, e2), max(e1, e2), min(a0, a1, a2), max(a0, a1, a2)
        return e0, a0, e0, e0, a0, a0
    d2 = max(dA - tt, 2.0)
    e = fc * d2
    if slack:
        return e, 1.0, fc * max(d2 - slack * PXN, 2.0), fc * (d2 + slack * PXN), 1.0, 1.0
    return e, 1.0, e, e, 1.0, 1.0


def evaluate(tk, fc, slack, edge=10):
    out = []
    for seed, D in DATA.items():
        det, tr, t = D['det'], D['truth'], D['t']
        x0, y0 = D['x0y0']
        for size, asp in QUERIES:
            pos = []
            for r in det:
                ca = classify(r[9], r[10], r[11], t, tk, fc, 1.0, slack=slack)
                if ca is None:
                    continue
                e, a, elo, ehi, alo, ahi = ca
                if ehi >= size[0] and elo <= size[1] and ahi >= asp[0] and alo <= asp[1]:
                    pos.append((r[0], r[1]))
            want = [q for q in tr if size[0] <= q['d'] <= size[1] and asp[0] <= q['a'] <= asp[1]
                    and abs(q['x'] - x0 * 1e9) <= 3000 and abs(q['y'] - y0 * 1e9) <= 3000]
            used = set(); tp = 0
            for x, y in pos:
                for i, p in enumerate(want):
                    if i not in used and math.hypot(p['x'] - x, p['y'] - y) <= 0.5 * p['d'] + 5:
                        used.add(i); tp += 1; break
            f = len(pos); T = len(want)
            pr = tp / max(f, 1); rc = tp / max(T, 1)
            out.append((2 * pr * rc / max(pr + rc, 1e-9), T, f, tp))
    return out


if __name__ == '__main__':
    print('t', {s: DATA[s]['t'] for s in DATA})
    for tk, fc, slack in [(2.0, 1.05, 1.0), (2.0, 1.05, 0.0), (2.0, 1.10, 0.0), (2.0, 1.10, 0.5), (1.8, 1.10, 0.0),
                           (1.5, 1.10, 0.0), (1.0, 1.05, 0.0), (2.0, 1.0, 0.0)]:
        o = evaluate(tk, fc, slack)
        f1 = [v[0] for v in o]
        print('tk %.1f fc %.2f slack %.1f: mean %.3f  >=0.6: %d/12 min %.3f | ' % (tk, fc, slack, np.mean(f1), sum(v >= 0.6 for v in f1), min(f1))
              + ' '.join('%.2f' % v for v in f1))
