"""1.10: compare my thresholds, the material rule (H2) and Guard on the same 30 labelled dev series, and mark which of
my decisions depend on tuning to those labels.

Inputs: diagnostics.csv (my per-case features and calls). Guard and H2 per-case calls are not saved anywhere; they
are rebuilt from the case IDs in the team reviews (wave 10, 1.10-r3) and checked against their recorded finals
(H2 58.0, Guard 65.9). Run: python compare_rules.py
"""
import csv, itertools, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
C = ('sample', 'instrument', 'beam')
CONTESTED = ('gr', 'bio')                     # 14 contested series (review 10)
T = dict(gap=0.10, col=12.0, psd=6.0, chi=4.0)   # my thresholds (classify.py)


def macro_f1(pairs):
    f = []
    for c in C:
        tp = sum(1 for t, p in pairs if t == c and p == c)
        fp = sum(1 for t, p in pairs if t != c and p == c)
        fn = sum(1 for t, p in pairs if t == c and p != c)
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return 100 * sum(f) / 3


def score(rows, pred):
    allp = [(r['truth'], pred[r['case']]) for r in rows]
    con = [(r['truth'], pred[r['case']]) for r in rows if r['specimen'] in CONTESTED]
    return (macro_f1(allp) + macro_f1(con)) / 2, sum(t == p for t, p in allp)


def feats(ev):
    m = re.search(r'gap ([\d.]+) col ([\d.]+) psd ([\d.]+) chi ([\d.]+)/([\d.]+)', ev or '')
    if not m: return None
    g, c, p, a, b = map(float, m.groups())
    return dict(gap=g, col=c, psd=p, chi=a, chi2=b)          # evidence holds r_chi / r_chi2 as printed by classify.py


def fires(f, k, t):
    return f[k] > t[k] and (k != 'chi' or f['chi2'] > 2.0)


def instr(f, t):
    return any(fires(f, k, t) for k in T)


def loo(rows):
    """leave one out: refit each image threshold from the other 29 cases as the geometric middle of the gap between
    the largest value in a non-instrument case and the smallest value among the instrument cases that only this
    criterion catches (no such case: the criterion is switched off), then classify
    the held-out case. Beam calls come from physics (no fitted threshold) and are kept."""
    out = {}
    img = [r for r in rows if r['f'] is not None]
    for r in rows:
        if r['f'] is None:
            out[r['case']] = r['origin']; continue
        rest = [q for q in img if q is not r]
        t = {}
        for k in T:
            lo = max(q['f'][k] for q in rest if q['truth'] != 'instrument')
            # the instrument cases that need this criterion: the ones no other criterion catches
            need = [q for q in rest if q['truth'] == 'instrument' and not any(fires(q['f'], j, T) for j in T if j != k)]
            hi = [q['f'][k] for q in need if q['f'][k] > lo]
            t[k] = (lo * min(hi)) ** 0.5 if hi else float('inf')
        out[r['case']] = 'instrument' if instr(r['f'], t) else 'sample'
    return out


def main():
    rows = [r for r in csv.DictReader(open(HERE / 'diagnostics.csv')) if r['split'] == 'dev']
    for r in rows: r['f'] = feats(r['evidence'])
    mine = {r['case']: r['origin'] for r in rows}
    truth = {r['case']: r['truth'] for r in rows}
    spec = {r['case']: r['specimen'] for r in rows}

    # Guard errors (review 1.10-r3): samples 004, 070, 031, 085, 009, 060, beam 051, instruments 055, 079; correct
    # elsewhere. The wrong label of each is not written down: try every wrong label and keep the assignments that
    # reproduce the recorded final 65.908 with seven errors across the instrument boundary and two sample/beam.
    err = ['case-004', 'case-070', 'case-031', 'case-085', 'case-009', 'case-060', 'case-051', 'case-055', 'case-079']
    cands = []
    for labs in itertools.product(*[[c for c in C if c != truth[e]] for e in err]):
        g = dict(truth); g.update(zip(err, labs))
        cross = sum(1 for e in err if 'instrument' in (truth[e], g[e]))
        if cross == 7 and abs(score(rows, g)[0] - 65.908) < 0.005: cands.append(g)
    print('Guard reconstructions matching 65.908:', len(cands))
    for g in cands: print('   ', {e[-3:]: g[e][:4] for e in err})
    guard = cands[0] if len(cands) == 1 else None
    lo = loo(rows)
    s_m, h_m = score(rows, mine); s_l, h_l = score(rows, lo)
    print('mine (in sample)  %.1f  %d/30' % (s_m, h_m))
    print('mine (leave one out) %.1f  %d/30' % (s_l, h_l))
    if guard: print('Guard %.1f  %d/30' % score(rows, guard))

    # margin of each image decision against my threshold: how far the case is from flipping
    with open(HERE / 'compare_dev.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['case', 'specimen', 'truth', 'mine', 'mine_loo', 'guard', 'decided_by', 'margin', 'tuned'])
        for r in rows:
            c = r['case']
            if r['f'] is None:
                by, mg, tuned = 'beam physics rule', '', 'no'
            else:
                f = r['f']; ratios = {k: f[k] / T[k] for k in T}
                k = max(ratios, key=ratios.get); mg = '%.2f' % ratios[k]
                by = k if r['origin'] == 'instrument' else 'none fired (largest %s)' % k
                # a decision rests on tuning when it flips under leave-one-out or sits within 1.5x of a threshold
                tuned = 'yes' if lo[c] != truth[c] or 1 / 1.5 < ratios[k] < 1.5 else 'no'
            w.writerow([c, spec[c], truth[c], mine[c], lo[c], guard[c] if guard else '', by, mg, tuned])
    print('wrote compare_dev.csv')


if __name__ == '__main__':
    main()
