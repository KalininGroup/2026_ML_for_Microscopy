#!/usr/bin/env python3
"""Duo: joint decision on the (original, mixed) angle logits of one observation. See PROTOCOL.md.

Usage (CPU, one thread, numpy + stdlib; inputs are read in place, never copied):
  python -I duo.py --paths <dir with scores.npz design.json summary.json> --safeguard <safeguard results.json> --out results.json
  add --verify to recompute and compare with the stored results.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ALPHA, FLOOR, DRAWS, SEED, RIDGE, STEPS, EPS = 0.05, 0.50, 20000, 918311, 1e-3, 60, 1e-12
BITS = (np.arange(8)[:, None] >> np.arange(3)[None, :]) & 1
ARMS = ['UA', 'U0', 'DA']
RULES = ['original', 'mixed', 'mean', 'min', 'lin', 'quad']
CONTEXTS = ('stable', 'epsilon', 'hopping', 'both')
CONFIGS = (('strict', [1, 2]), ('disjoint', [1, 2]), ('strict_U0only', [1]))
OPS = ('cell95', 'q95')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(root):
    d = json.loads((root / 'design.json').read_text())
    with np.load(root / 'scores.npz', allow_pickle=False) as t:
        y, m, src, r = (t[k] for k in ('score', 'material', 'origin', 'render'))
    coords = np.array(d['labels'])
    assert d['arms'] == ARMS and y.shape == (len(src), 3, 2, 8) and np.isfinite(y).all()
    assert np.all(abs(coords[m] - coords[src][:, None, :]) == BITS * [2, 20, 10])
    fam = coords[src, 1] * 100 + coords[src, 2]
    tfam = coords[m][:, :, 1] * 100 + coords[m][:, :, 2]
    return d, y.astype(float), fam, tfam, r


def feats(so, sm, name):
    if name == 'lin':
        return np.stack([so, sm], -1)
    return np.stack([so, sm, so * so, sm * sm, so * sm], -1)


def fit(X, yb, w):
    """Ridge logistic regression on standardized features, damped Newton."""
    w = w / w.sum()
    mu = (w[:, None] * X).sum(0)
    sd = np.sqrt((w[:, None] * (X - mu) ** 2).sum(0))
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    pen = RIDGE * np.eye(Z.shape[1])
    pen[0, 0] = 0.0

    def obj(b):
        z = Z @ b
        return float((w * (np.logaddexp(0.0, z) - yb * z)).sum() + 0.5 * b @ pen @ b)

    beta, cur = np.zeros(Z.shape[1]), None
    cur = obj(beta)
    for _ in range(STEPS):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ beta, -35, 35)))
        grad = Z.T @ (w * (p - yb)) + pen @ beta
        hess = (Z * (w * p * (1 - p))[:, None]).T @ Z + pen + 1e-12 * np.eye(len(beta))
        step = np.linalg.solve(hess, grad)
        scale = 1.0
        while scale > 1e-6 and obj(beta - scale * step) > cur + 1e-15:
            scale /= 2
        beta = beta - scale * step
        new = obj(beta)
        if abs(cur - new) < 1e-13:
            cur = new
            break
        cur = new
    return mu, sd, beta


def rule_scores(so, sm, models):
    out = {'original': so, 'mixed': sm, 'mean': (so + sm) / 2, 'min': np.minimum(so, sm)}
    for name in ('lin', 'quad'):
        mu, sd, beta = models[name]
        out[name] = ((feats(so, sm, name) - mu) / sd) @ beta[1:] + beta[0]
    return out


def auc(pos, neg):
    v = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def exceed(values, cands):
    v = np.sort(values)
    return 1.0 - np.searchsorted(v, cands, side='right') / len(v)


def learn(zs, gg):
    """Thresholds from training negatives only; zs = list of (blocks, 8) arrays, one per training arm."""
    keys, q95, cell95 = np.unique(gg), -np.inf, -np.inf
    for z in zs:
        neg = z[:, 0::2]
        cands = np.unique(neg)
        cell = np.array([[exceed(neg[gg == k, b], cands) for b in range(4)] for k in keys])
        for curve in (cell[:, 1:].mean((0, 1)), cell[:, 0].mean(0)):
            q95 = max(q95, cands[np.nonzero(curve <= ALPHA + EPS)[0][0]])
        for f in range(len(keys)):
            for b in range(4):
                cell95 = max(cell95, cands[np.nonzero(cell[f, b] <= ALPHA + EPS)[0][0]])
    return float(q95), float(cell95)


def iv(v, idx):
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
    return [float(v.mean()), float(lo), float(hi)]


def contrast(v, idx):
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
    pos, neg = int((v > 1e-12).sum()), int((v < -1e-12).sum())
    n, k = pos + neg, max(pos, neg)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0
    return dict(estimate=float(v.mean()), low=float(lo), high=float(hi), families_positive=pos,
                families_negative=neg, families=int(len(v)), sign_test_p=float(p))


def run(x, g, tg, scheme, train_arms):
    keys = np.unique(g)
    F, nr = len(keys), len(RULES)
    A = np.full((F, 3, nr, 4), np.nan)
    R = {op: np.full((F, 3, nr, 2, 4), np.nan) for op in OPS}
    T = {op: np.full((F, nr), np.nan) for op in OPS}
    folds, coef = [], {'lin': [], 'quad': []}
    for i, key in enumerate(keys):
        test = g == key
        cal = ~(tg == key).any(1)
        if scheme == 'disjoint':
            cal &= ~np.isin(tg, np.unique(tg[test])).any(1)
        assert not (g[cal] == key).any() and not (tg[cal] == key).any()
        gc = g[cal]
        fams, inv, cnt = np.unique(gc, return_inverse=True, return_counts=True)
        seen = np.unique(tg[cal])
        folds.append(dict(family=int(key), training_families=int(len(fams)), training_blocks=int(cal.sum()),
                          test_blocks=int(test.sum()),
                          test_target_coordinate_in_training={c: float(np.isin(tg[test][:, 2 * b:2 * b + 2], seen).mean())
                                                              for b, c in enumerate(CONTEXTS)}))
        if len(fams) < 2:
            continue
        so, sm = x[cal][:, train_arms][:, :, 0, :], x[cal][:, train_arms][:, :, 1, :]
        yb = np.broadcast_to((np.arange(8) & 1).astype(float), so.shape).ravel()
        w = np.broadcast_to((1.0 / cnt[inv])[:, None, None], so.shape).ravel()
        models = {name: fit(feats(so, sm, name).reshape(len(yb), -1), yb, w) for name in ('lin', 'quad')}
        for name in coef:
            coef[name].append(models[name][2].tolist())
        zc = rule_scores(so, sm, models)
        zt = rule_scores(x[test][:, :, 0, :], x[test][:, :, 1, :], models)
        for j, rule in enumerate(RULES):
            T['q95'][i, j], T['cell95'][i, j] = learn([zc[rule][:, a] for a in range(len(train_arms))], gc)
            for a in range(3):
                z = zt[rule][:, a]
                A[i, a, j] = [auc(z[:, 2 * b + 1], z[:, 2 * b]) for b in range(4)]
                for op in OPS:
                    R[op][i, a, j, 0] = (z[:, 0::2] > T[op][i, j]).mean(0)
                    R[op][i, a, j, 1] = (z[:, 1::2] > T[op][i, j]).mean(0)
    return keys, A, R, T, folds, coef


def summarise(keys, A, R, T, folds, coef):
    ok = np.isfinite(A[:, 0, 0, 0])
    A, R, T = A[ok], {op: R[op][ok] for op in OPS}, {op: T[op][ok] for op in OPS}
    n = int(ok.sum())
    idx = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    out = dict(families_evaluated=keys[ok].tolist(), families_skipped=keys[~ok].tolist(), folds=folds,
               coefficients_standardized={k: dict(order=['intercept', 's_o', 's_m', 's_o^2', 's_m^2', 's_o*s_m'][:len(v[0])],
                                                  fold_mean=np.mean(v, 0).tolist(), fold_min=np.min(v, 0).tolist(),
                                                  fold_max=np.max(v, 0).tolist()) for k, v in coef.items()},
               rules={}, contrasts={})
    val = {}
    for j, rule in enumerate(RULES):
        out['rules'][rule] = dict(thresholds={op: [float(T[op][:, j].min()), float(T[op][:, j].max())] for op in OPS})
        for a, arm in enumerate(ARMS):
            v = val[rule, arm] = dict(auc_changed3=A[:, a, j, 1:].mean(1), auc_stable=A[:, a, j, 0])
            for op in OPS:
                v[op + '_fpr_changed3'], v[op + '_fpr_stable'] = R[op][:, a, j, 0, 1:].mean(1), R[op][:, a, j, 0, 0]
                v[op + '_tpr_changed3'], v[op + '_tpr_stable'] = R[op][:, a, j, 1, 1:].mean(1), R[op][:, a, j, 1, 0]
            rec = {k: iv(q, idx) for k, q in v.items()}
            for op in OPS:
                hi = max(rec[op + '_fpr_changed3'][2], rec[op + '_fpr_stable'][2])
                lo = max(rec[op + '_fpr_changed3'][1], rec[op + '_fpr_stable'][1])
                rec[op + '_verdict'] = 'CONTROLLED' if hi <= ALPHA + EPS else 'VIOLATED' if lo > ALPHA + EPS else 'INDETERMINATE'
                rec[op + '_floor_met'] = bool(rec[op + '_tpr_changed3'][0] >= FLOOR)
                rec[op + '_worst_family_fpr_stable'] = float(v[op + '_fpr_stable'].max())
                rec[op + '_worst_family_fpr_changed3'] = float(v[op + '_fpr_changed3'].max())
            out['rules'][rule][arm] = rec
    for hi_rule, lo_rule in (('quad', 'original'), ('quad', 'mixed'), ('quad', 'mean'), ('quad', 'min'), ('quad', 'lin'),
                             ('lin', 'original'), ('mean', 'original'), ('min', 'original')):
        out['contrasts'][hi_rule + '_minus_' + lo_rule] = {
            arm: {k: contrast(val[hi_rule, arm][k] - val[lo_rule, arm][k], idx) for k in val[hi_rule, arm]} for arm in ARMS}
    return out


def check_stored(root, s, fam, r):
    """Recompute the registered zero-cut rates and AUCs of the two scalar detectors; compare with summary.json."""
    ref = json.loads((root / 'summary.json').read_text())['all']
    worst = 0.0
    for q, view in enumerate(('native', 'uniform')):
        g = fam[r == q]
        keys = np.unique(g)
        assert keys.tolist() == ref[view]['families']
        for k, tag in enumerate(('original', 'mixed')):
            for a, arm in enumerate(ARMS):
                x = s[r == q][:, a, k]
                per = np.array([[[(x[g == key, 2 * b] > 0).mean(), (x[g == key, 2 * b + 1] > 0).mean(),
                                  auc(x[g == key, 2 * b + 1], x[g == key, 2 * b])] for b in range(4)] for key in keys])
                st = ref[view][tag][arm]
                worst = max(worst, np.abs(per[:, 1:].mean((0, 1)) - st['mean']).max(),
                            max(np.abs(per[:, b].mean(0) - st['backgrounds'][c]).max() for b, c in enumerate(CONTEXTS)))
    return float(worst)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--paths', type=Path, required=True)
    p.add_argument('--safeguard', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--verify', action='store_true')
    a = p.parse_args()
    here = Path(__file__).resolve().parent
    d, s, fam, tfam, r = load(a.paths)
    ans = dict(protocol_sha256=sha(here / 'PROTOCOL.md'), alpha=ALPHA, floor=FLOOR, draws=DRAWS, seed=SEED, ridge=RIDGE,
               inputs={f: sha(a.paths / f) for f in ('scores.npz', 'design.json', 'summary.json')},
               stored_summary_max_abs_difference=check_stored(a.paths, s, fam, r))
    assert ans['stored_summary_max_abs_difference'] < 1e-12
    sg = json.loads(a.safeguard.read_text())['paths']
    ans['scalar_hindsight_ceiling_DA'] = {view: {det: sg[view]['detectors'][det]['descriptive']['DA']['oracle_both']
                                                 for det in ('original', 'mixed')} for view in ('native', 'uniform')}
    for q, view in enumerate(('native', 'uniform')):
        use = r == q
        ans[view] = {name: summarise(*run(s[use], fam[use], tfam[use], name.split('_')[0], arms)) for name, arms in CONFIGS}
    # leak check: training statistics of fold 0 ignore the held-out family's scores
    use = r == 0
    x2 = s[use].copy()
    k0 = np.unique(fam[use])[0]
    x2[fam[use] == k0] += 100.0
    b1 = run(s[use], fam[use], tfam[use], 'strict', [1, 2])
    b2 = run(x2, fam[use], tfam[use], 'strict', [1, 2])
    assert b1[5]['quad'][0] == b2[5]['quad'][0] and all(b1[3][op][0].tolist() == b2[3][op][0].tolist() for op in OPS)
    ans['leak_check_fold0'] = True
    text = json.dumps(ans, indent=1, sort_keys=True, allow_nan=False) + '\n'
    if a.verify:
        assert json.loads(a.out.read_text()) == json.loads(text), 'stored results differ from recomputation'
        print('PASS: results reproduced; stored summary matched; leak check holds')
    else:
        a.out.write_text(text)
        print('wrote', a.out)


if __name__ == '__main__':
    main()
