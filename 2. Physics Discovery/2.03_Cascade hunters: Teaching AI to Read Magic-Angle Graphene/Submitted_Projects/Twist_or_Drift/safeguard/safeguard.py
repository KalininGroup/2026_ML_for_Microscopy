#!/usr/bin/env python3
"""Fixed-threshold safeguard audit for angle false calls. See PROTOCOL.md.

Usage (CPU, numpy + stdlib only; inputs are read in place, never copied):
  python -I safeguard.py --paths <dir> --third <dir> --out results.json
  python -I safeguard.py --paths <dir> --third <dir> --out results.json --verify
Each <dir> holds the benchmark's scores.npz, design.json and summary.json.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ALPHA, FLOOR, DRAWS = 0.05, 0.50, 20000
BITS = (np.arange(8)[:, None] >> np.arange(3)[None, :]) & 1
CONTEXTS = ('stable', 'epsilon', 'hopping', 'both')
EPS = 1e-12


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(root, kind):
    """Return design, S[n, arm, detector, 8], detector names, families, target families, renderer."""
    d = json.loads((root / 'design.json').read_text())
    with np.load(root / 'scores.npz', allow_pickle=False) as t:
        y, m, src, r, h, rep = (t[k] for k in ('score', 'material', 'origin', 'render', 'drift', 'rep'))
    coords, n = np.array(d['labels']), len(src)
    assert np.isfinite(y).all() and n == 6 * 8 * len(d['source'])
    assert np.array_equal(coords[src], coords[m[:, 0]])
    assert np.all(abs(coords[m] - coords[src][:, None, :]) == BITS * [2, 20, 10])
    assert np.unique(((src * 6 + rep) * 4 + h) * 2 + r).size == n
    if kind == 'paths':
        assert y.shape == (n, 3, 2, 8) and d['arms'] == ['UA', 'U0', 'DA']
        s, dets = y.astype(float), ['original', 'mixed']
    else:
        assert y.shape == (n, 3, 3, 8, 3) and d['arms'] == ['LMF', 'HF2', 'HF']
        assert d['classifiers'] == ['frozen', 'mixed', 'only']
        a = y[..., 0].astype(float)                      # angle logit
        s, dets = np.concatenate([a, a.mean(2, keepdims=True)], 2), ['frozen', 'mixed', 'only', 'pooled']
    fam = coords[src, 1] * 100 + coords[src, 2]
    tfam = coords[m][:, :, 1] * 100 + coords[m][:, :, 2]
    return d, s, dets, fam, tfam, r


def rates(x, g, keys, t):
    """Per family and context: fraction of negatives / positives with score > t (t scalar or per family)."""
    fpr, tpr = np.empty((len(keys), 4)), np.empty((len(keys), 4))
    for i, key in enumerate(keys):
        q = x[g == key]
        cut = t[i] if np.ndim(t) else t
        fpr[i], tpr[i] = (q[:, 0::2] > cut).mean(0), (q[:, 1::2] > cut).mean(0)
    return fpr, tpr


def exceed(values, cands):
    """Fraction of values strictly above each candidate."""
    v = np.sort(values)
    return 1.0 - np.searchsorted(v, cands, side='right') / len(v)


def learn(xs, g, cal):
    """Thresholds from calibration negatives only. xs: list of (n, 8) arrays, one per familiar arm."""
    keys = np.unique(g[cal])
    q95 = cell95 = maxneg = -np.inf
    for x in xs:
        neg = x[cal][:, 0::2]
        gg = g[cal]
        cands = np.unique(neg)
        cell = np.array([[exceed(neg[gg == k, b], cands) for b in range(4)] for k in keys])   # (F, 4, C)
        for curve in (cell[:, 1:].mean((0, 1)), cell[:, 0].mean(0)):
            q95 = max(q95, cands[np.nonzero(curve <= ALPHA + EPS)[0][0]])
        for f in range(len(keys)):
            for b in range(4):
                cell95 = max(cell95, cands[np.nonzero(cell[f, b] <= ALPHA + EPS)[0][0]])
        maxneg = max(maxneg, neg.max())
    assert maxneg >= cell95 >= q95
    return dict(q95=float(q95), cell95=float(cell95), maxneg=float(maxneg))


def interval(v, idx):
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
    return [float(v.mean()), float(lo), float(hi)]


def endpoint(x, g, keys, t, idx):
    fpr, tpr = rates(x, g, keys, t)
    out = dict(fpr_changed3=interval(fpr[:, 1:].mean(1), idx), fpr_stable=interval(fpr[:, 0], idx),
               tpr_changed3=interval(tpr[:, 1:].mean(1), idx), tpr_stable=interval(tpr[:, 0], idx),
               fpr_worst_cell=float(fpr.max()), fpr_worst_family_changed3=float(fpr[:, 1:].mean(1).max()))
    hi = max(out['fpr_changed3'][2], out['fpr_stable'][2])
    lo = max(out['fpr_changed3'][1], out['fpr_stable'][1])
    out['verdict'] = 'CONTROLLED' if hi <= ALPHA + EPS else 'VIOLATED' if lo > ALPHA + EPS else 'INDETERMINATE'
    out['floor_met'] = bool(out['tpr_changed3'][0] >= FLOOR)
    out['controlled_and_floor'] = bool(out['verdict'] == 'CONTROLLED' and out['floor_met'])
    return out


def oracle(x, g, keys, idx, others):
    """Descriptive bounds using labels of the whole evaluation set. Not deployable rules."""
    neg = x[:, 0::2]
    cands = np.unique(np.concatenate([neg.ravel(), [neg.min() - 1.0]]))
    cn = np.array([[exceed(x[g == k, 2 * b], cands) for b in range(4)] for k in keys])        # (F, 4, C)
    cp = np.array([[exceed(x[g == k, 2 * b + 1], cands) for b in range(4)] for k in keys])
    c3, st, tp = cn[:, 1:].mean(1), cn[:, 0], cp[:, 1:].mean(1)                               # (F, C)
    out = {}
    for name, ok in (('oracle_both', (c3.mean(0) <= ALPHA + EPS) & (st.mean(0) <= ALPHA + EPS)),
                     ('oracle_changed3', c3.mean(0) <= ALPHA + EPS)):
        j = int(np.nonzero(ok)[0][0])
        rec = dict(threshold=float(cands[j]), fpr_changed3=float(c3[:, j].mean()), fpr_stable=float(st[:, j].mean()),
                   tpr_changed3=float(tp[:, j].mean()), tpr_stable=float(cp[:, 0, j].mean()))
        rec['same_cut_on_other_arms'] = {}
        for arm, xo in others.items():
            f2, t2 = rates(xo, g, keys, cands[j])
            rec['same_cut_on_other_arms'][arm] = dict(fpr_changed3=float(f2[:, 1:].mean()), fpr_stable=float(f2[:, 0].mean()),
                                                      tpr_changed3=float(t2[:, 1:].mean()))
        rec['floor_met'] = bool(rec['tpr_changed3'] >= FLOOR)
        out[name] = rec
    # bootstrap with the cut re-optimised inside every draw, 2001-point grid
    sel = np.unique(np.round(np.linspace(0, len(cands) - 1, 2001)).astype(int))
    w = np.stack([np.bincount(row, minlength=len(keys)) for row in idx]) / len(keys)          # (DRAWS, F)
    best = {'oracle_both': [], 'oracle_changed3': []}
    for part in np.array_split(np.arange(len(w)), 20):
        a, b, c = w[part] @ c3[:, sel], w[part] @ st[:, sel], w[part] @ tp[:, sel]
        for name, ok in (('oracle_both', (a <= ALPHA + EPS) & (b <= ALPHA + EPS)), ('oracle_changed3', a <= ALPHA + EPS)):
            best[name].append(c[np.arange(len(part)), ok.argmax(1)])
    for name in best:
        lo, hi = np.percentile(np.concatenate(best[name]), [2.5, 97.5])
        out[name]['tpr_changed3_reoptimised_interval'] = [float(lo), float(hi)]
    # band lo < score <= hi on a 1001-point grid (optimistic, point value only)
    sel = np.unique(np.round(np.linspace(0, len(cands) - 1, 1000)).astype(int))
    a, b, c = (np.append(v[:, sel].mean(0), 0.0) for v in (c3, st, tp))                        # last = +inf
    fa, fb, tc = a[:, None] - a[None, :], b[:, None] - b[None, :], c[:, None] - c[None, :]     # [lo, hi]
    tc = np.where((fa <= ALPHA + EPS) & (fb <= ALPHA + EPS) & (np.arange(len(a))[:, None] < np.arange(len(a))[None, :]), tc, -1.0)
    i, j = np.unravel_index(tc.argmax(), tc.shape)
    grid = np.append(cands[sel], np.inf)
    out['oracle_band'] = dict(lo=float(grid[i]), hi=(None if j == len(grid) - 1 else float(grid[j])),
                              fpr_changed3=float(fa[i, j]), fpr_stable=float(fb[i, j]), tpr_changed3=float(tc[i, j]),
                              floor_met=bool(tc[i, j] >= FLOOR))
    return out


def analyse(root, kind):
    d, s, dets, fam, tfam, r = load(root, kind)
    arms = d['arms']
    unseen = 'DA' if kind == 'paths' else 'HF'
    familiar = (dict(original=['U0'], mixed=['U0']) if kind == 'paths' else
                dict(frozen=['LMF'], mixed=['LMF', 'HF2'], only=['HF2'], pooled=['LMF', 'HF2']))
    out = dict(kind=kind, arms=arms, unseen=unseen, familiar=familiar, blocks=int(len(fam)),
               inputs={f: sha(root / f) for f in ('scores.npz', 'design.json', 'summary.json')})
    for q, view in enumerate(('native', 'uniform')):
        use = r == q
        g, tg, keys = fam[use], tfam[use], np.unique(fam[use])
        idx = np.random.default_rng(918301 if kind == 'paths' else 918302).integers(len(keys), size=(DRAWS, len(keys)))
        res = out[view] = dict(families=keys.tolist(), blocks=int(use.sum()), detectors={})
        for k, det in enumerate(dets):
            x = {arm: s[use][:, a, k] for a, arm in enumerate(arms)}
            cal_x = [x[arm] for arm in familiar[det]]
            rec = res['detectors'][det] = dict(rules={}, strict={}, thresholds={})
            for scheme in ('rules', 'strict'):
                folds = []
                for key in keys:
                    cal = (g != key) if scheme == 'rules' else ~(tg == key).any(1)
                    assert cal.sum() > 0 and not (g[cal] == key).any()
                    folds.append(dict(learn(cal_x, g, cal), families=int(np.unique(g[cal]).size), blocks=int(cal.sum())))
                cuts = {name: np.array([f[name] for f in folds]) for name in ('q95', 'cell95', 'maxneg')}
                cuts['zero'] = 0.0
                if kind == 'paths' and det == 'original':
                    cuts['safer'] = float(d['thresholds']['safer'])
                if scheme == 'strict':
                    cuts = {n: v for n, v in cuts.items() if n in ('q95', 'cell95', 'maxneg')}
                rec['thresholds'][scheme] = {n: (np.asarray(v).tolist()) for n, v in cuts.items()}
                rec['thresholds'][scheme + '_calibration'] = [[f['families'], f['blocks']] for f in folds]
                for name, t in cuts.items():
                    rec[scheme][name] = {arm: endpoint(x[arm], g, keys, t, idx) for arm in arms}
            rec['descriptive'] = {arm: oracle(x[arm], g, keys, idx, {o: x[o] for o in arms if o != arm}) for arm in arms}
            # leak checks: thresholds ignore the held-out family and every non-familiar arm
            probe = [v.copy() for v in cal_x]
            for v in probe:
                v[g == keys[0]] += 100.0
            assert learn(probe, g, g != keys[0]) == learn(cal_x, g, g != keys[0])
        # REMEDY is defined on the unseen arm only (PROTOCOL.md, Part 3)
        tested = [(det, scheme, name, v[unseen]) for det, rec in res['detectors'].items()
                  for scheme in ('rules', 'strict') for name, v in rec[scheme].items()]
        res['rules_tested_on_unseen'] = len(tested)
        res['remedy_on_unseen'] = sorted(f'{a}/{b}/{c}' for a, b, c, v in tested if v['controlled_and_floor'])
        res['controlled_on_unseen'] = sorted(f'{a}/{b}/{c}' for a, b, c, v in tested if v['verdict'] == 'CONTROLLED')
    return out, d, s, fam, r


def part1(root, d, s, fam, r):
    """Independent recomputation of the registered primary risk (paths, original detector, cut 0, native)."""
    ref = json.loads((root / 'summary.json').read_text())['all']['native']
    use = r == 0
    g, keys = fam[use], np.unique(fam[use])
    assert keys.tolist() == ref['families'] and len(keys) == 11
    chosen = np.random.default_rng(912731).integers(len(keys), size=(20000, len(keys)))
    out = {}
    for k, (tag, cut) in enumerate((('original', 0.0), ('mixed', 0.0))):
        tab = out[tag] = {}
        fam_rates = {}
        for a, arm in enumerate(d['arms']):
            fpr, tpr = rates(s[use][:, a, k], g, keys, cut)
            fam_rates[arm] = fpr
            tab[arm] = dict(fpr_changed3=float(fpr[:, 1:].mean()), fpr_stable=float(fpr[:, 0].mean()),
                            fpr_by_context=dict(zip(CONTEXTS, fpr.mean(0).tolist())),
                            tpr_changed3=float(tpr[:, 1:].mean()), tpr_stable=float(tpr[:, 0].mean()))
            stored = ref[tag][arm]
            assert abs(tab[arm]['fpr_changed3'] - stored['mean'][0]) < 1e-12
            assert abs(tab[arm]['tpr_changed3'] - stored['mean'][1]) < 1e-12
            for i, c in enumerate(CONTEXTS):
                assert abs(fpr[:, i].mean() - stored['backgrounds'][c][0]) < 1e-12
        for label, col in (('changed3', slice(1, 4)), ('stable', slice(0, 1))):
            delta = fam_rates['DA'][:, col].mean(1) - fam_rates['U0'][:, col].mean(1)
            lo, hi = np.percentile(delta[chosen].mean(1), [2.5, 97.5])
            tab['DA_minus_U0_' + label] = dict(estimate=float(delta.mean()), low=float(lo), high=float(hi),
                                               families_positive=int((delta > 0).sum()), families=len(delta))
        stored = ref[tag]['change']
        mine = tab['DA_minus_U0_changed3']
        assert max(abs(mine['estimate'] - stored['estimate'][0]), abs(mine['low'] - stored['low'][0]),
                   abs(mine['high'] - stored['high'][0])) < 1e-12
    fpr, tpr = rates(s[use][:, 2, 0], g, keys, float(d['thresholds']['safer']))
    assert abs(fpr[:, 1:].mean() - ref['safer']['DA']['mean'][0]) < 1e-12
    out['matches_stored_summary'] = True
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--paths', type=Path, required=True)
    p.add_argument('--third', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--verify', action='store_true')
    a = p.parse_args()
    here = Path(__file__).resolve().parent
    answer = dict(protocol_sha256=sha(here / 'PROTOCOL.md'), alpha=ALPHA, floor=FLOOR, draws=DRAWS)
    res, d, s, fam, r = analyse(a.paths, 'paths')
    res['part1'] = part1(a.paths, d, s, fam, r)
    answer['paths'] = res
    answer['third'] = analyse(a.third, 'third')[0]
    text = json.dumps(answer, indent=1, sort_keys=True, allow_nan=False) + '\n'
    if a.verify:
        assert json.loads(a.out.read_text()) == json.loads(text), 'stored results differ from recomputation'
        print('PASS: stored results reproduced; primary risk matches the registered summary; leak checks hold')
    else:
        a.out.write_text(text)
        print('wrote', a.out)


if __name__ == '__main__':
    main()
