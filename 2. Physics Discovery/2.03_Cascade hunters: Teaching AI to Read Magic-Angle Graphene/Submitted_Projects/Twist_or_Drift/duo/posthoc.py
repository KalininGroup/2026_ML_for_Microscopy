#!/usr/bin/env python3
"""Post hoc, labelled descriptive (written after the frozen run; NOT a deployable rule, optimistic by construction).

Hindsight joint ceiling on the reversed path DA: the quadratic joint is fitted on ALL families' DA observations with
their labels and scored on the same observations. If even this cannot separate, the two logits do not carry the information.
  python -I posthoc.py --paths <dir> --out posthoc.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import duo  # noqa: E402


def ceiling(z, g, keys):
    neg = z[:, 0::2]
    cands = np.unique(np.concatenate([neg.ravel(), [neg.min() - 1.0]]))
    cn = np.array([[duo.exceed(z[g == k, 2 * b], cands) for b in range(4)] for k in keys])
    cp = np.array([[duo.exceed(z[g == k, 2 * b + 1], cands) for b in range(4)] for k in keys])
    ok = (cn[:, 1:].mean((0, 1)) <= duo.ALPHA + duo.EPS) & (cn[:, 0].mean(0) <= duo.ALPHA + duo.EPS)
    j = int(np.nonzero(ok)[0][0])
    return dict(tpr_changed3=float(cp[:, 1:, j].mean()), tpr_stable=float(cp[:, 0, j].mean()),
                fpr_changed3=float(cn[:, 1:, j].mean()), fpr_stable=float(cn[:, 0, j].mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--paths', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    d, s, fam, tfam, r = duo.load(a.paths)
    out = {}
    for q, view in enumerate(('native', 'uniform')):
        x, g = s[r == q], fam[r == q]
        keys, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
        so, sm = x[:, 2, 0, :], x[:, 2, 1, :]                       # arm DA
        yb = np.broadcast_to((np.arange(8) & 1).astype(float), so.shape)
        w = np.broadcast_to((1.0 / cnt[inv])[:, None], so.shape)
        rec = out[view] = {}
        for tag, cols in (('fit_all_contexts', slice(0, 8)), ('fit_stable_only', slice(0, 2))):
            models = {n: duo.fit(duo.feats(so[:, cols], sm[:, cols], n).reshape(yb[:, cols].size, -1),
                                 yb[:, cols].ravel(), w[:, cols].ravel()) for n in ('lin', 'quad')}
            z = duo.rule_scores(so, sm, models)
            rec[tag] = {rule: dict(auc_stable=float(np.mean([duo.auc(z[rule][g == k, 1], z[rule][g == k, 0]) for k in keys])),
                                   auc_changed3=float(np.mean([[duo.auc(z[rule][g == k, 2 * b + 1], z[rule][g == k, 2 * b])
                                                                for b in (1, 2, 3)] for k in keys])),
                                   hindsight_cut=ceiling(z[rule], g, keys)) for rule in duo.RULES}
        cor = lambda u, v: float(np.mean([np.corrcoef(u[g == k], v[g == k])[0, 1] for k in keys]))
        rec['pearson_original_vs_mixed_DA'] = {c + ('_pos' if lab else '_neg'): cor(so[:, 2 * b + lab], sm[:, 2 * b + lab])
                                               for b, c in enumerate(duo.CONTEXTS) for lab in (0, 1)}
        u0o, u0m = x[:, 1, 0, :], x[:, 1, 1, :]
        rec['mean_shift_DA_minus_U0_stable'] = dict(original_neg=float((so[:, 0] - u0o[:, 0]).mean()), mixed_neg=float((sm[:, 0] - u0m[:, 0]).mean()),
                                                    original_pos=float((so[:, 1] - u0o[:, 1]).mean()), mixed_pos=float((sm[:, 1] - u0m[:, 1]).mean()),
                                                    difference_o_minus_m_neg_DA=float((so[:, 0] - sm[:, 0]).mean()),
                                                    difference_o_minus_m_pos_DA=float((so[:, 1] - sm[:, 1]).mean()),
                                                    difference_o_minus_m_neg_DA_sd=float((so[:, 0] - sm[:, 0]).std()),
                                                    difference_o_minus_m_pos_DA_sd=float((so[:, 1] - sm[:, 1]).std()))
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True, allow_nan=False) + '\n')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
