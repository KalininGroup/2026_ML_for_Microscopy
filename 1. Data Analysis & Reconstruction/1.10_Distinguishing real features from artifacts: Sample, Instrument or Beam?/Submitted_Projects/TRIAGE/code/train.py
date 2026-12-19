"""Compute features, train the final LR on the 300 sim cases, save the model, score the 30 organizer dev cases.

    python code/train.py              # uses cached features in features/ if present (fast)
    python code/train.py --recompute  # recompute all features from the .npz series (~1-3 min on 4 cores)
    python code/train.py --cv         # also redo the 5-fold sim CV (averaged over 3 random splits) that picked L2 = 3

Run from the package root. Writes model/lr_model.joblib, model/lr_model.json, results/dev_predictions.csv,
results/test_predictions.csv, results/dev_scores.txt.
"""
import argparse, csv, sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'code'))
import features as F
from model import C, LRModel, macro, official, prf

D = ROOT / 'data'
SETS = {   # name: (data dir, labels csv, split filter)
    'sim_NF1': (D / 'sim_NF1', D / 'sim_NF1' / 'dev_labels.csv', 'all'),
    'sim_NF2': (D / 'sim_NF2', D / 'sim_NF2' / 'labels.csv', 'all'),
    'organizer_dev': (D / 'organizer', D / 'organizer' / 'dev_labels.csv', 'dev'),
    'organizer_test': (D / 'organizer', None, 'test'),
}


def get_features(recompute):
    (ROOT / 'features').mkdir(exist_ok=True); out = {}
    for name, (d, lab, split) in SETS.items():
        p = ROOT / 'features' / f'{name}.csv'
        if recompute or not p.exists():
            print('computing features for', name, flush=True); F.write_csv(F.compute(d, lab, split), p)
        out[name] = F.read_csv(p)
    return out


def write_preds(path, rows, pred, P, m):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case', 'specimen', 'true', 'pred', 'ok', 'p_sample', 'p_instrument', 'p_beam', 'phase_resid_scaled'])
        for r, p, q in zip(rows, pred, P):
            w.writerow([r['case'], r['specimen'], r['origin'], p, (p == r['origin']) if r['origin'] else '',
                        *[f'{v:.3f}' for v in q], f"{r['phase_resid'] / m.phase_refs[r['specimen']]:.2f}"])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--recompute', action='store_true'); ap.add_argument('--cv', action='store_true')
    ap.add_argument('--l2', type=float, default=3.0); a = ap.parse_args()
    fs = get_features(a.recompute)
    sim = fs['sim_NF1'] + fs['sim_NF2']; dev = fs['organizer_dev']; test = fs['organizer_test']
    print(f'train: {len(sim)} sim cases | dev: {len(dev)} organizer cases | test: {len(test)} organizer cases (no labels)')

    if a.cv:   # how L2 was chosen: 5-fold stratified CV on sim only, macro-F1 averaged over 3 random splits (ties -> stronger penalty)
        from sklearn.model_selection import StratifiedKFold
        ys = np.array([r['origin'] for r in sim]); res = {}
        for l2 in [0.01, 0.1, 0.3, 1, 3, 10, 30, 100]:
            f1 = []
            for seed in (0, 1, 2):
                cv = np.empty(len(sim), dtype=object)
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(sim)), ys):
                    cv[te] = LRModel(l2).fit([sim[i] for i in tr]).predict([sim[i] for i in te])[0]
                f1.append(macro(list(ys), list(cv)))
            res[l2] = float(np.mean(f1)); print(f'  L2={l2:<5} sim 5-fold CV macro-F1 (mean of 3 splits) {res[l2]:.3f}  splits {np.round(f1, 3).tolist()}')
        print('  best by sim CV:', max(res, key=lambda l: (round(res[l], 3), l)))

    m = LRModel(a.l2).fit(sim)
    (ROOT / 'model').mkdir(exist_ok=True)
    joblib.dump(m, ROOT / 'model' / 'lr_model.joblib')
    m.to_json(ROOT / 'model' / 'lr_model.json', extra=dict(trained_on='300 sim cases: data/sim_NF1 (100) + data/sim_NF2 (200)'))

    pred, P = m.predict(dev); y = [r['origin'] for r in dev]
    (ROOT / 'results').mkdir(exist_ok=True)
    write_preds(ROOT / 'results' / 'dev_predictions.csv', dev, pred, P, m)
    tp, TP = m.predict(test); write_preds(ROOT / 'results' / 'test_predictions.csv', test, tp, TP, m)
    with open(ROOT / 'results' / 'test_submission.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['case', 'origin']); w.writerows((r['case'], p) for r, p in zip(test, tp))
    pc = prf(y, pred)
    lines = [f'Organizer dev: {sum(p == t for p, t in zip(pred, y))}/{len(y)} right | macro-F1 {macro(y, pred):.3f} | '
             f'official-style {official(dev, pred):.1f}',
             'per class (precision / recall / F1): ' + ' | '.join(f'{k} {v[0]:.2f}/{v[1]:.2f}/{v[2]:.2f}' for k, v in pc.items()),
             'confusion (rows true, cols pred: sample, instrument, beam): '
             + str([[sum(t == a and p == b for t, p in zip(y, pred)) for b in C] for a in C]),
             'wrong: ' + ', '.join(f"{r['case']} ({r['specimen']}, true {r['origin']}, pred {p})" for r, p in zip(dev, pred) if p != r['origin'])]
    print('\n'.join(lines)); (ROOT / 'results' / 'dev_scores.txt').write_text('\n'.join(lines) + '\n')
