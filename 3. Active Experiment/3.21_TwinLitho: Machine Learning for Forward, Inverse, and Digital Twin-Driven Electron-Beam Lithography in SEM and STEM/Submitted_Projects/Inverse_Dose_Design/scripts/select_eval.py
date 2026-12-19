"""Choose the feature-size switch on validation data, then test it once, sealed.

  python scripts/select_eval.py validate   # writes results/select_choice.json
  python scripts/select_eval.py test       # runs once on new layouts and new errors

Why: on the robust planner's sealed test, the robust plan lost accuracy on the
tiniest dots on a perfect beam (1.00 -> 0.94). That observation came from a
test set, so this script uses fresh data for both stages:
  validation  layouts 16000-16003 (32 layouts), lab-error RNG seed 5
  test        layouts 17000-17001 (16 layouts), lab-error RNG seed 6
The robust planner's own settings stay frozen (results/robust_choice.json).

Selection rule, fixed before validation was run: among thresholds
THRESHOLDS (nm; 0 = always robust, inf = never), pick the one with the
highest mean of (IoU on a perfect beam, mean IoU under random lab errors),
averaged over validation layouts. Ties go to the smaller threshold (more
robust). Lab errors are those of scripts/robust_eval.py, scored by the
independent simulator in scripts/stress_test.py.

Outcome: validation froze threshold 0 (always robust), which is the existing
robust planner, so the test stage was not run and seeds 17000+ stay unused.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from tli import v2  # noqa: E402
from tli.robust import robust_inverse  # noqa: E402
from tli.select import feature_size_nm, switched_inverse  # noqa: E402
from robust_eval import cases, lab_error, nominal_plan, write, table  # noqa: E402
from stress_test import Truth, SCENARIOS, NOISY, process_window  # noqa: E402

tw = v2.tw
ROBUST = json.loads((ROOT / 'results' / 'robust_choice.json').read_text())
CHOICE = ROOT / 'results' / 'select_choice.json'
THRESHOLDS = [0.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, math.inf]


def run(methods, layout_seed, n, err_seed, trials=6, scenarios=False):
    rng = np.random.default_rng(err_seed)
    rows = []
    for fam, sd, t in cases(layout_seed, n):
        s = tw.Settings.preset('SEM', 'PMMA/Si', seed=sd)
        errs = [lab_error(rng) for _ in range(trials)]
        for name, plan in methods.items():
            t0 = time.perf_counter()
            d = plan(s, t)
            ms = 1e3 * (time.perf_counter() - t0)
            lab = [v2.iou(Truth(s, **e).develop(d), t) for e in errs]
            row = dict(family=fam, seed=sd, feature_nm=round(feature_size_nm(t), 2), method=name,
                       ms=round(ms), nominal=v2.iou(Truth(s).develop(d), t),
                       lab_mean=float(np.mean(lab)), lab_worst=float(np.min(lab)),
                       window=process_window(Truth(s), d, t))
            if scenarios:
                for sc, kw in SCENARIOS.items():
                    draws = range(3) if sc in NOISY else range(1)
                    row[sc] = float(np.mean([v2.iou(Truth(s, seed=r, **kw).develop(d), t) for r in draws]))
            rows.append(row)
        print('done', fam, sd, flush=True)
    return rows


def validate():
    methods = {'nominal': nominal_plan, 'robust': lambda s, t: robust_inverse(s, t, **ROBUST)[0]}
    rows = run(methods, layout_seed=16000, n=4, err_seed=5)
    write(ROOT / 'results' / 'select_validation.csv', rows)
    by = {(r['family'], r['seed'], r['method']): r for r in rows}
    keys = sorted({(r['family'], r['seed'], r['feature_nm']) for r in rows})
    scores = {}
    print(f'{"threshold nm":>13s} {"robust used":>12s} {"perfect":>8s} {"lab mean":>9s} {"lab worst":>10s} {"score":>7s}')
    for th in THRESHOLDS:
        pick = [by[(f, sd, 'robust' if w >= th else 'nominal')] for f, sd, w in keys]
        nom, lab, worst = (np.mean([p[k] for p in pick]) for k in ('nominal', 'lab_mean', 'lab_worst'))
        scores[th] = (nom + lab) / 2
        used = sum(w >= th for _, _, w in keys)
        print(f'{th:13.1f} {used:>9d}/{len(keys)} {nom:8.3f} {lab:9.3f} {worst:10.3f} {scores[th]:7.3f}')
    best = max(THRESHOLDS, key=lambda th: (round(scores[th], 6), -th))
    CHOICE.write_text(json.dumps(dict(threshold_nm=best, robust=ROBUST), indent=1))
    print('frozen choice:', best)


def test():
    if not CHOICE.exists():
        raise SystemExit('Run "validate" first: the test stage only uses a frozen choice.')
    c = json.loads(CHOICE.read_text())
    methods = {
        'Host v2 inverse': lambda s, t: tw.Model(s).inverse(t),
        'nominal (ours)': nominal_plan,
        'robust (ours)': lambda s, t: robust_inverse(s, t, **c['robust'])[0],
        f'switch at {c["threshold_nm"]} nm (frozen)':
            lambda s, t: switched_inverse(s, t, c['threshold_nm'], c['robust'])[0],
    }
    rows = run(methods, layout_seed=17000, n=2, err_seed=6, scenarios=True)
    write(ROOT / 'results' / 'select_test.csv', rows)
    table(rows, ['nominal', 'lab_mean', 'lab_worst', 'window', 'ms'])
    print()
    table(rows, list(SCENARIOS))


if __name__ == '__main__':
    {'validate': validate, 'test': test}[sys.argv[1]]()
