"""Closed loop (calibrate, then plan) under hidden drift and lab errors, sealed.

  python scripts/closedloop_eval.py validate   # picks a variant; writes results/closedloop_choice.json
  python scripts/closedloop_eval.py test       # runs once on new layouts and new errors

Lab errors are those of robust_eval.py plus an unknown whole-pixel drift on
top of the nominal one (dx +-2..3 px, dy +-2 px), which no open-loop planner
can absorb. Each trial is a new "machine": the closed-loop planners print the
two calibration patterns on it, fit, and re-plan; the open-loop planners plan
once per layout without looking. Everything is scored by the independent FFT
simulator. Validation: layouts 14000+, RNG seed 3. Test: layouts 15000+, RNG
seed 4. The test refuses to run without a frozen choice and tunes nothing.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from tli import v2, closedloop  # noqa: E402
from tli.robust import robust_inverse  # noqa: E402
from robust_eval import cases, lab_error  # noqa: E402
from stress_test import Truth, process_window  # noqa: E402

tw = v2.tw
CHOICE = ROOT / 'results' / 'closedloop_choice.json'
ROBUST_CHOICE = ROOT / 'results' / 'robust_choice.json'
VARIANTS = {'calibrated, nominal plan': None, 'calibrated, robust narrow': 'narrow',
            'calibrated, robust wide': 'wide'}


def machine(rng):
    e = lab_error(rng)
    ddx, ddy = int(rng.integers(-2, 4)), int(rng.integers(-2, 3))
    e['sub'] = (e['sub'][0] + ddx, e['sub'][1] + ddy)
    return e


def run(open_loop, closed_loop, layout_seed, err_seed, trials=4):
    rng = np.random.default_rng(err_seed)
    rows = []
    for fam, sd, t in cases(layout_seed):
        s = tw.Settings.preset('SEM', 'PMMA/Si', seed=sd)
        machines = [Truth(s, **machine(rng)) for _ in range(trials)]
        res = {}
        for name, planner in open_loop.items():
            t0 = time.perf_counter()
            d = planner(s, t)
            ms = 1e3 * (time.perf_counter() - t0)
            res[name] = ([v2.iou(m.develop(d), t) for m in machines], ms)
        for name, prior in closed_loop.items():
            ious, ms = [], []
            for m in machines:
                t0 = time.perf_counter()
                d, _ = closedloop.plan(s, t, m.develop, robust=prior)
                ms.append(1e3 * (time.perf_counter() - t0))
                ious.append(v2.iou(m.develop(d), t))
            res[name] = (ious, float(np.mean(ms)))
        for name, (ious, ms) in res.items():
            rows.append(dict(family=fam, seed=sd, method=name, ms=round(ms), mean=float(np.mean(ious)),
                             worst=float(np.min(ious))))
        print('done', fam, sd, flush=True)
    return rows


def report(rows, path):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{"method":40s}{"mean IoU":>10s}{"worst":>10s}{"ms":>10s}')
    for m in dict.fromkeys(r['method'] for r in rows):
        sel = [r for r in rows if r['method'] == m]
        print(f'{m:40s}' + ''.join(f'{np.mean([r[k] for r in sel]):10.3f}' for k in ('mean', 'worst'))
              + f'{np.mean([r["ms"] for r in sel]):10.0f}')


def validate():
    rows = run({}, VARIANTS, layout_seed=14000, err_seed=3)
    report(rows, ROOT / 'results' / 'closedloop_validation.csv')
    best = max(VARIANTS, key=lambda v: np.mean([r['mean'] for r in rows if r['method'] == v]))
    CHOICE.write_text(json.dumps(dict(name=best, prior=VARIANTS[best]), indent=1))
    print('frozen choice:', best)


def test():
    if not CHOICE.exists():
        raise SystemExit('Run "validate" first: the test stage only uses a frozen choice.')
    c = json.loads(CHOICE.read_text())
    rc = json.loads(ROBUST_CHOICE.read_text())
    open_loop = {
        'Host v2 inverse': lambda s, t: tw.Model(s).inverse(t),
        'ours, nominal (open loop)': lambda s, t: v2.margin_inverse([v2.V2Sim(s)], t)[0],
        'ours, robust (open loop)': lambda s, t: robust_inverse(s, t, **rc)[0],
    }
    rows = run(open_loop, {c['name'] + ' (frozen)': c['prior']}, layout_seed=15000, err_seed=4)
    report(rows, ROOT / 'results' / 'closedloop_test.csv')


if __name__ == '__main__':
    {'validate': validate, 'test': test}[sys.argv[1]]()
