"""Choose the robust planner on validation data, then test it once, sealed.

  python scripts/robust_eval.py validate   # tunes; writes results/robust_choice.json
  python scripts/robust_eval.py test       # runs once on new layouts and new errors

Validation and test use different layouts (seeds 12000+ vs 13000+) and
different random lab errors (RNG seeds 1 vs 2), drawn from the same "lab
error" distribution below. The planner never sees these errors: it only knows
its own gain/blur grid (tli/robust.py). The test stage refuses to run until a
choice has been frozen, and it does not tune anything.

Lab errors, each drawn independently per trial:
  gain        uniform 0.90 .. 1.10
  blur scale  uniform 0.90 .. 1.30
  sub-pixel drift  uniform -0.5 .. 0.5 px in x and y
  shot noise  uniform 0 .. 5 %
  resist      uniform 0 .. 3 %
  diffusion   uniform 0 .. 0.5 nm
  PSF tail    uniform 0 .. 8 % at 4 nm
They are scored by the independent FFT simulator in stress_test.py.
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
from tli import v2  # noqa: E402
from tli.robust import robust_inverse  # noqa: E402
from external_eval import novel_shape  # noqa: E402
from stress_test import Truth, SCENARIOS, NOISY, process_window  # noqa: E402

tw = v2.tw
CHOICE = ROOT / 'results' / 'robust_choice.json'
CONFIGS = [dict(prior=p, agg=a, margin=m)
           for p in ('narrow', 'wide') for a in ('mean', 'worst') for m in (0.10, 0.15)]


def lab_error(rng):
    return dict(gain=rng.uniform(.9, 1.1), core_scale=rng.uniform(.9, 1.3),
                sub=tuple(rng.uniform(-.5, .5, 2)), shot=rng.uniform(0, .05),
                resist=rng.uniform(0, .03), diffusion=rng.uniform(0, .5),
                tail=(rng.uniform(0, .08), 4.0), seed=int(rng.integers(1 << 30)))


def cases(seed0, n=2):
    out = []
    for fam in ('lines', 'dots', 'rings', 'bowtie'):
        out += [(fam, sd, tw.layout(fam, sd)) for sd in range(seed0, seed0 + n)]
    for fam in ('cross', 'lbend', 'letters', 'polygon'):
        out += [(fam, sd, novel_shape(fam, sd)) for sd in range(seed0, seed0 + n)]
    return [c for c in out if c[2].sum() > 0]


def nominal_plan(s, t):
    return v2.margin_inverse([v2.V2Sim(s)], t)[0]


def run(methods, layout_seed, err_seed, trials=6, scenarios=False):
    rng = np.random.default_rng(err_seed)
    rows = []
    for fam, sd, t in cases(layout_seed):
        s = tw.Settings.preset('SEM', 'PMMA/Si', seed=sd)
        errs = [lab_error(rng) for _ in range(trials)]
        for name, plan in methods.items():
            t0 = time.perf_counter()
            d = plan(s, t)
            ms = 1e3 * (time.perf_counter() - t0)
            lab = [v2.iou(Truth(s, **e).develop(d), t) for e in errs]
            row = dict(family=fam, seed=sd, method=name, ms=round(ms),
                       nominal=v2.iou(Truth(s).develop(d), t), lab_mean=float(np.mean(lab)),
                       lab_worst=float(np.min(lab)), window=process_window(Truth(s), d, t))
            if scenarios:
                for sc, kw in SCENARIOS.items():
                    draws = range(3) if sc in NOISY else range(1)
                    row[sc] = float(np.mean([v2.iou(Truth(s, seed=r, **kw).develop(d), t) for r in draws]))
            rows.append(row)
        print('done', fam, sd, flush=True)
    return rows


def table(rows, keys):
    meths = list(dict.fromkeys(r['method'] for r in rows))
    print(f'{"method":34s}' + ''.join(f'{k[:14]:>15s}' for k in keys))
    for m in meths:
        sel = [r for r in rows if r['method'] == m]
        print(f'{m:34s}' + ''.join(f'{np.mean([r[k] for r in sel]):15.3f}' for k in keys))


def write(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def label(c):
    return f'robust {c["prior"]} {c["agg"]} m={c["margin"]}'


def validate():
    methods = {'nominal (ours)': nominal_plan}
    for c in CONFIGS:
        methods[label(c)] = (lambda c: lambda s, t: robust_inverse(s, t, **c)[0])(c)
    rows = run(methods, layout_seed=12000, err_seed=1)
    write(ROOT / 'results' / 'robust_validation.csv', rows)
    table(rows, ['nominal', 'lab_mean', 'lab_worst', 'window', 'ms'])
    # Selection rule, fixed in advance: best mean IoU under lab errors.
    best = max(CONFIGS, key=lambda c: np.mean([r['lab_mean'] for r in rows if r['method'] == label(c)]))
    CHOICE.write_text(json.dumps(best, indent=1))
    print('frozen choice:', best)


def test():
    if not CHOICE.exists():
        raise SystemExit('Run "validate" first: the test stage only uses a frozen choice.')
    c = json.loads(CHOICE.read_text())
    m = tw.Model
    methods = {
        'Host v2 inverse': lambda s, t: m(s).inverse(t),
        'nominal (ours)': nominal_plan,
        label(c) + ' (frozen)': lambda s, t: robust_inverse(s, t, **c)[0],
    }
    rows = run(methods, layout_seed=13000, err_seed=2, scenarios=True)
    write(ROOT / 'results' / 'robust_test.csv', rows)
    table(rows, ['nominal', 'lab_mean', 'lab_worst', 'window', 'ms'])
    print()
    table(rows, list(SCENARIOS))


if __name__ == '__main__':
    {'validate': validate, 'test': test}[sys.argv[1]]()
