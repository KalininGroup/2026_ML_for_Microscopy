"""Benchmark protocol, copied from the host notebook (TwinLitho_Challenge.ipynb).

Splits, seeds, process conditions, metrics and the timing rule are the host's:
dose prediction is timed with perf_counter, training and forward scoring are
outside the timer, and the planner only sees the nominal process.
"""
from dataclasses import replace
from time import perf_counter
import csv
import numpy as np

from . import TwinLitho, PRESETS, geometry, metrics

SEED = 2026
SIZE = 80
NOMINAL = replace(PRESETS['SEM', 'PMMA/Si'], dx=2, dy=-1)
SHIFTED = replace(NOMINAL, dx=4, dy=0, gain=0.87, core=1.35)

FAMILIES = ('lines', 'dots', 'rings')
TRAIN_CASES = [(f, s) for f in FAMILIES for s in range(12)]          # host training seeds
TEST_CASES = [(f, s) for f in FAMILIES for s in range(100, 104)]     # held-out
UNSEEN_CASES = [('bowtie', s) for s in range(200, 208)]              # unseen family
# Our own tuning set. Disjoint from every host split; used for all hyperparameters.
VALIDATION_CASES = [(f, s) for f in FAMILIES for s in range(50, 62)]

FIELDS = ['split', 'family', 'seed', 'method', 'ms', 'mean_dose', 'IoU', 'Dice', 'edge_nm']


def twins():
    return TwinLitho(NOMINAL), TwinLitho(SHIFTED)


def splits():
    nominal, shifted = twins()
    return {
        'Held-out layouts': (TEST_CASES, nominal),
        'Unseen bowties': (UNSEEN_CASES, nominal),
        'Process shift': (TEST_CASES, shifted),
    }


def score_method(split, cases, method, name, evaluator):
    rows = []
    for family, seed in cases:
        mask = geometry(family, seed, SIZE, evaluator.process.pitch)
        tick = perf_counter()
        dose = method(mask)
        ms = 1e3 * (perf_counter() - tick)
        assert np.all(np.isfinite(dose)) and dose.min() >= 0 and dose.max() <= NOMINAL.cap + 1e-9
        m = metrics(evaluator.forward(dose) >= 1, mask, evaluator.process.pitch)
        rows.append(dict(split=split, family=family, seed=seed, method=name, ms=ms,
                         mean_dose=float(dose.mean()), **m))
    return rows


def summarise(rows):
    """Per split and method: mean IoU, Dice, edge (defined only), missing count, ms."""
    out = []
    keys = []
    for r in rows:
        if (r['split'], r['method']) not in keys:
            keys.append((r['split'], r['method']))
    for split, method in keys:
        d = [r for r in rows if r['split'] == split and r['method'] == method]
        edge = np.array([r['edge_nm'] for r in d], float)
        ok = edge[np.isfinite(edge)]
        out.append(dict(split=split, method=method, n=len(d),
                        IoU=np.mean([r['IoU'] for r in d]),
                        Dice=np.mean([r['Dice'] for r in d]),
                        edge_nm=ok.mean() if len(ok) else np.nan,
                        missing=len(edge) - len(ok),
                        mean_dose=np.mean([r['mean_dose'] for r in d]),
                        ms=np.mean([r['ms'] for r in d])))
    return out


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r[k] for k in FIELDS} for r in rows)


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['seed'] = int(r['seed'])
        for k in ('ms', 'mean_dose', 'IoU', 'Dice', 'edge_nm'):
            r[k] = float(r[k]) if r[k] not in ('', 'nan') else np.nan
    return rows
