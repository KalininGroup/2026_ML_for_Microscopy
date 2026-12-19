"""Compare a frozen template prototype and organizer baseline on dev and 12 new controls."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
from template_match import build_bank, fit, ch, BOUNDS, PARAMETERS
from cascade_hunters.baseline import Baseline
from cascade_hunters.forward import make_pseudo, params_for, PROFILES, LEVELS, Grid
from cascade_hunters.score import score


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/'submission/results')
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    bank = build_bank()
    baseline = Baseline()
    rows = []
    control_answers, control_predictions = {}, {}
    rng = np.random.default_rng(991837)  # independent of the existing seed 2026
    # One independent realization per profile and difficulty; sanity check only,
    # no hyperparameter search. No synthetic training archive needed.
    for level, scale in LEVELS.items():
        for profile in PROFILES:
            row = bank[0][int(rng.integers(len(bank[0])))]
            params = params_for(PROFILES[profile], scale, rng, jitter=(.7, 1.3))
            pe = make_pseudo(ch.load_theory(row['name']), params, Grid.like(), rng, max_nu_gap=.151)
            pid = level+'_'+profile
            pred = fit(pe, bank)
            control_predictions[pid] = pred
            control_answers[pid] = dict(level=level, **{k: row[k] for k in ['theta', 'eps', 'w0w1']})
            rows.append(dict(id=pid, **pred))
    write_rows(a.output/'template_controls.csv', rows)
    results = dict(controls=score(control_predictions, control_answers), seed=991837,
                   bounds=dict(zip(PARAMETERS, BOUNDS)), controls_n=12,
                   limitation='Frozen approximate renderer; coarse screening and bounded local search. No dev tuning.')
    results['control_answers'] = control_answers
    baseline_predictions, template_predictions, rows = {}, {}, []
    for j, pid in enumerate(ch.pseudo_ids('dev')):
        pe = ch.load_pseudo(pid, 'dev')
        baseline_predictions[pid] = baseline.predict(pe['didv'], pe['gate'])
        pred = fit(pe, bank)
        template_predictions[pid] = pred
        rows.append(dict(id=pid, **pred))
        if (j+1) % 10 == 0:
            print(f'Dev {j+1}/60, elapsed {time.perf_counter()-start:.1f}s', flush=True)
    answers = ch.dev_answers()  # only after predictions are fixed
    results['baseline'] = score(baseline_predictions, answers)
    results['template'] = score(template_predictions, answers)
    results['elapsed_seconds'] = time.perf_counter()-start
    write_rows(a.output/'template_dev.csv', rows)
    write_rows(a.output/'baseline_dev.csv', [dict(id=pid, **row) for pid, row in baseline_predictions.items()])
    (a.output/'benchmark.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
