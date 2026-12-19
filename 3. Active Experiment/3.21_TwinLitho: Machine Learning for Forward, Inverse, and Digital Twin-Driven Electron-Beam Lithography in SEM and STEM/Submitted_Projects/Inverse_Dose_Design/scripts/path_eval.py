"""Write time on the v2 digital twin: fewer shots and a shorter beam path.

  python scripts/path_eval.py            # writes results/path_eval.csv

Unseen sweep: 4 presets x (4 host families + crosses, L-bends, letters,
polygons) x layout seeds 18000-18002, none used before. The fast planner's
settings (tol = 0, cut 20 % of shots per try) were set on the portal's default
case (bowtie seed 2026) only, before this sweep was run, and are not tuned here.

For each plan we report, after quantization to dwell ticks:
  virtual_iou   what the portal scores (exact v2 physics)
  shots, est_us the host recipe's shot count and write time estimate
                (sum of dwells + 0.1 us settle per shot)
  jump settle   settle time if only jumps longer than one pixel need a settle,
                for the host's serpentine order and for tli.path.short_path
                (our assumption, not the host's model)
  lab_iou       mean IoU under 4 random lab errors (scripts/robust_eval.py),
                scored by the independent simulator, RNG seed 7: does cutting
                shots cost robustness?
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from tli import v2, path  # noqa: E402
from external_eval import novel_shape  # noqa: E402
from robust_eval import lab_error  # noqa: E402
from stress_test import Truth  # noqa: E402

tw = v2.tw
PRESETS = [('SEM', 'PMMA/Si'), ('SEM', 'HSQ/Si'), ('STEM', 'PMMA/Si'), ('STEM', 'HSQ/Si')]
FAMILIES = ('lines', 'dots', 'rings', 'bowtie', 'cross', 'lbend', 'letters', 'polygon')


def plans(s, t, inst):
    sim = v2.V2Sim(s)
    t0 = time.perf_counter()
    h = v2.deliver(tw.Model(s).inverse(t), s, inst)
    yield 'Host v2 inverse', h, time.perf_counter() - t0
    t0 = time.perf_counter()
    d, _ = v2.solve(s, t, inst)
    yield 'Ours, nominal', d, time.perf_counter() - t0
    t0 = time.perf_counter()
    f, _ = path.fast_plan(s, t, inst)
    yield 'Ours, fast write', f, time.perf_counter() - t0


def main():
    inst = tw.Instrument()
    rng = np.random.default_rng(7)
    rows = []
    for mode, mat in PRESETS:
        for fam in FAMILIES:
            for sd in range(18000, 18003):
                host_family = fam in FAMILIES[:4]
                s = tw.Settings.preset(mode, mat, family=fam if host_family else 'bowtie', seed=sd)
                t = tw.layout(fam, sd) if host_family else novel_shape(fam, sd)
                if t.sum() == 0:
                    continue
                errs = [lab_error(rng) for _ in range(4)]
                sim = v2.V2Sim(s)
                for name, d, sec in plans(s, t, inst):
                    us, shots = path.write_time(d, s, inst)
                    serp = path.jump_cost(path.serpentine(d))
                    short = path.jump_cost(path.short_path(d))
                    rows.append(dict(
                        preset=f'{mode} {mat}', family=fam, seed=sd, method=name,
                        virtual_iou=round(v2.iou(v2.develop(sim, d), t), 4),
                        lab_iou=round(float(np.mean([v2.iou(Truth(s, **e).develop(d), t) for e in errs])), 4),
                        shots=shots, est_us=round(us, 2), dwell_us=round(us - shots * inst.settle, 2),
                        jumps_serpentine=serp['long_jumps'], jumps_short=short['long_jumps'],
                        travel_nm_serpentine=round(serp['travel_nm'], 1),
                        travel_nm_short=round(short['travel_nm'], 1), plan_s=round(sec, 2)))
            print('done', mode, mat, fam, flush=True)
    out = ROOT / 'results' / 'path_eval.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = ['virtual_iou', 'lab_iou', 'shots', 'est_us', 'dwell_us', 'jumps_serpentine',
            'jumps_short', 'travel_nm_serpentine', 'travel_nm_short', 'plan_s']
    print(f'{"method":18s}' + ''.join(f'{k[:13]:>14s}' for k in keys))
    for m in dict.fromkeys(r['method'] for r in rows):
        sel = [r for r in rows if r['method'] == m]
        print(f'{m:18s}' + ''.join(f'{np.mean([r[k] for r in sel]):14.3f}' for k in keys))


if __name__ == '__main__':
    main()
