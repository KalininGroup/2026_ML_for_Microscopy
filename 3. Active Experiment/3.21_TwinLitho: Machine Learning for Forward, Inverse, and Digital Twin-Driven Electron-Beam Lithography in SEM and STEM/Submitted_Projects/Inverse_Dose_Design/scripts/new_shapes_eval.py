"""Check the fast write planner on five shape families never used before.

  python scripts/new_shapes_eval.py      # writes results/new_shapes_eval.csv

Shapes (generated here, never seen by any planner or setting):
  spiral        an Archimedean spiral wire, 1.5-3 nm wide
  comb          a bus bar with 4-7 fingers at 3-6 nm pitch (dense, proximity-heavy)
  star          a 5-8 point star (sharp convex and concave corners)
  checker       a small checkerboard of 2-4 nm squares touching at corners
  wire_dots     a random-walk wire with isolated dots beside it (mixed sizes)
4 presets x 5 families x layout seeds 19000-19002 = 60 layouts. Lab errors as
in robust_eval.py, RNG seed 8. Nothing is tuned here.

Besides IoU, it splits the host recipe's write time into total dwell and total
settle, and records the shortest and longest single dwell and how many shots
the instrument clipped, so a time saving cannot hide a change in dose.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from tli import v2, path  # noqa: E402
from external_eval import _grid, _poly  # noqa: E402
from robust_eval import lab_error  # noqa: E402
from stress_test import Truth  # noqa: E402

tw = v2.tw
N = tw.N
PRESETS = [('SEM', 'PMMA/Si'), ('SEM', 'HSQ/Si'), ('STEM', 'PMMA/Si'), ('STEM', 'HSQ/Si')]
FAMILIES = ('spiral', 'comb', 'star', 'checker', 'wire_dots')


def new_shape(kind, seed):
    rng = np.random.default_rng(seed)
    x, y = _grid()
    if kind == 'spiral':
        w = rng.uniform(1.5, 3)
        pitch = rng.uniform(2.5 * w, 3.5 * w)
        r, th = np.hypot(x, y), np.arctan2(y, x)
        # distance to the nearest turn of r = pitch * (th + 2 pi n) / (2 pi)
        u = (r / pitch - th / (2 * np.pi)) % 1
        m = (np.minimum(u, 1 - u) * pitch < w / 2) & (r > 2) & (r < 16)
    elif kind == 'comb':
        w = rng.uniform(1.5, 3)
        pitch = rng.uniform(max(3, 2 * w), 6)
        n = rng.integers(4, 8)
        L = rng.uniform(8, 14)
        x0 = -(n - 1) * pitch / 2
        m = (np.abs(y + L / 2) < w / 2) & (np.abs(x) < (n - 1) * pitch / 2 + w / 2)
        for i in range(n):
            m |= (np.abs(x - x0 - i * pitch) < w / 2) & (y > -L / 2) & (y < L / 2)
    elif kind == 'star':
        k = rng.integers(5, 9)
        ro, ri = rng.uniform(10, 16), rng.uniform(3, 6)
        a = np.arange(2 * k) * np.pi / k + rng.uniform(0, np.pi)
        rad = np.where(np.arange(2 * k) % 2 == 0, ro, ri)
        m = _poly(x, y, rad * np.cos(a), rad * np.sin(a))
    elif kind == 'checker':
        s = rng.uniform(2, 4)
        n = rng.integers(3, 6)
        h = n * s / 2
        m = (np.abs(x) < h) & (np.abs(y) < h) & (((np.floor((x + h) / s) + np.floor((y + h) / s)) % 2) == 0)
    elif kind == 'wire_dots':
        w = rng.uniform(1.5, 3)
        pts = np.cumsum(rng.normal(0, 4, (8, 2)), axis=0)
        pts -= pts.mean(0)
        m = np.zeros((N, N), bool)
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            dx, dy = bx - ax, by - ay
            t = np.clip(((x - ax) * dx + (y - ay) * dy) / max(dx * dx + dy * dy, 1e-9), 0, 1)
            m |= np.hypot(x - ax - t * dx, y - ay - t * dy) < w / 2
        for _ in range(rng.integers(3, 7)):
            cx, cy = rng.uniform(-15, 15, 2)
            m |= np.hypot(x - cx, y - cy) < rng.uniform(0.8, 2.5)
    else:
        raise ValueError(kind)
    return m.astype(float)


def main():
    inst = tw.Instrument()
    rng = np.random.default_rng(8)
    rows = []
    for mode, mat in PRESETS:
        for fam in FAMILIES:
            for sd in range(19000, 19003):
                s = tw.Settings.preset(mode, mat, seed=sd)
                t = new_shape(fam, sd)
                if t.sum() == 0:
                    continue
                errs = [lab_error(rng) for _ in range(4)]
                sim = v2.V2Sim(s)
                plans = {'Host v2 inverse': v2.deliver(tw.Model(s).inverse(t), s, inst),
                         'Ours, nominal': v2.solve(s, t, inst)[0],
                         'Ours, fast write': path.fast_plan(s, t, inst)[0]}
                for name, d in plans.items():
                    r = tw.recipe(np.minimum(d, tw.CAP), s, inst)
                    dw = np.array([c['dwell_us'] for c in r['commands']])
                    rows.append(dict(
                        preset=f'{mode} {mat}', family=fam, seed=sd, method=name,
                        virtual_iou=round(v2.iou(v2.develop(sim, d), t), 4),
                        lab_iou=round(float(np.mean([v2.iou(Truth(s, **e).develop(d), t) for e in errs])), 4),
                        shots=len(dw), dwell_total_us=round(dw.sum(), 2),
                        settle_total_us=round(len(dw) * inst.settle, 2), est_us=round(r['estimated_us'], 2),
                        dwell_min_us=round(dw.min(), 3), dwell_max_us=round(dw.max(), 3),
                        clipped=r['clipped'], total_dose=round(float(d.sum()), 2)))
            print('done', mode, mat, fam, flush=True)
    out = ROOT / 'results' / 'new_shapes_eval.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
