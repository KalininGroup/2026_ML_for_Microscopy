"""Audit one saved first-field fit, with the frozen scoring mask kept outside fitting."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import check
import numpy as np
from scipy.optimize import linear_sum_assignment

MASK = '2132618958375732ad9fd5efee0dbc072d4c7dc4792435e449ffb3fbf0201c98'
CENTERS = np.array([[167, 165], [70, 85]])


def supported(path, first_scans):
    if path.name != 'historical.csv' or hashlib.sha256(path.read_bytes()).hexdigest() != MASK:
        raise ValueError('Expected the frozen first-field historical eligibility table')
    with path.open(newline='') as stream:
        keys = {(int(r['first']), int(r['legacy'])) for r in csv.DictReader(stream)
                if int(r['accepted'])}
    assert len(keys) == 45
    return sorted((s, i) for s, i in keys if s in first_scans)


def match(pos):
    cost = np.full((2, pos.shape[1] + 2), 15.)
    for k in range(pos.shape[1]):
        if np.isfinite(pos[:, k, 0]).sum() >= 2:
            cost[:, k] = np.nanmedian(
                np.linalg.norm(pos[:, k, None] - CENTERS, axis=2), axis=0)
    return {i: k for i, k in zip(*linear_sum_assignment(cost)) if cost[i, k] < 15}


def verify(folder, source, mask):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    meta = json.loads((folder / 'coverage.json').read_text())
    t = meta['omitted_t']
    key = '-1' if t is None else str(t)
    saved = json.loads(Path(__file__).with_name('evidence.json').read_text())
    expected = saved['panels'][key]['scores'][meta['mode']]
    scans = [s for s in range(24, 106) if (s - 24) // 2 != t]
    targets = supported(mask, scans[::2])
    assert len(targets) == expected['expected']
    check.check(folder, source)
    with np.load(folder / 'maps.npz', allow_pickle=False) as data:
        assert data['scans'].tolist() == scans
        pos, ap, z = (data[k] for k in ('pos', 'aperture', 'z'))
        assert pos.shape == ap.shape == (len(scans), z.shape[1], 2)
        assert np.isfinite(z).all() and np.array_equal(np.isfinite(pos[..., 0]), z != 0)
        valid = np.isfinite(ap[..., 0])
        assert np.array_equal(valid[::2], valid[1::2])
        assert ((ap[valid] >= 20) & (ap[valid] <= 235)).all()
        assert (np.linalg.norm(ap[valid] - pos[valid], axis=-1) <= 5).all()
        assert (z[::2] * z[1::2])[valid[::2]].min() > 0
        mapping = match(pos)
    rows = check.rows(folder / 'iv.csv')
    index = {(int(r['first']), int(r['track']), r['direction']): r for r in rows}
    assert len(index) == len(rows) == len(scans) * pos.shape[1]
    errors = {'trace': [], 'retrace': []}
    for first, site in targets:
        if site not in mapping:
            continue
        track = mapping[site]
        i = scans.index(first)
        for direction in errors:
            row = index[first, track, direction]
            assert bool(int(row['usable'])) == bool(valid[i, track])
            if not valid[i, track]:
                continue
            for j, suffix in enumerate('ab'):
                observed = [float(row[f'ap_{axis}_{suffix}']) for axis in 'yx']
                assert np.allclose(observed, ap[i+j, track], rtol=0, atol=1e-9)
            errors[direction].append(abs(float(row['contrast_a']) - float(row['contrast_b'])))
    n = len(errors['trace'])
    assert n == len(errors['retrace']) == expected['kept']
    result = {d + '_kept': sum(v) / n for d, v in errors.items()}
    result['penalized_trace'] = (sum(errors['trace']) + 20 * (len(targets) - n)) / len(targets)
    for name, value in result.items():
        assert math.isclose(value, expected[name], abs_tol=3e-6, rel_tol=0), (name, value, expected[name])
    return dict(mode=meta['mode'], omitted_t=t, kept=n, expected=len(targets), **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('mask', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder, args.source, args.mask), allow_nan=False))
