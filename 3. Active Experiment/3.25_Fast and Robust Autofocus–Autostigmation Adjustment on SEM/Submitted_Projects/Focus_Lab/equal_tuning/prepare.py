"""Recompute the four per-frame scores. Main benchmark uses the supplied cache."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WINDOW = ROOT / 'diagnostics' / 'Window 325'
os.environ['TRAVEL_ROOT'] = str(ROOT)
sys.path.insert(0, str(WINDOW))
import numpy as np
import tune
import frames


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_volume(vol):
    checks = json.loads((WINDOW / 'recorded.json').read_bytes())['checks']
    assert digest(frames.features(vol)) == next(c['feature_sha256'] for c in checks if c['v'] == vol)
    scores = tune.scores(vol)  # checks each raw frame hash while computing blurred energy
    h = frames.half(vol)
    coords = list(itertools.product(range(-h, h+1), repeat=3))
    assert set(scores['raw']) == set(coords)
    block = np.array([[scores[key][xyz] for xyz in coords]
                      for key in ('raw', 'half', 'blur', 'multi')], dtype=np.float64)
    assert np.isfinite(block).all()
    return vol, block.reshape(4, *([2*h+1]*3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    if not __debug__ or 'SEM_DATA' not in os.environ or args.out.exists():
        raise SystemExit('Set SEM_DATA, enable assertions and supply a new destination file')
    with ProcessPoolExecutor(max_workers=5) as pool:
        arrays = dict(pool.map(validate_volume, frames.vols))
    total = sum(v.size // 4 for v in arrays.values())
    assert len(arrays) == 40 and total == 25346
    if args.compare:
        with np.load(args.compare, allow_pickle=False) as stored:
            assert set(stored.files) == set(arrays)
            for name in arrays:
                np.testing.assert_array_equal(stored[name], arrays[name])
    with args.out.open('xb') as f:
        np.savez_compressed(f, **arrays)
    print(total, 'recorded images verified.', digest(args.out))


if __name__ == '__main__':
    main()

