"""One panel is ten independently simulated and fitted seed groups."""
import hashlib
from pathlib import Path
import numpy as np
from original import simulate_ising_batch

START = dict(A=62026001, B=62027001, C=62028001)
REGIMES = [(1.6, 0.), (2.27, 0.), (3.5, 0.), (2., -.5)] + [
    (t, j) for j in (-.10, .10) for t in (1.6, 2.27, 3.5)]


def seeds(panel):
    return range(START[panel], START[panel]+10)


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def generate(directory, panel):
    seen = set()
    hashes = {}
    duplicates = []
    for seed in seeds(panel):
        rng = np.random.default_rng(seed)
        x = np.concatenate([simulate_ising_batch(32, 60, t, J2=j, n_sweeps=140, rng=rng)
                            for t, j in REGIMES]).astype(np.int8)
        assert x.shape == (600, 32, 32) and np.all(abs(x) == 1)
        for i, row in enumerate(x):
            h = digest(row)
            if h in seen:
                duplicates.append([seed, i])
            seen.add(h)
        with (Path(directory) / f'{seed}.npy').open('xb') as f:
            np.save(f, x, allow_pickle=False)
        hashes[seed] = digest(x)
    return dict(data=hashes, repeated_fields=duplicates)
