"""Starter scenes plus independently resampled reference stress tests."""
import numpy as np
from holo_challenge.synthetic import simulate
from policy import X, Y

MODES = ('clean', 'clean', 'clean', 'persistent', 'persistent', 'drift',
         'common', 'invisible')
PROFILES = [(2,.35), (5,.35), (15,.35), (50,.35), (15,.15), (50,.04),
            (30,.35), (50,.50), (25,.25), (50,.35), (50,.35), (15,.35)]
B = np.sin(2*np.pi*X)
CARRIER = 2*np.pi*28*X + .12*np.cos(2*np.pi*Y) + .07*B


def scenes(base):
    for group, mode in enumerate(MODES):
        order = np.random.default_rng([base, group, 71]).permutation(len(PROFILES))
        for i, index in enumerate(order):
            seed = base + group*100 + i
            c, v = PROFILES[index]
            rng = np.random.default_rng([seed, 81])
            gap = float(rng.uniform(1, 4))
            amp = float(rng.choice([-1, 1])*rng.uniform(.045, .105))
            o, r, p = simulate(seed, counts=c, visibility=v)
            def draw(angle):
                return rng.poisson(c*(1+v*np.cos(angle)), size=o.shape).astype('f')
            if mode in ('persistent', 'common'):
                r = draw(CARRIER + amp*B)
                if mode == 'common':
                    o = draw(CARRIER + p + amp*B)
            if mode == 'drift':
                t = np.arange(16)[:, None, None]*gap
                r = draw(CARRIER + amp*B*t/20)
            # Same observations as a clean scene. A common shift of the
            # specimen phase and the reference mismatch cancels in the data.
            truth = p + amp*B if mode == 'invisible' else p
            yield seed, mode, c, v, gap, o, r, truth, p if mode == 'invisible' else None
