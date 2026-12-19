"""Recount original calls, including errors by true class, seed and view."""
from fixtures import seeds
import numpy as np


def audit(result):
    counts = {}
    seen = set()
    for condition, k in [('cv',4), ('minus',3), ('plus',3)]:
        truth = np.arange(60*k) // 60
        confusion = np.zeros((k,k), dtype=int)
        changes = np.zeros(9, dtype=int)
        by_seed, failures = [], {}
        for seed in seeds(result['panel']):
            key = f'{seed}/{condition}'
            seen.add(key)
            rows = np.array([list(r) for r in result['calls'][key]], dtype=int)
            assert rows.shape == (10,60*k) and np.all((0 <= rows) & (rows < k))
            np.add.at(confusion, (truth, rows[0]), 1)
            changes += (rows[1:] != rows[0]).sum(1)
            failures[seed] = np.flatnonzero(rows[0] != truth).tolist()
            by_seed.append(len(failures[seed]))
        assert sum(by_seed) == confusion.sum() - confusion.trace()
        counts[condition] = dict(errors=sum(by_seed), n=int(confusion.sum()), by_seed=by_seed,
                                 confusion=confusion.tolist(), changes=changes.tolist(), failures=failures)
    assert seen == set(result['calls'])
    return counts
