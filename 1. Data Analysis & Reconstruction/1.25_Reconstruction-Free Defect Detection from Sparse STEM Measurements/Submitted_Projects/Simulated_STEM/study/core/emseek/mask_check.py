"""Independent implementation of the five 40-pixel interleaves in INPUTS.md.

This checks the physical reader's support. No model, raster or labels are inputs.
"""
import numpy as np


# Per-row displacement of the start in a repeated 40-element template.
PATTERNS = {
    4: (3, (0, 10, 20, 30)),
    6: (4, (0, 6, 13, 20, 26, 33)),
    7: (3, (0, 5, 12, 17, 22, 29, 34)),
    8: (2, tuple(range(0, 40, 5))),
    10: (7, tuple(range(0, 40, 4))),
}


def addresses(n, seed):
    advance, hits = PATTERNS[n]
    template = np.tile([index in hits for index in range(40)], 27)
    random = np.random.default_rng(seed)
    shifts = random.integers(40, size=8, dtype=np.int32)
    selected = np.empty((1024, 1024), dtype=bool)
    for row, line in enumerate(selected):
        offset = (int(shifts[row // 128]) + advance * row) % 40
        line[:] = template[offset:offset + len(line)]

    desired = round(selected.size * len(hits) / 40)
    count = np.count_nonzero(selected)
    if count != desired:
        # The historical tie-breaking order for exact-count correction is row-major.
        candidates = np.flatnonzero(selected == (count > desired))
        chosen = random.choice(candidates, size=abs(count - desired), replace=False)
        selected.reshape(-1)[chosen] = count < desired
    return selected
