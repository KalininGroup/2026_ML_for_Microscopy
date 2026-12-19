"""Pilot geometry only. Public mirrored IPT grids and no measurement draws."""
from collections import Counter

import cascade_hunters as ch
from cascade_hunters.forward import Grid
import numpy as np


def main():
    rows = ch.theory_index()
    triples = [(r["theta"], r["eps"], r["w0w1"]) for r in rows]
    print(len(rows), "entries", len(set(triples)), "distinct triples")
    support, groups = [], Counter()
    for r in rows:
        t = ch.load_theory(r["name"])
        groups[tuple(t.nu)] += 1
        support.append([t.nu[0], t.nu[-1], np.diff(t.nu).max() / 2, t.w[0],
                        t.w[-1], np.diff(t.w).max(), len(t.nu), len(t.w)])
        assert np.all(np.diff(t.nu) > 0) and np.all(np.diff(t.w) > 0)
        assert np.isfinite(t.Af).all()
    print("nu min/max, half-gap, w min/max, max dw, n_nu, n_w")
    print("minima", np.min(support, axis=0))
    print("maxima", np.max(support, axis=0))
    print("native grid groups", sorted(groups.values(), reverse=True))
    grid = Grid.like("wong2020-low")
    print("common pixels", (abs(grid.bias) <= 60).sum(), "by", (abs(grid.gate) <= 30).sum())


if __name__ == "__main__":
    main()
