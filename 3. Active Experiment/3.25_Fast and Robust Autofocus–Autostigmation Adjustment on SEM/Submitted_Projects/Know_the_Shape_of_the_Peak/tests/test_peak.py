import numpy as np
import pytest

from semafas.peak import learn_template, search

pytestmark = pytest.mark.smoke


def table(half: int, width: tuple[float, float, float], margin: int = 3):
    """Synthetic log-sharpness volume: one peak at the centre, falling off with scaled distance."""
    size = 2 * (half + margin) + 1
    d = np.indices((size,) * 3) - (half + margin)
    dist = np.sqrt(sum((d[a] / width[a]) ** 2 for a in range(3)))
    return -1.5 * np.log1p(dist), np.array([half + margin] * 3), margin


def run(template, tab, start, budget):
    log_l, opt, margin = tab
    asked = []

    def acquire(rel):
        p = start + np.asarray(rel)
        asked.append(p)
        assert (p >= margin - 2).all() and (p <= np.array(log_l.shape) - 1 - margin + 2).all(), "left the allowed area"
        return float(log_l[tuple(p)])

    final = start + np.asarray(search(acquire, float(log_l[tuple(start)]), template, budget))
    return final, opt, len(asked)


def test_search_finds_the_peak_of_an_unseen_volume_from_a_corner():
    template = learn_template([table(3, (1.0, 1.2, 0.8)), table(4, (1.5, 1.0, 1.0)), table(3, (0.8, 0.9, 1.4))])
    tab = table(4, (1.2, 0.9, 1.1))
    final, opt, moves = run(template, tab, start=np.array([3, 11, 3]), budget=25)
    assert (final == opt).all()
    assert moves <= 24


def test_search_with_a_budget_of_one_stays_at_the_start():
    template = learn_template([table(3, (1.0, 1.0, 1.0))])
    final, _, moves = run(template, table(3, (1.0, 1.0, 1.0)), start=np.array([4, 4, 4]), budget=1)
    assert (final == np.array([4, 4, 4])).all() and moves == 0
