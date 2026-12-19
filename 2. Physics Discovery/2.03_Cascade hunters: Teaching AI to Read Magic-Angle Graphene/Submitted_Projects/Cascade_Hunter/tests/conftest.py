import numpy as np
import pytest
from cascade_hunters._pseudoexp import TheoryCascade
from cascade_hunters._pseudo_set import mirrored


def toy_cascade(shift=0.0, width=4.0):
    """A cascade-like toy: a flat-band peak that is pinned near E_F inside windows and resets at integers."""
    w = np.arange(-300, 300.001, 0.5)
    nu = np.round(np.arange(0, 3.8001, 0.1), 2)
    Af, Ac = [], []
    for n in nu:
        frac = n - np.floor(n)
        e = 25 * (1 - 2 * frac) + 10 * np.floor(n) * (1 + shift) - 15
        Af.append(4 / (1 + ((w - e) / width) ** 2) + 2 / (1 + ((w + e - 30) / (2 * width)) ** 2))
        Ac.append(0.2 + 0.001 * np.abs(w) + 0.5 / (1 + ((w - 60) / 20) ** 2))
    return mirrored(TheoryCascade(w, nu, np.array(Af), np.array(Ac), dict(name=f"toy{shift}")))


@pytest.fixture(scope="session")
def toy():
    return toy_cascade()


@pytest.fixture(scope="session")
def toy_other():
    return toy_cascade(shift=0.15, width=6.0)
