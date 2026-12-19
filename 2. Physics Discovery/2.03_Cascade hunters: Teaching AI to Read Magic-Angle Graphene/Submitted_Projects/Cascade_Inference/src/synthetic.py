"""Versioned indexed simulations. Only training() is for method developers."""
from functools import lru_cache
import hashlib

import cascade_hunters as ch
from cascade_hunters.forward import Grid, LEVELS, PROFILES, make_pseudo, params_for
import numpy as np

VERSION = "cascade-v1"
FIELDS = ("bias", "gate", "didv", "current")
PER_LEVEL = {"tune": 20, "holdout": 80}


def _rng(split, index, stream, key):
    if split not in ("train", "tune", "holdout") or (split == "holdout") != bool(key):
        raise ValueError("Only holdout requires a private key")
    if type(index) is not int or index < 0:
        raise ValueError("Expected a nonnegative integer")
    material = f"{VERSION}/{split}/{index}/{stream}/{key}".encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(material).digest()))


@lru_cache(maxsize=8)
def _cascade(name):
    return ch.load_theory(name)


def _draw(split, index, key=""):
    # A block of 12 covers all profile x level pairs in random order.
    block, slot = divmod(index, 12)
    pair = int(_rng(split, block, "balance", key).permutation(12)[slot])
    level, profile = list(LEVELS)[pair // 4], list(PROFILES)[pair % 4]
    grid = sorted(ch.theory_index(), key=lambda row: row["name"])
    row = grid[_rng(split, index, "target", key).integers(len(grid))]
    rng = _rng(split, index, "measurement", key)
    params = params_for(PROFILES[profile], LEVELS[level], rng, jitter=(0.7, 1.3))
    pe = make_pseudo(_cascade(row["name"]), params, Grid.like("wong2020-low"),
                     rng, max_nu_gap=0.151)
    sample = {k: pe[k].astype(np.float32).astype(float) for k in FIELDS}
    truth = {k: row[k] for k in ("theta", "eps", "w0w1")}
    return sample, dict(truth, level=level, profile=profile)


def training(index):
    """Same index means the same realization across methods and reruns."""
    return _draw("train", index)
