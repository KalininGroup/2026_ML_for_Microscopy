"""Repeat the best HH simulation (field per grain, seed 0) and compare it with the stored result.

Compilers round differently, so a few pixels may switch one frame earlier or later; more than 0.1%
different pixel states means that something is wrong.
"""
import numpy as np

from load import ROOT
from model import Case
from model_grain import beta_map, simulate

LIMIT = 1e-3


def main():
    z = np.load(ROOT / "results" / "model_grain.npz")
    c = Case("HH")
    sigma, ell, _ = z["grn_params"]
    s = simulate(c, beta_map(c, dict(enumerate(z["grn_b"], start=1))), sigma, ell, seed=0)
    share = np.mean(s != z["HH_grn"])
    print(f"different pixel states: {share:.2e} (limit {LIMIT:.0e})")
    assert share < LIMIT
    print("the stored simulation is reproduced")


if __name__ == "__main__":
    main()
