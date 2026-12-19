import numpy as np
import pytest

pytest.importorskip("numpyro")  # gpax itself fails to import until load_gpax has run
pytest.importorskip("haiku")

import sampling
from dkl import DKLModel
from twin import synthetic_twin


def test_dkl_runs_in_the_same_loop_and_learns_the_map():
    """Downloads one small file from numpyro's GitHub, so it needs a network connection."""
    run = sampling.run_experiment(
        synthetic_twin(size=20, seed=0), lambda s: float(s.sum()), "uncertainty",
        n_seed=10, budget=15, window=5, make_model=DKLModel, make_features=sampling.patch_pixels,
    )
    assert np.isfinite(run.rmse).all()
    assert run.rmse[-1] < 0.7 * run.truth.std()
