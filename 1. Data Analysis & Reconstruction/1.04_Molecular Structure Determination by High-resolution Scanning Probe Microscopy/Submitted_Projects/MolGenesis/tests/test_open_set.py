import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("open_set", Path(__file__).resolve().parents[1] / "scripts" / "open_set_confidence.py")
open_set = importlib.util.module_from_spec(spec)
spec.loader.exec_module(open_set)


def fake(n, rng):
    """Margins are larger when the top pick is right; with the truth removed they shrink but overlap."""
    right = rng.random(n) < 0.8
    margin = np.where(right, rng.lognormal(-3.0, 0.8, n), rng.lognormal(-4.5, 0.8, n))
    return pd.DataFrame(dict(rank=np.where(right, 1, 2), margin=margin, missing_margin=rng.lognormal(-4.0, 0.8, n)))


def test_closed_set_probability_is_calibrated_on_fresh_data():
    rng = np.random.default_rng(0)
    model = open_set.fit_stage(fake(4000, rng))
    te = fake(4000, rng)
    p = open_set.p_right(model, te.margin.values, 1.0)
    assert abs(p.mean() - (te["rank"] == 1).mean()) < 0.02
    hi = p > 0.9
    assert hi.sum() > 100 and (te["rank"] == 1)[hi].mean() > 0.9


def test_missing_truth_prior_lowers_confidence_and_stays_calibrated():
    rng = np.random.default_rng(1)
    model = open_set.fit_stage(fake(4000, rng))
    te = fake(4000, rng)
    p_in, p_out = open_set.p_right(model, te.margin.values, 0.5), open_set.p_right(model, te.missing_margin.values, 0.5)
    assert (p_in <= open_set.p_right(model, te.margin.values, 1.0) + 1e-12).all()
    claimed = 0.5 * p_in.mean() + 0.5 * p_out.mean()              # half the cases have no right answer in the library
    actual = 0.5 * (te["rank"] == 1).mean()
    assert abs(claimed - actual) < 0.02
