"""Tests of hack.common.combine on a fake copies table with known answers.

    uv run --with pytest pytest tests/test_combine.py -q
"""

import numpy as np
import pandas as pd

from hack.common import combine
from hack.common import combine_checks as cc


def _fit():
    copies = cc.fake_copies()
    return copies, combine.fit(copies)


def test_split_columns():
    q, c = combine.split_columns(["dataset", "volume", "pred_id", "target", "a", "ctx_b", "c"])
    assert q == ["a", "c"] and c == ["ctx_b"]


def test_monotone_in_quality():
    copies, m = _fit()
    rows = copies.sample(50, random_state=0)
    for f in m.quality:
        grid = np.linspace(copies[f].min(), copies[f].max(), 15)
        S = np.stack([m.score(rows.assign(**{f: g})) for g in grid])
        assert (np.diff(S, axis=0) >= -1e-12).all(), f


def test_nan_and_missing_columns():
    _, m = _fit()
    row = pd.DataFrame([{"q_edge": np.nan, "q_texture": 0.0}])  # q_noise and ctx_size missing
    s = m.score(row)
    assert s.shape == (1,) and 0 <= s[0] <= 1


def test_save_load_roundtrip(tmp_path):
    copies, m = _fit()
    p = m.save(tmp_path / "m")
    m2 = combine.load(p)
    assert np.array_equal(m.score(copies), m2.score(copies))
    assert (tmp_path / "m.json").exists()


def test_learns_known_signal():
    copies, m = _fit()
    assert cc.pair_accuracy(copies, m.score(copies)) > 0.8
    # texture matters for small objects only
    pd_ = cc.partial_dependence(m, copies[copies.copy_kind == "original"], "q_texture", by="ctx_size", n_bins=2)
    slope = pd_.groupby("bin")["score"].agg(lambda s: s.iloc[-1] - s.iloc[0])
    assert slope.iloc[0] > slope.iloc[-1]  # first bin = small objects
    noise = cc.partial_dependence(m, copies, "q_noise")
    assert noise["score"].max() - noise["score"].min() < 0.1


def test_group_cv_holds_out_groups():
    cv = cc.group_cv(cc.fake_copies(), n_folds=5)
    assert set(cv["method"]) == {"combiner", "equal_rank"}
    assert cv.loc[cv.method == "combiner", "pair_acc"].mean() > 0.75


def test_leave_kind_out_runs():
    lko = cc.leave_kind_out(cc.fake_copies(), by="damage", n_folds=3)
    assert set(lko["damage"]) <= {"grow", "speckle", "noise"} and not lko.empty


def test_equal_rank_and_spectral():
    copies = cc.fake_copies()
    orig = copies[copies.copy_kind == "original"]
    eq = combine.EqualRank.fit(orig)
    s = eq.score(copies)
    assert ((s >= 0) & (s <= 1)).all()
    w = cc.spectral_weights(orig, min_pairs=5)
    assert w.index[-1] == "q_noise" or abs(w["q_noise"]) < max(abs(w["q_edge"]), abs(w["q_texture"]))


def test_wrong_image_paired_with_volume_median():
    d = pd.DataFrame({"dataset": "x", "volume": ["v", "v", "v"], "pred_id": ["A", "B", "w/A"],
                      "copy_kind": ["original", "original", "wrong_image"], "target": [1, 1, 0]})
    # originals 0.6 and 0.8 -> median 0.7; the wrong-image copy scores 0.5, below it
    assert cc.pair_accuracy(d, np.array([0.6, 0.8, 0.5])) == 1.0
    assert cc.pair_accuracy(d, np.array([0.6, 0.8, 0.9])) == 0.0
