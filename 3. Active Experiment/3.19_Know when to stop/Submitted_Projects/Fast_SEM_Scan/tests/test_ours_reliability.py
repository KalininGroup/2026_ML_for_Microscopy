"""CPU checks of ours.reliability on tiny hand-made maps and tables: every feature against a
hand value, float16 input, the disagreement features with a known shift and a failed
alignment, the ridge algebra against the starter's QualityGate, the clip, leave-one-out
against a brute-force loop, the candidate order, both fallback rules (strict and tie cases),
M0, a planted signal, and the small API that E4 uses."""

import itertools
import warnings

import numpy as np
import pytest
from scipy import ndimage, stats

from reliable_sem import core
from reliable_sem.core import Prediction, QualityGate

pytest.importorskip("cv2")  # OpenCV is not in pyproject's dependencies; ours.fuse needs it
from ours import fuse  # noqa: E402
from ours import reliability as rel  # noqa: E402

H = W = 160
O = 40


def canvas(seed, sigma=4.0):
    rng = np.random.default_rng(seed)
    f = ndimage.gaussian_filter(rng.normal(size=(H + 2 * O, W + 2 * O)), sigma)
    return 1 / (1 + np.exp(-3 * f / f.std()))


def window(c, dy, dx):
    """The view whose pixel (y, x) shows the reference pixel (y + dy, x + dx)."""
    return c[O + dy:O + dy + H, O + dx:O + dx + W]


def on_reference_grid(added, dy, dx):
    """Hand-built alignment with index arrays (independent of ours.fuse)."""
    h, w = added.shape
    yy, xx = np.mgrid[:h, :w]
    sy, sx = yy - dy, xx - dx
    valid = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    values = np.asarray(added, np.float64)[np.clip(sy, 0, h - 1), np.clip(sx, 0, w - 1)]
    return np.where(valid, values, 0.0), valid


def entry(members):
    return {"member_fraction_p50": list(members)}


# ------------------------------------------------------------------ features


def test_uncertain_share_and_thr_sens_by_hand():
    p = np.array([[0.1, 0.3, 0.31, 0.45],
                  [0.5, 0.55, 0.61, 0.69],
                  [0.7, 0.71, 0.4, 0.6],
                  [0.9, 0.2, 0.35, 0.65]])
    # 0.3 < p < 0.7: 0.31 0.45 0.5 0.55 0.61 0.69 0.4 0.6 0.35 0.65 (0.3 and 0.7 excluded)
    assert rel.uncertain_share(p) == 10 / 16
    # p > 0.4: 10 values (0.4 itself excluded); p > 0.6: 0.61 0.69 0.7 0.71 0.9 0.65 (0.6 excluded)
    assert rel.thr_sens(p) == pytest.approx(4 / 16, abs=1e-15)


def test_boundary_len_on_known_shapes():
    square = np.zeros((4, 4))
    square[1:3, 1:3] = 0.9
    assert rel.boundary_len(square) == 8 / 16  # 4 vertical + 4 horizontal pairs
    stripe = np.zeros((6, 5))
    stripe[:2] = 0.8
    assert rel.boundary_len(stripe) == 5 / 30  # one row of vertical pairs; the border is not a boundary
    checker = (np.indices((3, 3)).sum(0) % 2) * 0.9
    assert rel.boundary_len(checker) == 12 / 9
    assert rel.boundary_len(np.full((5, 5), 0.9)) == 0 == rel.boundary_len(np.zeros((5, 5)))
    assert rel.boundary_len(np.array([[0.5, 0.51]])) == 1 / 2  # p > 0.5 is strict


def test_sdc_by_hand_and_zero_denominator():
    p = np.array([[0.9, 0.2], [0.6, 0.0]])
    # y = [1, 0, 1, 0]: 2 * (0.9 + 0.6) / ((0.9 + 0.2 + 0.6 + 0) + 2)
    assert rel.sdc(p) == pytest.approx(2 * 1.5 / 3.7, abs=1e-15)
    assert rel.sdc(np.zeros((3, 3))) == 0.0  # denominator 0
    assert rel.sdc(np.full((3, 3), 0.3)) == 0.0  # no mask pixel: numerator 0
    assert rel.sdc(np.array([[1.0, 0.0], [1.0, 0.0]])) == 1.0


def test_float16_maps_do_not_overflow():
    p = np.full((300, 300), 0.75, dtype=np.float16)  # sum 67,500 > float16 max 65,504
    with np.errstate(over="ignore"):
        assert not np.isfinite(p.sum(dtype=np.float16))
    assert rel.sdc(p) == pytest.approx(2 * 67500 / (67500 + 90000), rel=1e-12)
    q = np.random.default_rng(0).choice(np.float16([0.125, 0.375, 0.5, 0.625, 0.875]), size=(400, 400))
    for name, value in rel.map_features(q).items():
        assert np.isfinite(value) and value == pytest.approx(rel.map_features(q.astype(np.float64))[name], abs=1e-15)


def test_tta_spread_is_population_std_averaged_over_views():
    a, b = [0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4], [0.5] * 8
    entries = {"bse_low": entry(a), "se_low": entry(b), "bse_high": entry([0.0, 1.0] * 4)}
    assert rel.tta_spread(entries, ["bse_low"]) == pytest.approx(np.sqrt(0.0125), abs=1e-15)  # ddof 0
    assert rel.tta_spread(entries, ["bse_low", "se_low"]) == pytest.approx(np.sqrt(0.0125) / 2, abs=1e-15)
    assert rel.tta_spread(entries, ["bse_high"]) == 0.5
    with pytest.raises(ValueError):
        rel.tta_spread({"bse_low": entry([0.1] * 7)}, ["bse_low"])


def test_disagree_frac_by_hand():
    f = {"bse_low": 0.3, "se_low": 0.5, "bse_high": 0.2, "se_high": 0.45}
    assert rel.disagree_frac(f, ("bse_low", "se_low")) == pytest.approx(0.2, abs=1e-15)
    assert rel.disagree_frac(f, ("bse_low", "se_low", "bse_high")) == pytest.approx(0.25, abs=1e-15)
    assert rel.disagree_frac(f, VIEWS4) == pytest.approx(abs(0.25 - 0.475), abs=1e-15)


VIEWS4 = ("bse_low", "se_low", "bse_high", "se_high")


def test_disagree_pixels_with_a_known_shift():
    c = canvas(1)
    low = window(c, 0, 0).astype(np.float16)
    # a pure shifted copy: after alignment both masks agree on every covered pixel
    se = window(c, 5, -3).astype(np.float16)
    assert rel.disagree_pixels({"bse_low": low, "se_low": se}, ("bse_low", "se_low")) == 0.0
    unaligned = np.mean((low.astype(np.float64) > 0.5) != (se.astype(np.float64) > 0.5))
    assert unaligned > 0.05  # so the 0 above comes from the alignment
    # the same shift with a different SE content in one block: hand-built alignment
    c2 = c.copy()
    c2[O + 60:O + 90, O + 70:O + 110] = 1 - c2[O + 60:O + 90, O + 70:O + 110]
    se2 = 0.9 * window(c2, 5, -3) + 0.05
    s = fuse.estimate_shift(low, se2)
    assert (s.dy, s.dx, s.ok) == (5, -3, True)
    aligned, valid = on_reference_grid(se2, 5, -3)
    expected = np.mean(((low.astype(np.float64) > 0.5) != (aligned > 0.5))[valid])
    got = rel.disagree_pixels({"bse_low": low, "se_low": se2}, ("bse_low", "se_low"))
    assert got == pytest.approx(expected, abs=1e-15) and got > 0.01


def test_disagree_pixels_three_views_and_coverage():
    c = canvas(2)
    maps = {"bse_low": window(c, 0, 0), "se_low": 0.8 * window(c, -4, 6) + 0.1,
            "bse_high": np.clip(window(c, 7, 2) + 0.15, 0, 1)}
    state = ("bse_low", "se_low", "bse_high")
    se, se_cov = on_reference_grid(maps["se_low"], -4, 6)
    bh, bh_cov = on_reference_grid(maps["bse_high"], 7, 2)
    bse_mask = (maps["bse_low"] + bh) / (1 + bh_cov) > 0.5  # bse_low covers every pixel
    expected = np.mean((bse_mask != (se > 0.5))[se_cov])  # covered by both detectors = se_low covers
    assert rel.disagree_pixels(maps, state) == pytest.approx(expected, abs=1e-15)


def test_disagree_pixels_with_a_failed_alignment_uses_the_unshifted_map():
    c = canvas(3)
    low = window(c, 0, 0)
    unrelated = window(canvas(99, sigma=2), 0, 0)
    assert not fuse.estimate_shift(low, unrelated).ok
    expected = np.mean((low > 0.5) != (unrelated > 0.5))  # unshifted, every pixel covered
    assert rel.disagree_pixels({"bse_low": low, "se_low": unrelated}, ("bse_low", "se_low")) == expected


def three_maps():
    c = canvas(5)
    return {"bse_low": window(c, 0, 0).astype(np.float16),
            "se_low": (0.8 * window(c, 5, -3) + 0.1).astype(np.float16),
            "bse_high": window(c, -7, 9).astype(np.float16),
            "se_high": window(canvas(98, sigma=2), 0, 0).astype(np.float16)}  # unrelated


ENTRIES = {v: entry(np.linspace(0.2, 0.3, 8) * (k + 1)) for k, v in enumerate(VIEWS4)}


def test_state_features_in_each_fusion_mode():
    maps = three_maps()
    single = rel.state_features(maps, ENTRIES, ("bse_low",))
    assert single.mode == "single" and set(single.features) == set(rel.FEATURES[:5])
    assert single.features == {**rel.map_features(maps["bse_low"]),
                               "tta_spread": rel.tta_spread(ENTRIES, ["bse_low"])}
    assert single.fraction == fuse.fuse_views({"bse_low": maps["bse_low"]}).fraction
    state = ("bse_low", "se_low", "bse_high")
    pixel = rel.state_features(maps, ENTRIES, state)
    f = fuse.fuse_views({v: maps[v] for v in state})
    assert pixel.mode == f.mode == "pixel" and pixel.fraction == f.fraction
    for name, value in rel.map_features(f.fused_map).items():
        assert pixel.features[name] == value
    assert pixel.features["disagree_frac"] == rel.disagree_frac(f.per_view_fractions, state)
    assert pixel.features["disagree_pixels"] == rel.disagree_pixels(maps, state)
    assert pixel.features["tta_spread"] == pytest.approx(np.mean([np.std(ENTRIES[v]["member_fraction_p50"])
                                                                   for v in state]), abs=1e-15)
    # an unrelated se_high: fraction mean, map features averaged over the own unshifted maps
    state = VIEWS4
    fm = rel.state_features(maps, ENTRIES, state)
    assert fm.mode == "fraction_mean" and fm.fusion.fused_map is None
    assert fm.fraction == np.mean([np.mean(maps[v].astype(np.float32) > 0.5) for v in state])
    for name in rel.MAP_FEATURES:
        assert fm.features[name] == pytest.approx(np.mean([rel.map_features(maps[v])[name] for v in state]), abs=1e-15)
    # one detector only: no disagreement features
    bse_only = rel.state_features(maps, ENTRIES, ("bse_low", "bse_high"))
    assert set(bse_only.features) == set(rel.FEATURES[:5]) and not rel.has_disagreement(("bse_low", "bse_high"))


def test_check_state():
    assert rel.check_state("bse_low+bse_high") == ("bse_low", "bse_high")
    assert rel.check_state(["bse_low"]) == ("bse_low",)
    for bad in ("se_low+bse_low", "bse_low+bse_low", "bse_low+tem", "", ()):
        with pytest.raises(ValueError):
            rel.check_state(bad)
    assert [rel.state_name(s) for s in rel.DEFAULT_STATES] == [
        "bse_low", "bse_low+se_low", "bse_low+se_low+bse_high"]
    assert rel.state_feature_names(("bse_low",)) == list(rel.FEATURES[:5])
    assert rel.state_feature_names(("bse_low", "se_high")) == list(rel.FEATURES)


# ------------------------------------------------------------------- ridge


def test_ridge_is_the_quality_gate_algebra(monkeypatch):
    """QualityGate.fit run on chosen features and errors (fake threshold model and dataset)
    gives the same centre, scale and coefficients, and error_score the same clipped
    prediction."""
    rng = np.random.default_rng(0)
    regions = [{"roi": f"r{i}", "specimen": f"s{i % 2}"} for i in range(8)]
    feats = {r["roi"]: tuple(rng.normal(size=3) * [1, 10, 0.1] + [0, 3, 1]) for r in regions}
    truth = {r["roi"]: rng.uniform(0.1, 0.5) for r in regions}
    errs = {r["roi"]: rng.uniform(0, 0.1) for r in regions}

    class FakeThresholdModel:
        def __init__(self, method):
            pass

        def fit(self, regions, images, labels):
            return self

        def predict(self, image, view):  # the fake dataset's image is the region name
            return Prediction(None, truth[image] + errs[image], feats[image])

    class FakeDataset:
        def image(self, roi, view):
            return roi

        def label(self, roi):
            return np.array([truth[roi]])

    monkeypatch.setattr(core, "ThresholdModel", FakeThresholdModel)
    gate = QualityGate().fit(regions, FakeDataset(), "fitted")
    order = [r["roi"] for s in ("s0", "s1") for r in regions if r["specimen"] == s]  # QualityGate's order
    x = np.array([feats[roi] for roi in order])
    y = np.array([abs(truth[roi] + errs[roi] - truth[roi]) for roi in order])
    center, scale, coef = rel.ridge_fit(x, y)
    np.testing.assert_allclose(center, gate.center, rtol=1e-14, atol=0)
    np.testing.assert_allclose(scale, gate.scale, rtol=1e-14, atol=0)
    np.testing.assert_allclose(coef, gate.coefficients, rtol=1e-12, atol=1e-15)
    model = rel.fit_model(dict(zip(rel.STARTER_FEATURES, x.T)), y, rel.STARTER_FEATURES)
    clipped = 0
    for signs in itertools.product((-30, 0, 30), repeat=3):
        point = center + np.array(signs) * scale
        raw = float(np.r_[1, (point - gate.center) / gate.scale] @ gate.coefficients)
        clipped += raw < 0
        ours = model.predict(dict(zip(rel.STARTER_FEATURES, point)))
        assert ours == pytest.approx(gate.error_score(Prediction(None, 0.0, tuple(point))), abs=1e-14)
        assert ours == max(0.0, ours) and (raw >= 0 or ours == 0.0)
    assert clipped > 0  # the clip was exercised


def test_prediction_is_clipped_at_zero_and_m0_is_the_mean():
    table = {"sdc": np.arange(8.0)}
    y = np.array([0, 0, 0, 0, 10, 10, 10, 10.0])
    model = rel.fit_model(table, y, ("sdc",))
    raw = model.coefficients[0] + model.coefficients[1] * (-100 - model.center[0]) / model.scale[0]
    assert raw < 0 and model.predict({"sdc": -100.0}) == 0.0
    assert model.predict({"sdc": 100.0}) > 10
    m0 = rel.fit_model(table, y, ())
    assert m0.constant and m0.features == () and m0.predict({}) == 5.0 and m0.predict({"sdc": 1e9}) == 5.0
    assert rel.RiskModel((), (), (), (-2.0,), True).predict({}) == 0.0


def test_non_finite_feature_or_prediction_raises_instead_of_accepting():
    table = {"sdc": np.arange(8.0), "thr_sens": np.linspace(0, 1, 8)}
    model = rel.fit_model(table, np.arange(8.0), ("sdc", "thr_sens"))
    assert np.isfinite(model.predict({"sdc": 3.0, "thr_sens": 0.5}))
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="non-finite feature"):
            model.predict({"sdc": bad, "thr_sens": 0.5})
    overflowing = rel.RiskModel(("sdc",), (0.0,), (1e-300,), (0.0, 1e10), False)
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="non-finite raw"):  # finite input
        overflowing.predict({"sdc": 1e10})
    with pytest.raises(ValueError, match="non-finite raw"):
        rel.RiskModel((), (), (), (np.nan,), True).predict({})
    with pytest.raises(ValueError, match="non-finite raw"):
        rel.RiskModel(("sdc",), (0.0,), (1.0,), (1.0, np.nan), False).predict({"sdc": 1.0})
    maps = three_maps()
    models = {"bse_low": rel.RiskModel(("sdc",), (0.0,), (1.0,), (np.inf, 1.0), False)}
    with pytest.raises(ValueError):  # never max(0, nan) = 0, an accept
        rel.assess(models, maps, ENTRIES, ("bse_low",))


def test_zero_variance_feature_does_not_crash():
    table = {"uncertain_share": np.full(8, 0.2), "sdc": np.linspace(0.8, 0.9, 8)}
    y = np.linspace(1, 8, 8)
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        single = rel.fit_model(table, y, ("uncertain_share",))
        assert single.scale == (rel.MIN_SCALE,) and single.coefficients[1] == pytest.approx(0, abs=1e-9)
        assert single.predict({"uncertain_share": 0.7}) == pytest.approx(np.mean(y), rel=1e-6)
        pair = rel.fit_model(table, y, ("uncertain_share", "sdc"))
        assert np.isfinite(pair.predict({"uncertain_share": 0.3, "sdc": 0.85}))
        errors = rel.loo_errors(table, y, ("uncertain_share", "sdc"))
        assert errors.shape == (8,) and np.all(np.isfinite(errors))
        sel = rel.select_model(table, y)
        assert np.isfinite(sel.scores[sel.model.features])


def ridge_by_augmentation(x, y, x_new):
    """Independent ridge: augmented least squares, population std by hand, clipped."""
    c = x.mean(0)
    s = np.maximum(np.sqrt(((x - c) ** 2).mean(0)), 1e-5)
    z = np.column_stack([np.ones(len(x)), (x - c) / s])
    root = np.diag(np.sqrt([1e-6] + [1.0] * x.shape[1]))
    beta = np.linalg.lstsq(np.vstack([z, root]), np.r_[y, np.zeros(x.shape[1] + 1)], rcond=None)[0]
    return max(0.0, float(np.r_[1, (x_new - c) / s] @ beta))


def test_leave_one_out_matches_a_brute_force_loop():
    rng = np.random.default_rng(4)
    table = {f: rng.uniform(0, 1, 8) * (k + 1) for k, f in enumerate(rel.FEATURES)}
    y = rng.uniform(0, 12, 8)
    for cand in rel.candidates(rel.FEATURES):
        x = np.column_stack([table[f] for f in cand])
        brute = [abs(ridge_by_augmentation(np.delete(x, i, 0), np.delete(y, i), x[i]) - y[i]) for i in range(8)]
        np.testing.assert_allclose(rel.loo_errors(table, y, cand), brute, rtol=1e-9, atol=1e-10)
    m0 = [abs(np.mean(np.delete(y, i)) - y[i]) for i in range(8)]
    np.testing.assert_allclose(rel.loo_errors(table, y, ()), m0, rtol=1e-14, atol=1e-14)
    # in-sample error is smaller than leave-one-out error: the two are not interchangeable
    model = rel.fit_model(table, y, ("sdc",))
    in_sample = np.mean([abs(model.predict({"sdc": v}) - t) for v, t in zip(table["sdc"], y)])
    assert in_sample < np.mean(rel.loo_errors(table, y, ("sdc",)))


def test_candidates_and_their_order():
    all7 = rel.candidates(reversed(rel.FEATURES))  # order comes from the numbering, not the input
    assert all7[:7] == [(f,) for f in rel.FEATURES]
    assert all7[7:] == list(itertools.combinations(rel.FEATURES, 2))
    assert len(all7) == 28 and all7[7] == ("uncertain_share", "thr_sens")
    assert all7[-1] == ("disagree_frac", "disagree_pixels")
    stage1 = rel.candidates(rel.FEATURES[:5])
    assert len(stage1) == 15 and not any(f in c for c in stage1 for f in rel.DISAGREEMENT_FEATURES)
    assert stage1[5:] == list(itertools.combinations(rel.FEATURES[:5], 2))


def scores_for(available, default=2.0, **overrides):
    s = {c: default for c in rel.candidates(available)}
    s[()] = default
    for key, value in overrides.items():
        s[tuple(key.split("__")) if key != "M0" else ()] = value
    return s


STAGE1 = rel.FEATURES[:5]


def test_fallback_to_m0_without_detector_disagreement():
    cases = [  # (sdc's score, M0's score, expected choice)
        (1.0, 1.5, ("sdc",)),
        (1.5 - 2e-12, 1.5, ("sdc",)),  # strictly lower by more than 1e-12
        (1.5 - 1e-12, 1.5, ()),  # a tie: M0
        (1.5, 1.5, ()),
        (1.6, 1.5, ()),
    ]
    for sdc, m0, expected in cases:
        chosen, best, used, reason = rel.choose(scores_for(STAGE1, sdc=sdc, M0=m0), STAGE1)
        assert best == ("sdc",) and chosen == expected, (sdc, m0)
        assert used == (expected == ()) and ("not strictly below" in reason) == used


def test_ties_go_to_fewer_features_then_the_fixed_order():
    s = scores_for(STAGE1, M0=5.0, thr_sens=1.0, uncertain_share__thr_sens=1.0 - 0.5e-12)
    assert rel.choose(s, STAGE1)[0] == ("thr_sens",)  # tie: the single beats the pair
    s = scores_for(STAGE1, M0=5.0, thr_sens=1.0, uncertain_share__thr_sens=1.0 - 2e-12)
    assert rel.choose(s, STAGE1)[0] == ("uncertain_share", "thr_sens")  # not a tie
    s = scores_for(STAGE1, M0=5.0, sdc=1.0, thr_sens=1.0 + 0.5e-12)
    assert rel.choose(s, STAGE1)[0] == ("thr_sens",)  # tie: the earlier feature
    s = scores_for(STAGE1, M0=5.0, sdc=1.0, thr_sens=1.0 + 2e-12)
    assert rel.choose(s, STAGE1)[0] == ("sdc",)
    s = scores_for(STAGE1, M0=5.0, thr_sens__tta_spread=1.0, uncertain_share__tta_spread=1.0)
    assert rel.choose(s, STAGE1)[0] == ("uncertain_share", "tta_spread")  # pairs: lexicographic order


def test_fallback_to_disagree_frac_with_detector_disagreement():
    all7 = rel.FEATURES
    # M0 is never chosen here, however low its score
    chosen, best, used, _ = rel.choose(scores_for(all7, M0=0.1, disagree_frac=1.0, uncertain_share=0.9), all7)
    assert (chosen, best, used) == (("uncertain_share",), ("uncertain_share",), False)
    # a tie with disagree_frac alone: disagree_frac, although uncertain_share comes first in order
    chosen, best, used, reason = rel.choose(
        scores_for(all7, M0=0.1, disagree_frac=1.0, uncertain_share=1.0 - 0.5e-12), all7)
    assert (chosen, best, used) == (("disagree_frac",), ("uncertain_share",), True) and "not strictly" in reason
    chosen, _, used, _ = rel.choose(scores_for(all7, M0=0.1, disagree_frac=1.0, sdc__disagree_pixels=1.0 - 2e-12), all7)
    assert chosen == ("sdc", "disagree_pixels") and not used
    # disagree_frac alone is the best candidate: chosen, no fallback needed
    chosen, best, used, _ = rel.choose(scores_for(all7, M0=0.1, disagree_frac=0.5), all7)
    assert chosen == best == ("disagree_frac",) and not used


def test_select_model_falls_back_to_m0_on_constant_errors_and_refits_on_all():
    rng = np.random.default_rng(1)
    table = {f: rng.uniform(0, 1, 8) for f in STAGE1}
    y = np.full(8, 3.0)
    sel = rel.select_model(table, y)
    assert sel.scores[()] == 0.0 and min(sel.scores[c] for c in rel.candidates(STAGE1)) > 0
    assert sel.model.constant and sel.fallback == () and sel.fallback_used
    assert sel.model.predict({}) == 3.0
    y = rng.uniform(0, 10, 8)
    sel = rel.select_model(table, y)
    assert sel.model == rel.fit_model(table, y, sel.model.features)  # refitted on all regions
    assert set(sel.scores) == set(rel.candidates(STAGE1)) | {()}
    for c, e in sel.loo_errors.items():
        assert sel.scores[c] == np.mean(e) and len(e) == 8


def test_planted_signal_is_selected_and_predicts_hand_values():
    rng = np.random.default_rng(11)
    u = rng.uniform(0.01, 0.15, 8)
    table = {f: rng.uniform(0, 1, 8) for f in rel.FEATURES}
    table["uncertain_share"] = u
    y = 60 * u + 0.5  # calibration errors (pp) generated from uncertain_share alone
    sel = rel.select_model(table, y)
    assert sel.model.features == ("uncertain_share",) and not sel.fallback_used
    # hand values: standardised column sums to 0 and its squares to n, so the normal
    # equations are diagonal: intercept = sum(y) / (n + 1e-6), slope = sum(z y) / (n + 1)
    c, s = u.mean(), np.sqrt(np.mean((u - u.mean()) ** 2))
    z = (u - c) / s
    intercept, slope = y.sum() / (8 + 1e-6), (z * y).sum() / (8 + 1)
    for new in (-0.1, 0.0, 0.02, 0.09, 0.3):
        hand = max(0.0, intercept + slope * (new - c) / s)
        others = {f: 0.5 for f in rel.FEATURES}
        assert sel.model.predict({**others, "uncertain_share": new}) == pytest.approx(hand, rel=1e-9, abs=1e-12)
    assert intercept + slope * (-0.1 - c) / s < 0 and sel.model.predict({"uncertain_share": -0.1}) == 0.0


def test_spearman_against_scipy_and_undefined_cases():
    rng = np.random.default_rng(3)
    for _ in range(20):
        x, y = rng.integers(0, 5, 12).astype(float), rng.normal(size=12)  # ties in x
        assert rel.spearman(x, y) == pytest.approx(stats.spearmanr(x, y)[0], abs=1e-12)
    assert rel.spearman([1, 1, 1, 1], [1, 2, 3, 4]) is None
    assert rel.spearman([1, 2, 3, 4], [5, 5, 5, 5]) is None
    assert rel.spearman([1.0], [2.0]) is None
    assert rel.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)


def test_extrapolation_flags():
    table = {"sdc": np.array([0.8, 0.9]), "thr_sens": np.array([0.01, 0.05])}
    ranges = rel.calibration_range(table)
    assert ranges == {"sdc": (0.8, 0.9), "thr_sens": (0.01, 0.05)}
    model = rel.fit_model(table, [1.0, 2.0], ("sdc",))
    assert rel.extrapolated(model, {"sdc": 0.9, "thr_sens": 9.0}, ranges) == {"sdc": False}
    assert rel.extrapolated(model, {"sdc": 0.95}, ranges) == {"sdc": True}
    assert rel.extrapolated(rel.fit_model(table, [1.0, 2.0], ()), {}, ranges) == {}


def test_assess_and_frozen_models_round_trip():
    maps = three_maps()
    state = ("bse_low", "se_low")
    table = {f: np.linspace(0.01, 0.2, 8) * (k + 1) for k, f in enumerate(rel.FEATURES)}
    model = rel.fit_model(table, np.linspace(1, 9, 8), ("uncertain_share", "disagree_pixels"))
    doc = {"folds": {"outer_X": {"states": {"bse_low+se_low": {"chosen": {"model": model.to_dict()}}}}}}
    models = rel.chosen_models(doc, "outer_X")
    assert models["bse_low+se_low"] == model == rel.RiskModel.from_dict(model.to_dict())
    a = rel.assess(models, maps, ENTRIES, state)
    est = rel.state_features(maps, ENTRIES, state)
    assert (a.fraction, a.mode, a.features) == (est.fraction, est.mode, est.features)
    assert a.predicted_error_pp == model.predict(est.features)
    assert a.accept == (a.predicted_error_pp <= rel.TOLERANCE_PP) and rel.TOLERANCE_PP == 5.0
    strict = rel.assess(models, maps, ENTRIES, state, tolerance_pp=a.predicted_error_pp)
    loose = rel.assess(models, maps, ENTRIES, state, tolerance_pp=np.nextafter(a.predicted_error_pp, 0))
    assert strict.accept and not loose.accept  # accept means predicted <= tolerance
    assert rel.accepted(5.0) and not rel.accepted(np.nextafter(5.0, 6.0)) and rel.accepted(0.0)
