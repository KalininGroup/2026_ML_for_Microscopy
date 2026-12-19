"""Unit and contract tests for Role C inference and submission utilities."""
import csv
import numpy as np
import pytest

from cascade_hunters.io import theory_index, load_theory, load_experiment
from cascade_hunters.forward import Grid, LEVELS, PROFILES, make_pseudo, params_for
from ch_team.interfaces import Prediction
from ch_team.inference import infer, predict, tolerance_point_estimate, write_submission


def test_tolerance_point_estimate_bridges_bimodal():
    idx = theory_index()
    p = np.zeros(len(idx), dtype=float)
    hits = 0
    for i, r in enumerate(idx):
        if abs(r["theta"] - 1.02) < 1e-6 and abs(r["eps"] - 6.0) < 1e-6 and abs(r["w0w1"] - 0.8) < 1e-6:
            p[i] = 0.5
            hits += 1
        elif abs(r["theta"] - 1.06) < 1e-6 and abs(r["eps"] - 6.0) < 1e-6 and abs(r["w0w1"] - 0.8) < 1e-6:
            p[i] = 0.5
            hits += 1
    assert hits == 2
    theta_hat, eps_hat, w_hat = tolerance_point_estimate(p, idx)
    assert theta_hat == pytest.approx(1.04)
    assert eps_hat == pytest.approx(6.0)
    assert w_hat == pytest.approx(0.8)


def test_tolerance_point_estimate_stays_on_confident_mode():
    idx = theory_index()
    p = np.zeros(len(idx), dtype=float)
    i_mode = next(
        i for i, r in enumerate(idx)
        if abs(r["theta"] - 1.06) < 1e-6 and abs(r["eps"] - 4.0) < 1e-6 and abs(r["w0w1"] - 0.8) < 1e-6
    )
    i_nbr = next(
        i for i, r in enumerate(idx)
        if abs(r["theta"] - 1.06) < 1e-6 and abs(r["eps"] - 6.0) < 1e-6 and abs(r["w0w1"] - 0.8) < 1e-6
    )
    p[i_mode] = 0.992
    p[i_nbr] = 0.008
    theta_hat, eps_hat, w_hat = tolerance_point_estimate(p, idx)
    assert theta_hat == pytest.approx(1.06)
    assert eps_hat == pytest.approx(4.0)
    assert w_hat == pytest.approx(0.8)


def test_predict_contract_and_hard_miscalibrated():
    idx = theory_index()
    r = next(row for row in idx if row["name"] == "th1.06_xi10_eps6")
    rng = np.random.default_rng(12345)
    params = params_for(PROFILES["miscalibrated"], LEVELS["hard"], rng, jitter=(0.7, 1.3))
    pe = make_pseudo(load_theory(r["name"]), params, Grid.like("wong2020-low"), rng, max_nu_gap=0.151)

    pred = predict(pe)
    assert isinstance(pred, Prediction)
    assert pred.posterior is not None
    assert len(pred.posterior) == len(idx) == 86
    assert sum(pred.posterior.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(np.isfinite(v) and v > 0 for v in (pred.theta_sigma, pred.eps_sigma, pred.w0w1_sigma))

    row = pred.row("pe_0001")
    assert set(row) == {"id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"}

    # Should achieve a near-hit on this hard miscalibrated item
    assert abs(pred.theta - r["theta"]) <= 0.021
    assert abs(pred.eps - r["eps"]) <= 1.0001
    assert pred.w0w1 == pytest.approx(r["w0w1"])


def test_write_submission_columns(tmp_path):
    rows = [
        Prediction(1.06, 6.0, 0.8, 0.01, 0.4, 0.01).row("pe_0001"),
        Prediction(1.04, 7.0, 0.9, 0.01, 0.5, 0.01).row("pe_0002"),
    ]
    out = write_submission(rows, tmp_path / "sub.csv")
    with open(out, newline="") as f:
        reader = list(csv.DictReader(f))
    assert len(reader) == 2
    assert list(reader[0].keys()) == ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]


def test_predict_handles_narrow_real_experiment():
    exp = load_experiment("oh2021", "fig1c")
    pred = predict(exp)
    assert isinstance(pred, Prediction)
    assert pred.posterior is not None
    assert len(pred.posterior) == 86
    assert sum(pred.posterior.values()) == pytest.approx(1.0, abs=1e-6)
    assert np.isfinite(pred.theta) and np.isfinite(pred.eps) and np.isfinite(pred.w0w1)


def test_predict_handles_hard_warm_broad_th110():
    idx = theory_index()
    r = next(row for row in idx if row["name"] == "th1.10_xi10_eps10")
    rng = np.random.default_rng(777)
    params = params_for(PROFILES["warm-broad"], LEVELS["hard"], rng, jitter=(0.7, 1.3))
    pe = make_pseudo(load_theory(r["name"]), params, Grid.like("wong2020-low"), rng, max_nu_gap=0.151)

    pred = predict(pe)
    assert abs(pred.theta - r["theta"]) <= 0.021
    assert abs(pred.eps - r["eps"]) <= 1.0001
    assert pred.w0w1 == pytest.approx(r["w0w1"])


def test_infer_pinned_axes_respects_bounds_on_real_data():
    exp = load_experiment("wong2020", "fig1c_low_res")
    cal = exp["panel_meta"]["gate_to_filling"]
    dv0, vc0 = cal["V_per_nu"], cal["V_g_cnp"]
    pred, ax = infer(exp, dv_rel_tol=0.01, vcnp_tol=0.5)
    assert isinstance(pred, Prediction)
    assert abs(ax.dv_per_nu - dv0) <= 0.01 * dv0 + 1e-6
    assert abs(ax.v_cnp - vc0) <= 0.5 + 1e-6


def test_no_fit_raises_instead_of_fake_answer():
    from ch_team.inference import NoFitError
    rng = np.random.default_rng(5)
    r = theory_index()[0]
    pe = make_pseudo(load_theory(r["name"]), params_for(PROFILES["noisy-tip"], LEVELS["easy"], rng),
                     Grid.like("wong2020-low"), rng, max_nu_gap=0.151)
    keep = np.abs(np.asarray(pe["gate"])) < 4.0                # ~0.8 nu of gate: too narrow to score
    narrow = dict(pe, gate=np.asarray(pe["gate"])[keep], didv=np.asarray(pe["didv"])[:, keep])
    one_col = dict(pe, gate=np.asarray(pe["gate"])[:1], didv=np.asarray(pe["didv"])[:, :1])
    for bad in (narrow, one_col):
        with pytest.raises(NoFitError):
            predict(bad)


def test_infer_diagnostics_contract():
    from ch_team.inference import infer_diagnostics
    rng = np.random.default_rng(11)
    rows = theory_index()
    for theta, edge in ((1.04, False), (1.10, True)):
        r = next(r for r in rows if abs(r["theta"] - theta) < 1e-6 and r["eps"] == 7)
        pe = make_pseudo(load_theory(r["name"]), params_for(PROFILES["noisy-tip"], LEVELS["easy"], rng),
                         Grid.like("wong2020-low"), rng, max_nu_gap=0.151)
        pred, ax, diag = infer_diagnostics(pe)
        assert pred == infer(pe)[0]
        assert 0.9 < diag["r_star"] <= 1.0                     # clean synthetic: near-perfect template match
        assert ("theta" in diag["at_bound"]) == edge            # grid-edge answer is flagged, interior is not


def test_pixel_mask_true_exclusion_ignores_garbage_pixels():
    from ch_team.inference import _get_matcher, _preprocess_didv, canonical_grid, infer_diagnostics

    rng = np.random.default_rng(17)
    r = next(r for r in theory_index() if abs(r["theta"] - 1.06) < 1e-6 and r["eps"] == 6)
    pe = make_pseudo(
        load_theory(r["name"]),
        params_for(PROFILES["noisy-tip"], LEVELS["easy"], rng),
        Grid.like("wong2020-low"),
        rng,
        max_nu_gap=0.151,
    )
    E_grid, nu_grid = canonical_grid()
    # 2D mask excluding |E| <= 10 mV AND a reset band near nu = 2.0
    pm = (np.abs(E_grid)[:, None] > 10.0) & (np.abs(nu_grid - 2.0)[None, :] > 0.35)
    pred_full, ax_full, _ = infer_diagnostics(pe)
    pred_clean, _, diag_clean = infer_diagnostics(pe, pixel_mask=pm, fixed_axes=ax_full)

    # 1) Column garbage inside masked-out |nu - 2.0| < 0.15 does not affect column-wise preprocessing.
    pe_dirty = dict(pe, didv=np.asarray(pe["didv"], dtype=float).copy())
    Vg = np.asarray(pe["gate"], dtype=float)
    nu_col = (Vg - ax_full.v_cnp) / ax_full.dv_per_nu
    bad_cols = np.abs(nu_col - 2.0) < 0.15
    assert int(bad_cols.sum()) >= 1
    pe_dirty["didv"][:, bad_cols] += rng.normal(0.0, 1e6, size=(len(pe["bias"]), int(bad_cols.sum())))
    pred_dirty, _, diag_dirty = infer_diagnostics(pe_dirty, pixel_mask=pm, fixed_axes=ax_full)
    assert pred_dirty == pred_clean
    assert np.isclose(diag_dirty["r_star"], diag_clean["r_star"], atol=1e-6)
    assert np.isclose(diag_clean["kept_frac"], float(pm.mean()))

    # 2) Row garbage inside masked-out |E| < 6 mV on preprocessed X is completely ignored by _eval_alpha.
    matcher = _get_matcher()
    X_clean, bias = _preprocess_didv(pe["didv"], pe["bias"])
    alpha = np.array([ax_full.v_cnp, ax_full.dv_per_nu, ax_full.c_nl, ax_full.de0, ax_full.gamma_tip])
    corrs_clean, _, _ = matcher._eval_alpha(X_clean, bias, Vg, alpha, pixel_mask=pm)
    X_dirty = X_clean.copy()
    bad_rows = np.abs(bias) < 6.0
    X_dirty[bad_rows, :] += rng.normal(0.0, 1e6, size=(int(bad_rows.sum()), len(Vg))).astype(np.float32)
    corrs_dirty, _, _ = matcher._eval_alpha(X_dirty, bias, Vg, alpha, pixel_mask=pm)
    assert np.allclose(corrs_dirty, corrs_clean, atol=1e-6)

    # 3) All-True pixel_mask matches unmasked _eval_alpha correlations to float32 tolerance.
    all_true = np.ones((len(E_grid), len(nu_grid)), dtype=bool)
    corrs_unmasked, _, _ = matcher._eval_alpha(X_clean, bias, Vg, alpha, pixel_mask=None)
    corrs_alltrue, _, _ = matcher._eval_alpha(X_clean, bias, Vg, alpha, pixel_mask=all_true)
    assert np.allclose(corrs_alltrue, corrs_unmasked, atol=1e-5)


def test_pixel_mask_all_false_raises_nofit():
    from ch_team.inference import NoFitError, canonical_grid, infer_diagnostics

    rng = np.random.default_rng(19)
    r = theory_index()[0]
    pe = make_pseudo(
        load_theory(r["name"]),
        params_for(PROFILES["noisy-tip"], LEVELS["easy"], rng),
        Grid.like("wong2020-low"),
        rng,
        max_nu_gap=0.151,
    )
    E_grid, nu_grid = canonical_grid()
    all_false = np.zeros((len(E_grid), len(nu_grid)), dtype=bool)
    with pytest.raises(NoFitError):
        infer_diagnostics(pe, pixel_mask=all_false)


def test_fixed_axes_preserves_axes_and_skips_refit():
    from ch_team.inference import AxisFit, canonical_grid, infer_diagnostics

    rng = np.random.default_rng(23)
    r = theory_index()[5]
    pe = make_pseudo(
        load_theory(r["name"]),
        params_for(PROFILES["miscalibrated"], LEVELS["medium"], rng),
        Grid.like("wong2020-low"),
        rng,
        max_nu_gap=0.151,
    )
    E_grid, _ = canonical_grid()
    _, ax_full, _ = infer_diagnostics(pe)
    custom_ax = AxisFit(
        v_cnp=ax_full.v_cnp + 0.12,
        dv_per_nu=ax_full.dv_per_nu - 0.05,
        c_nl=ax_full.c_nl,
        de0=ax_full.de0 + 0.2,
        gamma_tip=ax_full.gamma_tip,
    )
    _, ax_used, _ = infer_diagnostics(pe, pixel_mask=np.abs(E_grid) > 5.0, fixed_axes=custom_ax)
    assert ax_used == custom_ax


def test_load_extra_npz_matches_load_theory():
    from cascade_hunters.io import data_dir
    from ch_team.inference import load_extra_npz

    row = theory_index()[0]
    npz_path = data_dir() / "theory" / "ipt" / f"{row['name']}.npz"
    meta, cas = load_extra_npz(npz_path)
    ref = load_theory(row["name"])
    assert meta["name"] == row["name"]
    assert meta["theta"] == pytest.approx(row["theta"])
    assert meta["eps"] == pytest.approx(row["eps"])
    assert meta["w0w1"] == pytest.approx(row["w0w1"])
    assert np.allclose(cas.w, ref.w)
    assert np.allclose(cas.nu, ref.nu)
    assert np.allclose(cas.Af, ref.Af)
    assert np.allclose(cas.Ac, ref.Ac)


def test_extra_cascades_extends_grid_and_recovers_offgrid_theta():
    from cascade_hunters.io import TheoryCascade
    from ch_team.inference import CascadeMatcher

    rng = np.random.default_rng(31)
    # Use a distinct low-theta/low-eps spectral shape labeled as an off-grid theta=1.14 cascade.
    r0 = next(r for r in theory_index() if abs(r["theta"] - 1.00) < 1e-6 and r["eps"] == 4)
    base_cas = load_theory(r0["name"])
    cas_114 = TheoryCascade(
        w=base_cas.w * 1.15,  # stretched energy scale so it is distinguishable from every base cascade
        nu=base_cas.nu,
        Af=base_cas.Af,
        Ac=base_cas.Ac,
        meta=dict(base_cas.meta, name="th1.14_w0.8_xi10_eps6"),
    )
    meta_114 = {"name": "th1.14_w0.8_xi10_eps6", "theta": 1.14, "eps": 6.0, "w0w1": 0.8}

    m = CascadeMatcher(extra_cascades=[(meta_114, cas_114)])
    assert len(m.names) == 87
    assert m.thetas.max() == pytest.approx(1.14)

    pe = make_pseudo(
        cas_114,
        params_for(PROFILES["noisy-tip"], LEVELS["easy"], rng),
        Grid.like("wong2020-low"),
        rng,
        max_nu_gap=0.151,
    )
    pred, _, diag = m.infer_diagnostics(pe)
    assert pred.cascade == "th1.14_w0.8_xi10_eps6"
    assert pred.theta == pytest.approx(1.14)
    assert diag["r_star"] > 0.9

    r1 = theory_index()[10]
    cas_b = load_theory(r1["name"])
    meta_b = {"name": r1["name"], "theta": float(r1["theta"]), "eps": float(r1["eps"]), "w0w1": float(r1["w0w1"])}
    m_only = CascadeMatcher(extra_cascades=[(meta_114, cas_114), (meta_b, cas_b)], base_library=False)
    assert len(m_only.names) == 2
    pred_only, _, diag_only = m_only.infer_diagnostics(pe)
    assert pred_only.cascade == "th1.14_w0.8_xi10_eps6"
    assert "theta" in diag_only["at_bound"]  # two distinct thetas -> grid edge is meaningful

    with pytest.raises(ValueError, match="duplicate cascade name"):
        CascadeMatcher(extra_cascades=[(meta_b, cas_b)], base_library=True)
