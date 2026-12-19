"""Guards on D's real-data module (realdata.py). Owner: D."""
import inspect

import numpy as np
import pytest
import cascade_hunters as ch
from ch_team import realdata as rd
from ch_team.interfaces import Prediction

MAP_PANELS = [("wong2020", "fig1c_low_res"), ("wong2020", "fig1c_high_res"), ("wong2020", "fig3a"),
              ("wong2020", "fig3b"), ("oh2021", "fig1c"), ("oh2021", "fig1d"),
              ("choi2021natphys", "fig4a"), ("zhang2026", "fig1b")]
UNBIASED = {"censored": False, "eps_bias": 0.2}


def test_eps_correction_sign_convention():
    """If an IPT fit reads eps = 8 on a sample whose true eps is 6, eps_bias = +2 and the
    correction must bring it back: eps_corrected = eps_fit - eps_bias = 6."""
    bias = {"eps_bias": 8.0 - 6.0}
    assert rd.correct_eps(8.0, bias) == pytest.approx(6.0)
    assert rd.correct_eps(5.0, {"eps_bias": -1.5}) == pytest.approx(6.5)
    assert rd.correct_eps(8.0, {"eps_bias": None}) is None      # censored: no finite correction


def test_pinned_windows_toy_spectrum():
    """Peak at w = 0 for nu = 0.3..0.6, at w = 20 meV elsewhere; edges sit halfway between points."""
    nu = np.round(np.arange(0, 1.01, 0.1), 2)
    w = np.linspace(-60, 60, 241)
    A = np.array([np.exp(-((w - (0.0 if 0.3 <= n <= 0.6 else 20.0)) / 2) ** 2) for n in nu])
    (win,) = rd.pinned_windows(nu, w, A)
    assert win["start"] == pytest.approx(0.25) and win["reset"] == pytest.approx(0.65)
    assert win["width"] == pytest.approx(0.4) and not win["censored"]


# ----------------------------------------------------------------------------- by_interval
def test_by_interval_sums_disjoint_fragments():
    """Two fragments in (0, 1) separated by an unpinned gap: width counts pinned filling only."""
    wins = [dict(start=0.25, reset=0.35, width=0.10, censored=False),
            dict(start=0.45, reset=0.75, width=0.30, censored=False),
            dict(start=1.45, reset=1.85, width=0.40, censored=False)]
    out = rd.by_interval(wins)
    assert out[0]["width"] == pytest.approx(0.40) and out[0]["n_fragments"] == 2
    assert out[0]["start"] == pytest.approx(0.25) and out[0]["reset"] == pytest.approx(0.75)
    assert out[1]["n_fragments"] == 1 and out[1]["width"] == pytest.approx(0.40)


def test_by_interval_real_fragmented_cascade():
    """th1.08_w0.7_xi10_eps4 has a split window in (1, 2): [1.25, 1.35] + [1.45, 1.75]."""
    k1 = rd.by_interval(rd.pinned_windows(*rd._ipt("th1.08_w0.7_xi10_eps4")))[1]
    assert k1["n_fragments"] == 2
    assert k1["width"] == pytest.approx(0.40)                  # old max-min span gave 0.50
    assert k1["reset"] - k1["start"] == pytest.approx(0.50)


# ----------------------------------------------------------------------------- QMC
def test_qmc_rows_sorted_with_their_spectra():
    """cascade_plot_2 stores two occupation rows out of order (indices 135, 188). Every returned
    spectrum must be the file's row for that same occupation."""
    nu, w, A = rd._load_qmc_file("cascade_plot_2")
    assert np.all(np.diff(nu) > 0)
    d = np.loadtxt(ch.data_dir() / "theory/qmc/cascade_plot_2/aw_tot.dat")
    raw_occ = d[:, 0].reshape(len(nu), len(w))[:, 0]
    raw_A = d[:, 2].reshape(len(nu), len(w))
    assert np.any(np.diff(raw_occ) <= 0)                       # the file really is out of order
    for i in (133, 134, 135, 136, 188, 189, 190, 0, 324):
        j = int(np.flatnonzero(raw_occ == nu[i] + 12.0)[0])
        np.testing.assert_array_equal(A[i], raw_A[j])


def test_qmc_bias_reproduces_the_organisers_claim():
    """IPT windows narrower and resets earlier than CT-QMC #2, by far more than the QMC +/- side gap."""
    b = rd.qmc_bias()
    for k in rd.INTERVALS:
        assert b["delta_width"][k] < 0 and b["delta_reset"][k] < 0
        assert abs(b["delta_width"][k]) > 5 * abs(b["qmc_side_gap_width"][k])
    assert "single-point" in b["scope"] and len(b["not_comparable"]) == 9


def test_qmc_bias_non_monotonic_curve_gives_no_lower_bound():
    """IPT width(eps) peaks at eps = 9 (0.483) and drops at 10 (0.467): no finite bound on eps_bias."""
    b = rd.qmc_bias()
    assert b["ipt_width_vs_eps"][9] > b["ipt_width_vs_eps"][10]
    assert b["censored"] and b["unachievable_on_grid"] and b["eps_bias_lower_bound"] is None
    assert b["max_ipt_width"] == pytest.approx(0.4833, abs=1e-3) and b["eps_at_extreme_width"] == 9.0
    assert b["censored_at_eps"] == 10.0 and b["monotone_to_edge"] is False
    assert b["qmc_mean_width"] > b["max_ipt_width"]


def test_eps_censoring_monotone_curve_keeps_a_bound():
    c = rd._eps_censoring(0.9, {4: 0.3, 6: 0.4, 8: 0.5, 10: 0.6})
    assert c["monotone_to_edge"] and c["eps_bias_lower_bound"] == pytest.approx(4.0)


def test_strain_control_shrinks_windows_like_ipt_bias():
    s = rd.qmc_bias()["strain_control"]
    for k in rd.INTERVALS:
        assert s["delta_width_strain"][k] < -0.1 and s["delta_reset_strain"][k] < 0


def test_qmc_baseline_check_pushes_eps_to_grid_edge():
    q = rd.qmc_baseline_check()
    assert q["best"]["eps"] == 10.0 and q["true_point"]["eps"] == 6.0
    assert all(r["rank"] > 40 for r in q["twin_ranks"].values())
    s = q["best_by_w0w1"]
    assert abs(s[0.8]["score"] - s[0.9]["score"]) < 0.05       # w0/w1 barely distinguished


# ----------------------------------------------------------------------------- inputs to the fit
def test_twist_angle_is_stripped_everywhere():
    meta = {"twist_angle_deg": 1.06, "panels": {"a": {"twist_angle_deg": 1.05, "T": 6}}, "x": [{"twist_angle_deg": 1}]}
    assert "twist_angle_deg" not in str(rd.strip_twist(meta))
    assert meta["twist_angle_deg"] == 1.06                       # original untouched


@pytest.mark.parametrize("name,panel", MAP_PANELS)
def test_all_real_map_panels_are_leak_free(name, panel):
    pe = rd.build_pe(name, panel)
    assert set(pe["panel_meta"]) <= set(rd.PANEL_META_ALLOW) and "gate_to_filling" in pe["panel_meta"]
    for part in (pe["panel_meta"], pe["meta"]):
        assert "twist" not in str(part).lower()
    reported = ch.load_experiment(name, panel)["panel_meta"]["twist_angle_deg"]
    assert f"{reported}" not in str(pe["panel_meta"])


def test_zhang_fig1b_twist_note_does_not_leak():
    pe = rd.build_pe("zhang2026", "fig1b")
    assert "twist_angle_note" in ch.load_experiment("zhang2026", "fig1b")["panel_meta"]
    assert "1.06" not in str(pe["panel_meta"]) and "1.08" not in str(pe["panel_meta"])
    assert "twist_angle_note" not in str(pe)


@pytest.mark.parametrize("panel", ["fig2b_dmu_dn", "fig2c_mu"])
def test_non_map_panels_are_refused(panel):
    with pytest.raises(ValueError, match="not a dI/dV"):
        rd.build_pe("zhang2026", panel)
    fake = _FakeBackend()
    out = rd.fit_experiment("zhang2026", key=panel, bias={"censored": True}, backend=fake)
    assert out["status"] == "refused" and out["panels"][panel]["status"] == "refused"
    assert fake.calls == []


def test_panel_flags():
    assert any("field_T = 9" in f for f in rd.panel_flags("wong2020", "fig3b"))
    assert any("zoom-in" in f for f in rd.panel_flags("oh2021", "fig1d"))
    assert any("nu_2d" in f for f in rd.panel_flags("zhang2026", "fig1b"))
    assert rd.panel_flags("wong2020", "fig1c_low_res") == []


@pytest.mark.parametrize("name", ["hu2025", "xiao2026", "yu2022"])
def test_different_observables_are_refused(name):
    out = rd.fit_experiment(name)
    assert out["status"] == "refused" and out["panels"] == {}
    assert out["verdict"]["kind"] == "different observable"


@pytest.mark.parametrize("name,panel,dv", [("choi2021natphys", "fig4a", 1.287),
                                           ("zhang2026", "fig1b", 2.225),
                                           ("wong2020", "fig1c_low_res", 9.48)])
def test_pin_vcnp_tol_scales_with_lever_arm(name, panel, dv):
    """0.05 nu on every panel; the old fixed 0.5 V was 0.39 nu on Choi, wider than C's free bound."""
    kw = rd.pin_kwargs(rd.build_pe(name, panel)["panel_meta"])
    assert kw["dv_rel_tol"] == 0.01
    assert kw["vcnp_tol"] == pytest.approx(0.05 * dv, rel=1e-3)
    assert kw["vcnp_tol"] / dv < 0.211


# ----------------------------------------------------------------------------- verdicts
def test_censored_bias_refuses_eps_as_biased():
    v = rd.blind_verdicts(Prediction(1.04, 6.0, 0.8), {"censored": True, "eps_bias": None})
    assert v["eps"]["verdict"] == "refused" and v["eps"]["kind"] == "biased"
    v = rd.blind_verdicts(Prediction(1.04, 6.0, 0.8, eps_sigma=2.0), UNBIASED, sigmas_trusted=True)
    assert v["eps"]["kind"] == "imprecise"


def test_real_data_sigmas_are_ignored_by_default():
    """C's real-data sigmas are uncalibrated (D-037): neither a huge nor a tiny sigma may decide a verdict."""
    v = rd.blind_verdicts(Prediction(1.04, 6.0, 0.8, theta_sigma=0.5, eps_sigma=2.0), UNBIASED)
    assert v["eps"]["verdict"] == "provisional" and v["theta"]["verdict"] == "provisional"
    v = rd.blind_verdicts(Prediction(1.04, 6.0, 0.8, theta_sigma=1e-4), UNBIASED)
    assert v["theta"]["verdict"] == "provisional" and v["theta"]["kind"] == "uncalibrated-sigma"


def test_blind_verdicts_cannot_see_the_reported_angle():
    params = inspect.signature(rd.blind_verdicts).parameters
    assert not any("check" in p or "report" in p for p in params)
    v = rd.blind_verdicts(Prediction(1.06, 6.0, 0.8), UNBIASED, axis_sensitive=False)
    assert "supported" not in str(v)
    assert v["w0w1"] == dict(verdict="refused", kind="uncalibrated", why=v["w0w1"]["why"])


def test_theta_kinds():
    v = rd.blind_verdicts(Prediction(1.08, 8.0, 0.7), UNBIASED)          # 0.7 slice stops at 1.08
    assert v["theta"]["kind"] == "boundary-capped"
    v = rd.blind_verdicts(Prediction(1.04, 8.0, 0.8), UNBIASED, axis_sensitive=True)
    assert v["theta"]["kind"] == "axis-sensitive" and "uncalibrated-sigma" in v["theta"]["kinds"]
    assert rd.theta_range(0.7) == (1.0, 1.08) and rd.theta_range(0.8) == (1.0, 1.1)


@pytest.mark.parametrize("theta,reported,status", [(1.06, 1.06, "agrees_within_tol"),
                                                   (1.08, 1.06, "agrees_within_tol"),
                                                   (1.00, 1.06, "disagrees"),
                                                   (1.08, 1.13, "reported_outside_grid"),
                                                   (1.06, None, "unavailable")])
def test_post_fit_check_statuses(theta, reported, status):
    assert rd.post_fit_check(Prediction(theta, 6.0, 0.8), reported)["status"] == status
    assert rd.post_fit_check(None, 1.06)["status"] == "unavailable"


# ----------------------------------------------------------------------------- D-037 contract
class _FakeBackend:
    """Stands in for C's inference: records every pe it receives and every infer() kwarg.
    theta is looked up per panel (pinned) and +0.04 deg off when the axes are free."""
    THETA = {"fig1c_low_res": 1.06, "fig1c_high_res": 1.00, "fig1c": 1.08, "fig4a": 1.06, "fig1b": 1.00}

    def __init__(self):
        self.calls = []

    def infer(self, pe, **kw):
        from ch_team.interfaces import AxisFit
        self.calls.append((pe, kw))
        dv = pe["panel_meta"]["gate_to_filling"]["V_per_nu"]
        th = self.THETA.get(pe["meta"]["panel"], 1.04)
        theta = th if kw else round(th + 0.04, 2)
        eps = 8.0 if pe["meta"]["dataset"] == "oh2021" else 4.0
        return Prediction(theta, eps, 0.8, theta_sigma=1e-4, eps_sigma=0.1), AxisFit(dv_per_nu=dv)


def test_pe_forwards_stripped_panel_meta():
    pe = rd.build_pe("choi2021natphys", "fig4a")
    assert pe["panel_meta"]["gate_to_filling"]["V_per_nu"] == pytest.approx(1.29, abs=0.01)
    assert "twist_angle_deg" not in str(pe)
    assert {"bias", "gate", "didv", "panel_meta", "meta"} <= set(pe)


def test_default_panels_are_the_validated_ones():
    fake = _FakeBackend()
    out = rd.fit_experiment("wong2020", bias={"censored": True, "eps_bias": None}, backend=fake)
    assert list(out["panels"]) == ["fig1c_low_res", "fig1c_high_res"]
    assert all(r["label"] == "validated" for r in out["panels"].values())
    one = rd.fit_experiment("wong2020", key="fig3a", bias={"censored": True}, backend=fake)
    assert one["panels"]["fig3a"]["label"] == "unvalidated"


def test_free_and_pinned_fits_are_both_reported():
    fake = _FakeBackend()
    r = rd.fit_experiment("oh2021", bias={"censored": True}, backend=fake)["panels"]["fig1c"]
    assert set(r["fits"]) == {"free", "pinned"} and r["primary"] == "pinned"
    assert r["fits"]["free"]["theta"] == 1.12 and r["fits"]["pinned"]["theta"] == 1.08
    assert r["fits"]["pinned"]["axes"]["dv_per_nu"] == pytest.approx(12.12)
    assert r["axis_sensitive"] is True and r["sigmas_trusted"] is False
    assert [kw for _, kw in fake.calls] == [{}, rd.pin_kwargs(fake.calls[0][0]["panel_meta"])]
    assert all("twist" not in str(pe).lower() for pe, _ in fake.calls)
    assert r["blind_verdicts"]["eps"]["kind"] == "biased"
    assert r["post_fit_check"]["status"] == "reported_outside_grid"      # authors say 1.13


def test_matching_angle_stays_provisional_and_mismatch_says_disagrees():
    """choi fits 1.06 = reported: post-fit agrees, blind theta still provisional (no circularity).
    zhang fits 1.00 vs reported 1.06: 'disagrees', never 'no independent confirmation'."""
    fake = _FakeBackend()
    c = rd.fit_experiment("choi2021natphys", bias=UNBIASED, backend=fake)["panels"]["fig4a"]
    assert c["post_fit_check"]["status"] == "agrees_within_tol"
    assert c["blind_verdicts"]["theta"]["verdict"] == "provisional"
    z = rd.fit_experiment("zhang2026", bias=UNBIASED, backend=fake)["panels"]["fig1b"]
    assert z["post_fit_check"]["status"] == "disagrees" and z["post_fit_check"]["delta"] == pytest.approx(-0.06)
    for r in (c, z):
        assert "supported" not in str(r["blind_verdicts"])
        assert "no independent confirmation" not in str(r)


class _EpsOnlyShiftBackend:
    """Free and pinned fits agree on theta and w0/w1; only eps moves (by 3, outside its box)."""
    def infer(self, pe, **kw):
        from ch_team.interfaces import AxisFit
        post = {"th1.04_xi10_eps4": 0.6, "th1.04_xi10_eps7": 0.25, "th1.06_xi10_eps4": 0.1,
                "th1.02_xi10_eps4": 0.05}
        return (Prediction(1.04, 4.0 if kw else 7.0, 0.8, posterior=None if kw else post),
                AxisFit(dv_per_nu=pe["panel_meta"]["gate_to_filling"]["V_per_nu"]))


def test_eps_only_axis_shift_does_not_mark_theta_axis_sensitive():
    r = rd.fit_experiment("choi2021natphys", bias=UNBIASED, backend=_EpsOnlyShiftBackend())["panels"]["fig4a"]
    assert r["axis_sensitive"] is True and r["theta_axis_sensitive"] is False   # full box vs theta only
    th = r["blind_verdicts"]["theta"]
    assert "axis-sensitive" not in th["kinds"] and th["kind"] == "uncalibrated-sigma"
    # a real theta shift still marks it (FakeBackend: free = pinned + 0.04 deg)
    o = rd.fit_experiment("oh2021", bias=UNBIASED, backend=_FakeBackend())["panels"]["fig1c"]
    assert o["theta_axis_sensitive"] is True and "axis-sensitive" in o["blind_verdicts"]["theta"]["kinds"]


def test_pack_keeps_posterior_diagnostics():
    r = rd.fit_experiment("choi2021natphys", bias=UNBIASED, backend=_EpsOnlyShiftBackend())["panels"]["fig4a"]
    free, pinned = r["fits"]["free"], r["fits"]["pinned"]
    assert free["max_p"] == pytest.approx(0.6)
    assert free["top3"] == [("th1.04_xi10_eps4", 0.6), ("th1.04_xi10_eps7", 0.25), ("th1.06_xi10_eps4", 0.1)]
    assert "max_p" not in pinned and "top3" not in pinned                       # no posterior, no keys


def test_predict_only_backend_degrades_to_free_fit():
    class PredictOnly:
        def predict(self, pe):
            return Prediction(1.06, 6.0, 0.8)
    r = rd.fit_experiment("zhang2026", bias={"censored": True}, backend=PredictOnly())["panels"]["fig1b"]
    assert r["fits"]["pinned"] is None and r["primary"] == "free" and r["prediction"].theta == 1.06


def test_consistency_check_pairs_and_per_parameter():
    out = rd.consistency_check(bias={"censored": True, "eps_bias": None}, backend=_FakeBackend())
    assert rd.DEVICE_A["wong2020"]["panel"] == "fig1c_low_res"
    intra = out["pairs"]["wong2020/fig1c_low_res vs wong2020/fig1c_high_res"]
    assert intra["kind"].startswith("intra-device")
    assert intra["per_parameter"]["theta"] == dict(delta=pytest.approx(0.06), consistent=False, tol=0.02)
    cross = out["pairs"]["wong2020/fig1c_low_res vs oh2021/fig1c"]
    assert cross["per_parameter"]["theta"]["consistent"] is True               # 1.06 vs 1.08
    assert cross["per_parameter"]["eps"]["consistent"] is False and cross["per_parameter"]["eps"]["note"]
    assert set(cross["per_parameter"]) == {"theta", "eps", "w0w1"} and "status" not in cross
    assert len(out["pairs"]) == 3 and "hole side" in out["intra_device_note"]
    assert cross["kind"].startswith("cross-device")


def test_device_a_citation_wong_a_is_oh_b():
    """Oh 2021 Methods (arXiv:2109.13944): 'Device B is Device A from Ref. 20 [Wong 2020]'."""
    w, o = rd.DEVICE_A["wong2020"], rd.DEVICE_A["oh2021"]
    assert (w["reported_theta_deg"], w["heterostrain_percent"]) == (1.06, 0.1)
    assert (o["reported_theta_deg"], o["heterostrain_percent"]) == (1.13, 0.4)
    assert "Device B" in w["same_stack_as"] and o["same_stack_as"] is None
    assert "2109.13944" in rd.DEVICE_A_CITATION and "Device B is Device A" in rd.DEVICE_A_CITATION
    assert any("2109.13944" in c and "Device B" in c for c in rd.CAVEATS["oh2021"])
    out = rd.consistency_check(bias={"censored": True, "eps_bias": None}, backend=_FakeBackend())
    note = out["metadata_note"]
    assert "Device B is Device A from Ref. 20" in note and "intra-device control" in note
    assert out["device_a_citation"] == rd.DEVICE_A_CITATION


def test_tolerances_are_padded_consistently():
    assert rd.EPS_TOL_PAD == pytest.approx(1.0001) and rd.THETA_TOL_PAD == pytest.approx(0.021)
    a, b = Prediction(1.06, 5.0, 0.8), Prediction(1.04, 6.0, 0.8)
    assert all(rd._same_box(a, b).values())


# ----------------------------------------------------------------------------- D-041 contract
class _DiagBackend:
    """Has both infer_diagnostics and infer; realdata must prefer infer_diagnostics."""
    def __init__(self):
        self.used = []

    def infer_diagnostics(self, pe, **kw):
        from ch_team.interfaces import AxisFit
        self.used.append("infer_diagnostics")
        post = {"th1.10_xi10_eps8": 0.7, "th1.08_xi10_eps8": 0.2, "th1.10_xi10_eps7": 0.1}
        diag = dict(r_star=0.61 if kw else 0.64, at_bound=["theta"] if kw else ["theta", "v_cnp"], kept_frac=1.0)
        return Prediction(1.10, 8.0, 0.8, posterior=post), AxisFit(dv_per_nu=12.12), diag

    def infer(self, pe, **kw):            # must not be called
        self.used.append("infer")
        raise AssertionError("infer() used although infer_diagnostics() exists")


def test_infer_diagnostics_preferred_and_r_star_at_bound_packed():
    be = _DiagBackend()
    r = rd.fit_experiment("oh2021", bias={"censored": True}, backend=be)["panels"]["fig1c"]
    assert be.used == ["infer_diagnostics", "infer_diagnostics"] and r["status"] == "fitted"
    free, pinned = r["fits"]["free"], r["fits"]["pinned"]
    assert free["r_star"] == pytest.approx(0.64) and pinned["r_star"] == pytest.approx(0.61)
    assert free["at_bound"] == ["theta", "v_cnp"] and pinned["at_bound"] == ["theta"]
    assert free["kept_frac"] == 1.0 and pinned["max_p"] == pytest.approx(0.7)
    assert r["unfit_why"] == {}


def test_infer_only_backend_has_no_diagnostics_keys():
    r = rd.fit_experiment("oh2021", bias={"censored": True}, backend=_FakeBackend())["panels"]["fig1c"]
    assert "r_star" not in r["fits"]["pinned"] and "at_bound" not in r["fits"]["free"]


class _NoFitBackend:
    """Raises C's real NoFitError for every map, like a gate window too narrow for the search."""
    def infer_diagnostics(self, pe, **kw):
        from ch_team.inference import NoFitError
        raise NoFitError("no axis setting gave enough valid gate columns to score any cascade")


def test_nofit_error_gives_clean_unfit_status():
    out = rd.fit_experiment("oh2021", key="fig1d", bias={"censored": True}, backend=_NoFitBackend())
    r = out["panels"]["fig1d"]
    assert out["status"] == "unfit" and r["status"] == "unfit" and r["prediction"] is None
    assert set(r["unfit_why"]) == {"free", "pinned"} and "NoFitError" in r["unfit_why"]["free"]
    assert "valid gate columns" in r["refused_why"] and r["fits"] == {"free": None, "pinned": None}
    assert r["blind_verdicts"]["all"] == dict(verdict="refused", kind="unfit", why=r["refused_why"])
    assert r["post_fit_check"]["status"] == "unavailable" and r["label"] == "unvalidated"
    assert any("zoom-in" in f for f in r["flags"])


def test_nofit_in_one_mode_keeps_the_other():
    class PinnedFails:
        class NoFitError(ValueError):         # the backend's own class is honoured too
            pass

        def infer_diagnostics(self, pe, **kw):
            from ch_team.interfaces import AxisFit
            if kw:
                raise self.NoFitError("pinned window too narrow")
            return Prediction(1.06, 6.0, 0.8), AxisFit(), dict(r_star=0.5, at_bound=[])
    r = rd.fit_experiment("choi2021natphys", bias=UNBIASED, backend=PinnedFails())["panels"]["fig4a"]
    assert r["primary"] == "free" and r["prediction"].theta == 1.06 and r["fits"]["pinned"] is None
    assert r["status"].startswith("fitted (pinned unfit: NoFitError: pinned window too narrow")
    assert r["fits"]["free"]["r_star"] == 0.5 and r["axis_sensitive"] is None


def test_other_errors_still_raise():
    class Broken:
        def infer_diagnostics(self, pe, **kw):
            raise RuntimeError("real bug")
    with pytest.raises(RuntimeError):
        rd.fit_experiment("choi2021natphys", bias=UNBIASED, backend=Broken())


def test_consistency_pair_with_unfit_panel_is_pending():
    out = rd.consistency_check(bias={"censored": True, "eps_bias": None}, backend=_NoFitBackend())
    assert all(p["status"] == "pending" for p in out["pairs"].values())


def test_mixed_fitted_and_unfit_panels_give_partial():
    class WongHighUnfit:
        def infer_diagnostics(self, pe, **kw):
            from ch_team.inference import NoFitError
            from ch_team.interfaces import AxisFit
            if pe["meta"]["panel"] == "fig1c_high_res":
                raise NoFitError("too narrow")
            return Prediction(1.06, 6.0, 0.8), AxisFit(), dict(r_star=0.3, at_bound=[])
    out = rd.fit_experiment("wong2020", bias={"censored": True}, backend=WongHighUnfit())
    assert out["status"] == "partial"
    assert [r["status"] for r in out["panels"].values()] == ["fitted", "unfit"]
