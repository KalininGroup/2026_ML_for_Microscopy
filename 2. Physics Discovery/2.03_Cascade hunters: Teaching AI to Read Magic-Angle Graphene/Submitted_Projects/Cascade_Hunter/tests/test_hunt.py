"""Unit tests of the inversion engine on toy cascades (no dataset needed): pytest -q"""
import numpy as np
import pytest
from cascade_hunters.forward import params_for, PROFILES, LEVELS, Grid, make_pseudo
from cascade_hunters.hunt.render import Operator
from cascade_hunters.hunt.objective import misfit_columns, residual_vector, table
from cascade_hunters.hunt.fit import fit
from cascade_hunters.hunt.nuisance import to_params, to_vector
from cascade_hunters.hunt.decide import near_matrix, probabilities, decide, validate_rows, fit_temperature
from cascade_hunters.hunt.propose import shortlist


def _pe(c, prof, level, seed):
    r = np.random.default_rng(seed)
    p = params_for(PROFILES[prof], LEVELS[level], r, jitter=(0.7, 1.3))
    return make_pseudo(c, p, Grid.like("wong2020-low"), r, max_nu_gap=0.151), p


@pytest.mark.parametrize("prof", list(PROFILES))
@pytest.mark.parametrize("level", list(LEVELS))
def test_g1_operator_equals_generator(toy, prof, level):
    """G1: the fast operator reproduces the generator (noise off) to round-off."""
    op = Operator(toy)
    for seed in range(3):
        _, p = _pe(toy, prof, level, seed)
        gate = Grid.like().gate
        a, b = op.render(p, gate), op.reference(p, gate)
        for ch in ("current", "didv"):
            assert np.nanmax(np.abs(a[ch] - b[ch])) <= 1e-10 * np.nanmax(np.abs(b[ch]))


@pytest.mark.parametrize("prof", list(PROFILES))
def test_g0_current_misfit_zero_at_truth(toy, prof):
    """The stored (noisy, float32) current equals the noise-free model up to a per-column scale."""
    pe, p = _pe(toy, prof, "hard", 7)
    y = pe["current"].astype(np.float32).astype(float)
    m = Operator(toy).render(p, pe["gate"])["current"]
    assert misfit_columns(y, m).max() < 1e-10


def test_vector_roundtrip():
    r = np.random.default_rng(0)
    p = params_for(PROFILES["mixed"], LEVELS["hard"], r, jitter=(0.7, 1.3))
    q = to_vector(p)
    p2 = to_params(q)
    for k in ("V_cnp", "dV_per_nu", "c_nl", "dE0", "gamma_tip", "kappa", "c1", "c2", "T_exp", "V_mod", "sigma_E",
              "sigma_nu", "r_cf"):
        assert abs(p[k] - p2[k]) <= 1e-12 * max(1, abs(p[k]))


def test_residual_vector_matches_misfit(toy):
    pe, _ = _pe(toy, "mixed", "medium", 3)
    m = Operator(toy).render(to_params(np.zeros(13)), pe["gate"])["current"]
    y = pe["current"]
    assert np.isclose((residual_vector(y, m) ** 2).sum(), misfit_columns(y, m).sum(), rtol=1e-8)
    E = table(y, m)
    assert np.allclose(np.diag(E), misfit_columns(y, m), atol=1e-10)


@pytest.mark.parametrize("prof,seed", [("miscalibrated", 1), ("mixed", 2), ("warm-broad", 3)])
def test_g2_fit_recovers_and_separates(toy, toy_other, prof, seed):
    """G2/G3 on toys: the true cascade fits to ~0 at level hard, the other one does not."""
    pe, p = _pe(toy, prof, "hard", seed)
    y = pe["current"].astype(np.float32).astype(float)
    ft = fit(Operator(toy), y, pe["gate"])
    fo = fit(Operator(toy_other), y, pe["gate"], second_pass=False)
    assert ft.per_column < 1e-3
    assert fo.per_column > 5 * ft.per_column
    assert abs(ft.params["V_cnp"] - p["V_cnp"]) < 0.3


def _index():
    rows = []
    for th in (1.04, 1.06, 1.08):
        for e in (5, 6, 7, 8):
            for w in (0.7, 0.8):
                rows.append(dict(name=f"th{th}_w{w}_xi10_eps{e}", theta=th, eps=float(e), w0w1=w))
    return rows


def test_near_matrix_and_decision():
    idx = _index(); A = near_matrix(idx)
    assert A.shape == (24, 24) and np.all(np.diag(A) == 1)
    names = [r["name"] for r in idx]
    # mass split over two eps neighbours at the same theta, w: the decision lands on a node covering both
    p = {"th1.06_w0.8_xi10_eps6": 0.45, "th1.06_w0.8_xi10_eps8": 0.40, "th1.04_w0.7_xi10_eps5": 0.15}
    d = decide(p, idx, A)
    assert d["eps"] == 7.0 and d["w0w1"] == 0.8 and abs(d["expected_near"] - 0.85) < 1e-9
    assert d["theta_sigma"] >= 0.01 and d["eps_sigma"] >= 0.5 and np.isfinite(d["eps_sigma"])
    assert names  # keep linters quiet


def test_decision_ties_go_to_the_map_node():
    idx = _index()
    d = decide({"th1.06_w0.8_xi10_eps6": 1.0}, idx)
    assert d["cascade"] == "th1.06_w0.8_xi10_eps6"


def test_probabilities_and_temperature():
    mis = {"a": 1e-7, "b": 1e-3, "c": 1e-2}
    p = probabilities(mis, 0.5)
    assert abs(sum(p.values()) - 1) < 1e-12 and p["a"] > p["b"] > p["c"]
    recs = [({"a": 1e-7, "b": 1e-3}, "a"), ({"a": 1e-3, "b": 1e-6}, "b"), ({"a": 2e-5, "b": 1e-5}, "a")]
    tau, nll = fit_temperature(recs)
    assert 0.02 <= tau <= 5 and np.isfinite(nll)


def test_validate_rows_rejects_bad_sigmas():
    ok = dict(id="x", theta=1.06, eps=6, w0w1=0.8, theta_sigma=0.01, eps_sigma=0.5, w0w1_sigma=0.05)
    validate_rows([ok])
    for k, v in (("theta_sigma", float("inf")), ("eps_sigma", -1), ("theta", float("nan"))):
        with pytest.raises(ValueError):
            validate_rows([dict(ok, **{k: v})])


def test_shortlist_union():
    s1 = {"a": 0, "b": 1, "c": 2, "d": 3}
    s2 = {"d": 0, "c": 1, "a": 2, "b": 3}
    assert shortlist([s1, s2], 1) == ["a", "d"]
    assert set(shortlist([s1, s2], 2)) == {"a", "b", "c", "d"}


def test_cnn_features_shape(toy):
    from cascade_hunters.hunt.cnn import featurise
    pe, _ = _pe(toy, "miscalibrated", "hard", 5)
    x = featurise(pe["current"], pe["didv"], pe["gate"])
    assert x.shape == (3, 94, 101) and np.isfinite(x).all()
    assert x[2].sum() > 0 and x[2].max() == 1


def test_gap_off_is_identity_and_gap_on_lowers_E_F(toy):
    """The task-3 dip at E_F (render.Operator._lb) is off by default: task 2 renders are unchanged."""
    g = Grid.like("wong2020-low")
    op = Operator(toy, bias=g.bias)
    p = to_params(to_vector(params_for(PROFILES["noisy-tip"], LEVELS["easy"], np.random.default_rng(1))))
    a = op.render(p, g.gate)["didv"]
    b = op.render(dict(p, gap_d=0.0, gap_w=3.0), g.gate)["didv"]
    assert np.array_equal(a, b)
    c = op.render(dict(p, gap_d=0.9, gap_w=3.0), g.gate)["didv"]
    e0 = np.argmin(np.abs(g.bias - p["dE0"]))
    assert np.all(c[e0] <= a[e0] * (1 + 1e-9))


def test_signatures_read_pinning_dip_and_resets():
    """Synthetic map: a peak pinned at E_F inside [k, k+0.5), then moving away, reset at every integer; one half
    with a dip at E_F. The extractor must find the windows, the resets and the dip."""
    from cascade_hunters.hunt.signatures import extract
    E = np.arange(-40, 40.001, 0.25)
    nu = np.arange(0.0, 3.0, 0.02)
    D = np.empty((len(E), len(nu)))
    for j, n in enumerate(nu):
        f = n - np.floor(n)
        e0 = 0.0 if f < 0.5 else 30 * (f - 0.5)            # pinned, then rising; back to E_F at the integer
        D[:, j] = 1 / (1 + ((E - e0) / 2.0) ** 2) + 0.02
        if n >= 2:                                          # interval [2, 3): split peak around E_F (dip)
            D[:, j] = 0.5 / (1 + ((E - e0 - 4) / 2.0) ** 2) + 0.5 / (1 + ((E - e0 + 4) / 2.0) ** 2) + 0.02
    s = extract(E, nu, D)
    iv = {i["interval"][0]: i for i in s["intervals"]}
    # the peak stays within DELTA = 4 meV of E_F up to f = 0.5 + 4/30: pinned fraction ~0.63
    assert 0.55 < iv[0]["pinned_frac"] < 0.75 and 0.55 < iv[1]["pinned_frac"] < 0.75
    assert iv[2]["dip_median"] > iv[0]["dip_median"] + 0.3
    assert any(abs(r["nu"] - 1.0) < 0.1 for r in s["resets"]) and any(abs(r["nu"] - 2.0) < 0.1 for r in s["resets"])
