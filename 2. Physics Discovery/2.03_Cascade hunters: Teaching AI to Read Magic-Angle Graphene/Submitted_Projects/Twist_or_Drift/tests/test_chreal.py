"""Tests of the real-data path (Tasks 1 and 3) and of the mismatch-ladder engine. CPU only, about half a minute."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
import pytest
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from chreal.panels import PANELS, load_panel, nominal_nu
from chreal.library import Library
from chreal.engine import Search, fit_maps, fit_maps_multi, nearest_index
from chreal.features import extract
from chreal.realfit import blocks, bootstrap

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["th1.04_xi10_eps6", "th1.06_xi10_eps6", "th1.06_xi10_eps8", "th1.02_w0.9_xi10_eps6"]


def test_qmc_blocks_are_assigned_to_their_own_filling():
    """The CT-QMC file lists seven occupancy blocks out of order; the loader must not depend on the file order."""
    from chreal.library import load_qmc, data_dir
    d = np.loadtxt(data_dir() / "theory/qmc" / "cascade_plot_2" / "aw_tot.dat")
    nu, w, A = load_qmc("cascade_plot_2")
    assert np.all(np.diff(nu) > 0) and np.all(np.diff(w) > 0)
    for k in (0, 133, 135, 189, len(nu) - 1):
        rows = d[np.isclose(d[:, 0] - 12.0, nu[k])]
        assert np.allclose(rows[np.argsort(rows[:, 1]), 2], A[k])
    legacy = load_qmc("cascade_plot_2", legacy_order=True)[2]
    assert int((np.abs(legacy - A).max(1) > 0).sum()) == 7          # the blocks that the file-order reshape misassigned


@pytest.fixture(scope="module")
def lib():
    return Library(names=NAMES)


@pytest.fixture(scope="module")
def small():
    bias = np.linspace(-60, 60, 81); gate = np.linspace(-33, 33, 34)
    S = Search(bias, gate, 0.0, 9.5, 0.0, 0.0, sigma_E=(0.0, 1.0), r_cf=(0.0, 0.15), dE0=np.array([-1.0, 0.0, 1.0]),
               gamma=np.array([0.0]), dVcnp=np.array([-0.5, 0.0, 0.5]), dV_rel=np.array([-0.02, 0.0, 0.02]))
    return bias, gate, S


def test_whitelist_never_returns_an_angle():
    for ds, pn in PANELS:
        p = load_panel(ds, pn)
        assert not any(w in k.lower() for k in p for w in ("twist", "angle", "theta"))
        assert p["didv"].shape == (len(p["bias"]), len(p["gate"])) and p["dV"] > 0 and np.isfinite(p["didv"]).all()
    p = load_panel("wong2020", "fig1c_low_res")
    assert abs(p["V_cnp"] - 0.7) < 1e-9 and abs(p["dV"] - 9.475) < 1e-9 and abs(p["V_mod"] - np.sqrt(2)) < 1e-9


def test_nearest_index_matches_generator_rule():
    grid = np.array([0.0, 0.1, 0.2, 0.5])
    nu = np.array([-1.0, 0.04, 0.05, 0.16, 0.34, 0.36, 9.0])
    ref = [int(np.argmin(np.abs(grid - np.clip(x, grid[0], grid[-1])))) for x in nu]
    assert nearest_index(grid, nu).tolist() == ref


def test_engine_recovers_library_member_and_nuisances(lib, small):
    bias, gate, S = small
    q = nuisance_off()
    q.update(V_cnp=0.5, dV_per_nu=9.5 * 1.02, dE0=1.0, sigma_E=1.0, r_cf=0.15)
    X = make_pseudo(lib.cascade(1), q, Grid(bias, gate), np.random.default_rng(0), max_nu_gap=0.151, clip_gate=False,
                    noise=False)["didv"]
    r = fit_maps(lib, S, X, devices=None, topk=4)
    tot = r["tk_tot"][:, 0, 0]
    assert int(np.argmin(tot)) == 1 and tot[1] < 1e-3 and np.sort(tot)[1] > 10 * tot[1]
    v, g, s = r["tk_cfg"][1, 0, 0]
    assert S.variants[v] == (1.0, 0.15) and np.allclose(S.maps[g], [0.5, 9.5 * 1.02]) and S.shifts[s, 0] == 1.0


def test_batched_multi_path_equals_reference_path(lib, small):
    bias, gate, S = small
    rng = np.random.default_rng(1)
    q = nuisance_off()
    X = np.stack([make_pseudo(lib.cascade(k), q, Grid(bias, gate), rng, max_nu_gap=0.151, clip_gate=False)["didv"]
                  for k in (0, 2, 3)])
    X = X * (1 + 0.05 * rng.normal(size=X.shape))
    ref = np.stack([fit_maps(lib, S, x, devices=None, topk=4)["tk_tot"][:, 0] for x in X], 1)     # one map at a time
    bat = fit_maps(lib, S, X, devices=None, topk=4)["tk_tot"]
    W = np.stack([np.ones(len(gate)), (np.arange(len(gate)) % 2 == 0).astype(float)])
    mul = fit_maps_multi(lib, S, X, W, devices=None, topk=4)
    assert np.allclose(ref, bat, atol=1e-12) and np.allclose(ref, mul["tk_tot"][:, 0], atol=1e-12)
    # fold weights: the selected configuration minimises the misfit of the weighted (training) columns
    half = fit_maps(lib, S, X, devices=None, topk=4, col_weight=W[1])["tk_tot"]
    assert np.allclose(half, mul["tk_tot"][:, 1], atol=1e-12)
    assert np.allclose(mul["tk_col"][:, 1, :, 0][..., W[1] > 0].mean(-1), mul["tk_tot"][:, 1, :, 0], atol=1e-6)


def test_bootstrap_frequencies():
    rng = np.random.default_rng(0)
    tk = rng.uniform(0.5, 1.0, size=(5, 3, 40)).astype(np.float32)
    tk[2] -= 0.4                                              # cascade 2 is better in every column
    freq, win = bootstrap(tk, blocks(np.linspace(-2, 2, 40), 0.25), 200, 1)
    assert freq[2] == 1.0 and abs(freq.sum() - 1) < 1e-12 and len(win) == 200


def test_features_on_a_constructed_cascade():
    E = np.arange(-60, 60.01, 0.5); nu = np.round(np.arange(-4, 4.01, 0.1), 2)
    frac = nu - np.floor(nu)
    centre = np.where((frac > 0.35) & (frac < 0.85), 0.0, -30.0)        # pinned for 0.4..0.8 of every interval
    M = np.exp(-0.5 * ((E[None, :] - centre[:, None]) / 2.0) ** 2)
    f = extract(nu, M, E, mode="nearest")
    assert np.allclose(f["width"], 0.5) and np.allclose(f["start"] - f["intervals"], 0.4) and np.allclose(f["end"] - f["intervals"], 0.8)
    assert np.nanmax(np.abs(f["reset_jump"])) > 25


def test_sealed_real_table_is_unchanged_and_well_formed():
    rel = json.loads((ROOT / "results/real/released_angles.json").read_text())
    raw = (ROOT / "real_predictions.csv").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == rel["receipt"]["sha256"]
    rows = list(csv.DictReader(raw.decode().splitlines()))
    assert list(rows[0]) == ["dataset", "panel", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]
    assert {(r["dataset"], r["panel"]) for r in rows} == set(PANELS) and len(rows) == 4
    vals = np.array([[float(r[k]) for k in list(r)[2:]] for r in rows])
    assert np.isfinite(vals).all() and (vals[:, 3:] > 0).all()
    assert (vals[:, 0] >= 1.0).all() and (vals[:, 0] <= 1.1).all() and (vals[:, 1] >= 4).all() and (vals[:, 1] <= 10).all()
