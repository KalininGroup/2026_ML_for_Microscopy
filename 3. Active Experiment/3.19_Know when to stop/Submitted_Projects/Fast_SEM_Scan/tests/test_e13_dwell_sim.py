"""CPU checks of the E13 noise simulation (scripts/e13_dwell_sim.py; logs/e13_dwell_choices_before_run.md) on
synthetic images only (no data, labels or models): dwell scaling of the added variance, no noise at the slow
dwell, reproducible random streams, the Gamma family's mean and skewness, the along-line AR(1) filter, clipping to
uint8, and that the pair fit recovers a known variance law, a known shift and known line structure."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage, stats

pytest.importorskip("cv2")  # ours.fuse needs OpenCV

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sim = load("e13_dwell_sim")


def flat(value, n=512):
    return np.full((n, n), value, np.uint8)


def model(**kw):
    base = dict(c0=2.0, c1=0.05, var_floor=0.1, k0=0.0, k1=0.0)
    base.update(kw)
    return sim.NoiseModel(**base)


def test_slow_dwell_adds_no_noise():
    s = np.random.default_rng(0).integers(0, 256, (64, 64)).astype(np.uint8)
    for t in (10.0, 20.0):
        out = sim.simulate(s, t, model(), sim.rng_for("x", t))
        assert out.dtype == np.uint8 and np.array_equal(out, s)


@pytest.mark.parametrize("t", [0.1, 0.3, 1.0, 5.0])
def test_added_variance_is_v1_times_inverse_dwell_minus_slow(t):
    m = model()  # V1(100) = 2 + 5 = 7
    out = sim.simulate(flat(100), t, m, sim.rng_for("v", t), "pg").astype(np.float64)
    want = 7.0 * (1 / t - 1 / 10)
    assert out.mean() == pytest.approx(100, abs=0.05)
    assert out.var() == pytest.approx(want + 1 / 12, rel=0.03)  # + rounding to integers


def test_variance_ratio_between_dwells():
    m = model()
    v1 = sim.simulate(flat(120), 0.1, m, sim.rng_for("a"), "pg").astype(float).var()
    v2 = sim.simulate(flat(120), 1.0, m, sim.rng_for("b"), "pg").astype(float).var()
    assert v1 / v2 == pytest.approx((10 - 0.1) / (1 - 0.1), rel=0.05)


def test_random_streams_are_reproducible_and_distinct():
    s = flat(90, 128)
    a = sim.simulate(s, 0.3, model(), sim.rng_for("outer_X", "roi", 0.3, 0, "main"))
    b = sim.simulate(s, 0.3, model(), sim.rng_for("outer_X", "roi", 0.3, 0, "main"))
    c = sim.simulate(s, 0.3, model(), sim.rng_for("outer_X", "roi", 0.3, 1, "main"))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_gamma_family_mean_variance_and_skewness():
    m = model(k0=0.5)  # skewness 0.5 / sqrt(t) = 1.0 at t = 0.25
    out = sim.simulate(flat(100, 768), 0.25, m, sim.rng_for("g"), "gamma").astype(np.float64)
    assert out.mean() == pytest.approx(100, abs=0.1)
    assert out.var() == pytest.approx(7.0 * (4 - 0.1), rel=0.04)
    assert stats.skew(out.ravel()) == pytest.approx(1.0, abs=0.08)
    pg = sim.simulate(flat(100, 768), 0.25, m, sim.rng_for("g"), "pg").astype(np.float64)
    assert abs(stats.skew(pg.ravel())) < 0.03


def test_unit_noise_falls_back_to_gaussian_below_min_skew():
    rng = np.random.default_rng(1)
    z = sim.unit_noise((400, 400), np.full((400, 400), 0.01), rng)
    assert abs(stats.skew(z.ravel())) < 0.03 and z.var() == pytest.approx(1, rel=0.02)


def test_ar1_is_unit_variance_and_correlated_along_its_axis_only():
    u = np.random.default_rng(2).standard_normal((600, 600))
    y = sim.ar1(u, 0.6, axis=1)
    m = np.ones(y.shape, bool)
    assert y.var() == pytest.approx(1, rel=0.03)
    assert sim.lag1(y, m, 1) == pytest.approx(0.6, abs=0.02)
    assert abs(sim.lag1(y, m, 0)) < 0.02
    assert np.array_equal(sim.ar1(u, 0.0, 1), u)


def test_output_is_clipped_uint8():
    s = np.concatenate([flat(2, 128), flat(253, 128)])
    out = sim.simulate(s, 0.1, model(c0=50.0), sim.rng_for("clip"), "pg")
    assert out.dtype == np.uint8 and out.min() == 0 and out.max() == 255


# ---------------------------------------------------------------- fitting on synthetic pairs


def clean_texture(seed, n=640):
    rng = np.random.default_rng(seed)
    f = ndimage.gaussian_filter(rng.standard_normal((n, n)), 10)
    f = (f - f.min()) / (f.max() - f.min())
    return 30 + 190 * f


def synthetic_pair(seed, v1, t_fast, a=12.0, b=0.8, shift=(5, -3), rho_x=0.0, row_sd=0.0, n=512):
    """Clean signal S; slow = S + noise(V1/10); fast = a + b (S + noise(V1/t_fast)) seen through a shift.
    The fast image's pixel (y, x) shows the slow image's pixel (y + dy, x + dx)."""
    rng = np.random.default_rng(seed + 100)
    big = clean_texture(seed, n + 64)
    o = 32
    s_clean = big[o:o + n, o:o + n]
    dy, dx = shift
    f_clean = big[o + dy:o + dy + n, o + dx:o + dx + n]
    slow = s_clean + np.sqrt(v1(s_clean) / 10) * rng.standard_normal((n, n))
    u = rng.standard_normal((n, n))
    if rho_x:
        u = sim.ar1(u, rho_x, 1)
    fast_sig = f_clean + np.sqrt(v1(f_clean) / t_fast) * u
    if row_sd:
        fast_sig = fast_sig + row_sd * rng.standard_normal((n, 1))
    fast = a + b * fast_sig
    as_u8 = lambda x: np.clip(np.rint(x), 0, 255).astype(np.uint8)  # noqa: E731
    return as_u8(slow), as_u8(fast)


def v1_true(s):
    return 3.0 + 0.04 * s


def test_pair_fit_recovers_shift_map_and_variance_law():
    pairs, tf = {}, {}
    for i, t in enumerate((0.3, 0.5)):
        slow, fast = synthetic_pair(i, v1_true, t)
        pf, r, mask, fit = sim.fit_pair(slow, fast, t)
        # fast pixel (y, x) shows slow pixel (y + 5, x - 3): it lands on the slow grid at (y + 5, x - 3)
        assert pf.registered and (pf.dy, pf.dx) == (5, -3)
        assert pf.b == pytest.approx(0.8, rel=0.02) and pf.a == pytest.approx(12, abs=1.5)
        assert abs(pf.line["rho_x"]) < 0.05 and abs(pf.line["rho_y"]) < 0.05
        pairs[f"f{i}"], tf[f"f{i}"] = pf, t
    m = sim.pooled_fit(pairs, tf)
    assert m.c1 == pytest.approx(0.04, rel=0.15)
    assert float(m.v1(128)) == pytest.approx(v1_true(128), rel=0.06)
    assert m.line_axis is None and m.offset_axis is None
    assert abs(m.k0 + m.k1 * 128) < 0.1  # Gaussian noise: no skewness


def test_pair_fit_detects_along_line_correlation():
    pairs, tf = {}, {}
    for i, t in enumerate((0.3, 0.3)):
        slow, fast = synthetic_pair(10 + i, v1_true, t, rho_x=0.5)
        pairs[f"f{i}"], tf[f"f{i}"] = sim.fit_pair(slow, fast, t)[0], t
    m = sim.pooled_fit(pairs, tf)
    assert m.line_axis == 1
    assert m.tau_us == pytest.approx(-0.3 / np.log(0.5), rel=0.15)


def test_pair_fit_detects_line_offsets():
    pairs, tf = {}, {}
    for i in range(2):
        slow, fast = synthetic_pair(20 + i, v1_true, 0.3, row_sd=3.0)
        pairs[f"f{i}"], tf[f"f{i}"] = sim.fit_pair(slow, fast, 0.3)[0], 0.3
    m = sim.pooled_fit(pairs, tf)
    assert m.offset_axis == 1 and m.offset_var1 > 0


def test_simulated_residual_matches_real_on_a_synthetic_pair():
    slow, fast = synthetic_pair(30, v1_true, 0.3)
    pf, r, mask, fit = sim.fit_pair(slow, fast, 0.3)
    m = sim.pooled_fit({"f": pf}, {"f": 0.3})
    x = sim.simulate(slow, 0.3, m, sim.rng_for("val"), "pg")
    c = sim.compare(slow, fast, x, 0.3, fit)
    # sim - slow lacks the slow scan's own noise: (1/0.3 - 1/10) / (1/0.3 + 1/10) for a perfect model
    assert c["var_ratio"] == pytest.approx((1 / 0.3 - 0.1) / (1 / 0.3 + 0.1), abs=0.05)
    assert c["ks_residual"] < 0.06  # includes the integer-lattice difference of the two residuals


def test_verify_recomputes_the_validation_criteria_from_fabricated_rows():
    import pandas as pd

    ver = load("e13_dwell_verify")
    rows = []
    # real seed fractions with ranges 1, 2, 3 pp; simulated off by 0.5, 1, 4 pp for every seed
    for i, (rng_pp, off_pp, et) in enumerate([(1, 0.5, "Nital"), (2, 1.0, "Vilella"), (3, 4.0, "Nital")]):
        real = [0.30, 0.30 + rng_pp / 200, 0.30 + rng_pp / 100]
        row = {"etchant": et, "var_ratio_mean": 0.9 + 0.1 * i}
        row.update({f"real_seed{s}": real[s] for s in range(3)})
        row.update({f"sim_seed{s}_r{k}": real[s] + off_pp / 100 for s in range(3) for k in range(3)})
        rows.append(row)
    out = ver.recompute(pd.DataFrame(rows))
    assert out["T_median_real_range_pp"] == pytest.approx(2.0)
    assert out["median_d_pp"] == pytest.approx(1.0)
    assert out["criterion1_pass"] and out["criterion2_pass"] and out["pass"]
    assert out["Nital_median_d_pp"] == pytest.approx(2.25) and not out["Nital_pass"]
    assert out["Vilella_pass"]
