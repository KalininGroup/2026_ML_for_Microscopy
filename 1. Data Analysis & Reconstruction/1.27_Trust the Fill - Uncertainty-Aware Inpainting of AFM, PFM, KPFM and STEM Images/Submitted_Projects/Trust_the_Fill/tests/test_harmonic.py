import numpy as np
import pytest

from examples import harmonic
from trustfill.api import Input
from trustfill.reference import axes


def make_input(truth, mask, kind="lakes", config=None):
    image = np.where(mask, np.nan, truth)
    return Input(image, mask.copy(), "afm_height", kind, config or {}, 7)


def ramp(shape=(40, 48)):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return 0.3 * yy - 0.2 * xx + 5.0


def textured(shape=(40, 48), seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return np.sin(yy / 4.0) + 0.1 * xx + rng.normal(scale=0.2, size=shape)


def test_measured_pixels_unchanged():
    truth = textured()
    mask = np.zeros(truth.shape, bool)
    mask[10:25, 8:30] = True
    mask[::5, ::3] = True
    p = harmonic.predict(make_input(truth, mask))
    np.testing.assert_array_equal(p.mean[~mask], truth[~mask])
    assert p.mean.shape == truth.shape
    assert p.metadata["solver_ok"]


def test_constant_image_stays_constant():
    truth = np.full((30, 30), -2.5)
    mask = np.zeros(truth.shape, bool)
    mask[5:28, 3:20] = True
    p = harmonic.predict(make_input(truth, mask))
    np.testing.assert_allclose(p.mean, -2.5, atol=1e-10)


def test_interior_hole_reproduces_linear_ramp():
    truth = ramp()
    mask = np.zeros(truth.shape, bool)
    mask[8:30, 10:40] = True
    p = harmonic.predict(make_input(truth, mask))
    np.testing.assert_allclose(p.mean, truth, atol=1e-9)


def stencil_defect(u, mask):
    """max |u_p - mean of in-image neighbours| over missing p (Laplace + Neumann)."""
    h, w = u.shape
    total = np.zeros_like(u)
    count = np.zeros_like(u)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ys, ye = max(dy, 0), h + min(dy, 0)
        xs, xe = max(dx, 0), w + min(dx, 0)
        total[ys - dy : ye - dy, xs - dx : xe - dx] += u[ys:ye, xs:xe]
        count[ys - dy : ye - dy, xs - dx : xe - dx] += 1
    return float(np.max(np.abs(u - total / count)[mask]))


def test_fully_missing_rows():
    yy, _xx = np.mgrid[:40, :48]
    mask = np.zeros(yy.shape, bool)
    mask[1:-1:2, :] = True  # every second row entirely missing, edge rows kept
    # A ramp along y is harmonic including the Neumann side borders: exact.
    truth = 0.3 * yy + 5.0
    p = harmonic.predict(make_input(truth, mask, "scan_lines"))
    np.testing.assert_allclose(p.mean, truth, atol=1e-9)
    # A ramp with an x component is not (zero flux at x = 0, W-1). The error
    # stays at the side borders and decays by about 2 - sqrt(3) per column.
    truth = ramp()
    p = harmonic.predict(make_input(truth, mask, "scan_lines"))
    error = np.abs(p.mean - truth)
    assert error[:, 0].max() > 1e-2
    assert error[:, 12:-12].max() < 1e-6
    assert stencil_defect(p.mean, mask) < 1e-9


def test_fully_missing_column():
    yy, xx = np.mgrid[:40, :48]
    mask = np.zeros(yy.shape, bool)
    mask[:, 20] = True
    mask[:, 31:33] = True
    truth = -0.2 * xx + 1.0
    p = harmonic.predict(make_input(truth, mask, "random_lines"))
    np.testing.assert_allclose(p.mean, truth, atol=1e-9)
    truth = textured()
    p = harmonic.predict(make_input(truth, mask, "random_lines"))
    assert stencil_defect(p.mean, mask) < 1e-9


def test_border_gap_uses_neumann_condition():
    # Cutoff: rows 25.. are missing, measurements on one side only.
    h, w, cut = 40, 32, 25
    mask = np.zeros((h, w), bool)
    mask[cut:] = True
    truth = textured((h, w))
    p = harmonic.predict(make_input(truth, mask, "cutoff"))
    u = p.mean
    # Every missing pixel is the mean of its in-image neighbours, i.e. the
    # arms leaving the image are dropped (zero flux).
    assert stencil_defect(u, mask) < 1e-9
    # Zero flux at the sides and bottom: each filled row keeps the mean of
    # the last measured row, and the profile flattens with depth.
    np.testing.assert_allclose(u[cut:].mean(axis=1), truth[cut - 1].mean(), atol=1e-9)
    spread = u[cut - 1 :].std(axis=1)
    assert np.all(np.diff(spread) < 0)
    assert p.metadata["overshoot_pixels"] == 0
    # Cosine modes of the Neumann border decay with depth, high ones faster.
    x = np.arange(w)
    amplitude = {}
    for k in (1, 8):
        mode = np.cos(np.pi * k * (x + 0.5) / w)
        truth = np.tile(mode, (h, 1))
        u = harmonic.predict(make_input(truth, mask, "cutoff")).mean
        amplitude[k] = u[cut:] @ mode / (mode @ mode)
        assert np.all(np.diff(amplitude[k]) < 0)
    assert amplitude[8][-1] < 1e-3 < amplitude[1][-1]


def test_step_edge_has_no_overshoot_but_is_smeared():
    truth = np.zeros((48, 48))
    truth[:, 24:] = 1.0
    mask = np.zeros(truth.shape, bool)
    mask[14:34, 12:36] = True
    p = harmonic.predict(make_input(truth, mask))
    filled = p.mean[mask]
    assert filled.min() >= 0.0 and filled.max() <= 1.0
    assert p.metadata["overshoot_pixels"] == 0
    assert p.metadata["overshoot_max"] == 0.0
    # Unlike TV, harmonic interpolation blurs the step inside the hole.
    assert np.mean((filled > 0.1) & (filled < 0.9)) > 0.3


@pytest.mark.parametrize("kind", ["cutoff", "scan_lines", "dropped_pixels", "lakes"])
def test_finite_output(kind):
    rng = np.random.default_rng(3)
    truth = textured(seed=3)
    mask = np.zeros(truth.shape, bool)
    if kind == "cutoff":
        mask[18:] = True
    elif kind == "scan_lines":
        mask[1::2] = True
    elif kind == "dropped_pixels":
        mask = rng.random(truth.shape) < 0.3
    else:
        mask[5:35, 5:40] = True
    p = harmonic.predict(make_input(truth, mask, kind))
    assert np.isfinite(p.mean).all()
    assert p.metadata["solver_ok"]
    assert p.metadata["residual"] <= 1e-6


def test_deterministic():
    rng = np.random.default_rng(1)
    truth = textured(seed=1)
    mask = rng.random(truth.shape) < 0.4
    a = harmonic.predict(make_input(truth, mask))
    b = harmonic.predict(make_input(truth, mask))
    np.testing.assert_array_equal(a.mean, b.mean)
    assert {k: v for k, v in a.metadata.items() if k != "solve_s"} == {
        k: v for k, v in b.metadata.items() if k != "solve_s"
    }


def test_solver_error_falls_back_to_axes(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("singular")

    monkeypatch.setattr(harmonic, "spsolve", broken)
    truth = textured()
    mask = np.zeros(truth.shape, bool)
    mask[10:20, 10:20] = True
    x = make_input(truth, mask)
    p = harmonic.predict(x)
    assert p.metadata["solver_ok"] is False
    assert p.metadata["fallback_reason"] == "error"
    np.testing.assert_allclose(p.mean, axes(x).mean)


def test_residual_check_falls_back():
    truth = textured()
    mask = np.zeros(truth.shape, bool)
    mask[10:20, 10:20] = True
    p = harmonic.predict(make_input(truth, mask, config={"max_residual": -1.0}))
    assert p.metadata["solver_ok"] is False
    assert p.metadata["fallback_reason"] == "residual"
    assert np.isfinite(p.mean).all()


def test_all_missing_is_an_error():
    truth = np.ones((8, 8))
    with pytest.raises(ValueError):
        harmonic.predict(make_input(truth, np.ones_like(truth, bool)))


def test_overshoot_is_detected_and_measured(monkeypatch):
    truth = textured()
    mask = np.zeros(truth.shape, bool)
    mask[10:20, 10:20] = True
    visible = truth[~mask]
    low, high = visible.min(), visible.max()
    span = high - low
    centre, spread = visible.mean(), visible.std()
    up, down = (12, 12), (15, 17)

    def fill_with_overshoot(f, m, max_residual):
        u = f.copy()
        u[m] = 0.0  # visible mean: inside the range
        u[up] = (high + 0.25 * span - centre) / spread
        u[down] = (low - 0.5 * span - centre) / spread
        return u, {"solver_ok": True, "fallback_reason": None, "residual": 0.0, "n_unknowns": int(m.sum())}

    monkeypatch.setattr(harmonic, "harmonic_fill", fill_with_overshoot)
    p = harmonic.predict(make_input(truth, mask))
    assert p.metadata["overshoot_pixels"] == 2
    assert p.metadata["overshoot_max"] == pytest.approx(0.5, rel=1e-9)
    assert p.mean[up] == pytest.approx(high + 0.25 * span)


def test_nonfinite_solution_falls_back_to_axes(monkeypatch):
    def nan_solve(a, b):
        return np.full(b.shape, np.nan)

    monkeypatch.setattr(harmonic, "spsolve", nan_solve)
    truth = textured()
    mask = np.zeros(truth.shape, bool)
    mask[10:20, 10:20] = True
    x = make_input(truth, mask)
    p = harmonic.predict(x)
    assert p.metadata["solver_ok"] is False
    assert p.metadata["fallback_reason"] == "nonfinite"
    np.testing.assert_allclose(p.mean, axes(x).mean, rtol=0, atol=1e-12)
