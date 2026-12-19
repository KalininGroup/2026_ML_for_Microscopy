"""Tests for reconstruction/s2_ball: synthetic inputs only, no truth, no instrument."""
import numpy as np
from scipy.ndimage import gaussian_filter

from reconstruction.s2_ball import focus as F
from reconstruction.s2_ball import pipeline as P
from reconstruction.s2_ball import ball_model as B


def test_focus_peak_recovers_known_height():
    rng = np.random.default_rng(0)
    tex = rng.normal(size=(96, 128)).astype(np.float32)
    z0 = 3.0
    H = np.linspace(8.0, -2.0, 11)
    frames = np.array([np.clip(gaussian_filter(tex, 0.8 + 1.2 * abs(h - z0)) * 40 + 128, 0, 255) for h in H]).astype(np.uint8)
    E = F.energy(frames, 1.0, 9)
    h, k = F.peak(E, H)
    assert abs(float(np.median(h)) - z0) < 0.6


def test_stig_estimate_finds_synthetic_optimum():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(120, 160))

    def img(sx, sy):
        s = 0.6 + 0.05 * ((sx - 3) ** 2 + (sy + 2) ** 2) ** 0.5
        return np.clip(gaussian_filter(base, s) * 60 + 128, 0, 255).astype(np.uint8)

    S = np.array([(0, 0), (6, 0), (-6, 0), (0, 6), (0, -6)], float)
    q, n = P.stig_estimate(S, np.array([img(*p) for p in S]))
    assert n == 5 and abs(q[0] - 3) < 0.5 and abs(q[1] + 2) < 0.5


def test_stig_estimate_is_clamped():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(100, 140))
    S = np.array([(0, 0), (6, 0), (-6, 0), (0, 6), (0, -6)], float)
    # sharpness rising towards +x and -y with no maximum on the cross: the estimate stays inside the clamp
    imgs = [np.clip(gaussian_filter(base, 2.0 - 0.1 * sx + 0.1 * sy) * 60 + 128, 0, 255).astype(np.uint8) for sx, sy in S]
    q, _ = P.stig_estimate(S, np.array(imgs))
    assert np.all(np.abs(q) <= P.CFG["stig"]["limit"] + 1e-9)


def test_ball_model_runs_and_stays_above_substrate():
    """Two bright discs on a dark substrate in the aBSD sum image with a left-right and top-bottom ramp: the model runs,
    finds balls, and never returns a height below the substrate level of the focus map."""
    H, W = 192, 256
    yy, xx = np.mgrid[:H, :W]
    sub = np.full((H, W), 5.0, np.float32)
    discs = [(70, 80, 30), (130, 180, 24)]
    absd = np.full((4, H, W), 40.0, np.float32)
    for cy, cx, r in discs:
        d = np.hypot(yy - cy, xx - cx); m = d < r
        nx, ny = (xx - cx) / r, (yy - cy) / r
        for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            absd[i][m] = 160 + 40 * (sx * nx + sy * ny)[m]
    absd += np.random.default_rng(3).normal(0, 2, absd.shape).astype(np.float32)
    P0 = dict(P.CFG["ball"]["est"])
    hb, info = B.estimate(sub, np.ones((H, W), np.float32), np.clip(absd, 0, 255), 0.0122, P0, guide=absd.sum(0))
    assert hb.shape == (H, W) and np.all(np.isfinite(hb))
    assert len(info["discs"]) >= 1 and float(hb.min()) >= float(sub.min()) - 1e-3
