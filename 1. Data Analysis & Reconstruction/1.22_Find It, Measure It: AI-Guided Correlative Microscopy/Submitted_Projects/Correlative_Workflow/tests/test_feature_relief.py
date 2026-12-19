from types import SimpleNamespace

import numpy as np
import pytest

from find_it_measure_it.features import Feature
from find_it_measure_it.core import Channel
from find_it_measure_it.relief import BLOCK_UM, feature_relief_stage, depth_evidence, features_relief, block_rms

PX = 0.05  # 27 px per block of 1.35 µm


def _pit(noise_nm: float, depth_nm: float = 50.0, radius_um: float = 1.0, n: int = 300):
    """Flat-bottomed pit, depth_nm deep, in the center of a plane, with Gaussian noise; the mask is that of the pit."""
    y, x = (np.mgrid[:n, :n] - n / 2) * PX
    inside = x**2 + y**2 <= radius_um**2
    h = np.where(inside, -depth_nm, 0.0) + np.random.default_rng(0).normal(0.0, noise_nm, (n, n))
    channel = Channel("afm", h, np.ones((n, n), bool), (PX, PX), "nm", {})
    f = Feature("pit", "afm", None, inside, (0.0, 0.0), np.pi * radius_um**2, None, 1.0, 1.0)
    return channel, f


def _rms(channel):
    by = round(BLOCK_UM / PX)
    return np.ones((channel.data.shape[0] // by, channel.data.shape[1] // by))


def test_exact_depth_without_noise():
    channel, f = _pit(noise_nm=0.0)
    rms = _rms(channel)
    (d,) = features_relief([f], channel, rms, np.zeros(rms.shape, bool))
    assert d["depth_nm"] == 50.0 and d["depth_interval_nm"] == (50.0, 50.0)
    assert d["n_null"] > 0 and d["null_nm"] == (0.0, 0.0)


def test_depth_with_noise_and_null_control():
    channel, f = _pit(noise_nm=1.0)
    rms = _rms(channel)
    (d,) = features_relief([f], channel, rms, np.zeros(rms.shape, bool))
    lo, hi = d["depth_interval_nm"]
    # the bottom is the median of the lowest 10%: 50 nm plus 1.645 noise; the ring, the quartiles of ±0.674 noise
    assert d["depth_nm"] == pytest.approx(50 + 1.645, abs=0.1)
    assert hi - lo == pytest.approx(2 * 0.674, abs=0.05)
    # the same mask on the plane measures only the estimator bias: 1.645 noise
    assert d["null_nm"][0] == pytest.approx(1.645, abs=0.15)
    e = depth_evidence(d)
    assert e.state == "hypothesis" and e.interval == (lo, hi) and e.contributions == {"afm": 1.0}


def test_rms_of_the_touched_blocks():
    channel, f = _pit(noise_nm=0.0)
    rms = np.arange(_rms(channel).size, dtype=float).reshape(_rms(channel).shape) + 1.0
    touches = block_rms(f.mask.astype(float), channel.px_um) > 0
    outside = np.zeros(rms.shape, bool)
    outside[0, 0] = True  # pit_blocks: the bottom is the median of the others
    (d,) = features_relief([f], channel, rms, outside)
    assert d["n_blocks"] == touches.sum() and d["rms_nm"] == np.median(rms[touches])
    assert d["rms_interval_nm"] == (rms[touches].min(), rms[touches].max())
    assert d["rms_over_background"] == pytest.approx(np.median(rms[touches]) / np.median(rms[~outside]))


def test_feature_from_another_channel_is_not_applicable():
    channel, f = _pit(noise_nm=0.0)
    g = Feature("region", "eds_cube", "Cu-rich", f.mask, (0.0, 0.0), 1.0, None, 1.0, 1.0)
    rms = _rms(channel)
    _, d = features_relief([f, g], channel, rms, np.zeros(rms.shape, bool))
    assert d == {
        "index": 1,
        "kind": "region",
        "channel": "eds_cube",
        "not_applicable": "outside the grid of afm; the relief of the eds_cube candidates is that of the plane",
    }


@pytest.mark.parametrize(
    "null, text",
    [
        ((1.62, 4.0), "the same mask on the bottom gives median 1.6 nm and maximum 4.0 nm in 12 positions"),
        (None, "no null position away from the features"),
    ],
)
def test_depth_is_a_hypothesis_with_the_null_in_the_test(null, text):
    d = {
        "kind": "scratch",
        "index": 3,
        "channel": "afm",
        "depth_nm": 60.0,
        "depth_interval_nm": (55.0, 65.0),
        "rms_nm": 1.0,
        "n_blocks": 1,
        "rms_over_background": 1.0,
        "n_null": 12 if null else 0,
        "null_nm": null,
    }
    e = depth_evidence(d)
    assert e.state == "hypothesis" and e.conclusion == "depth of scratch 3 in afm"
    assert text in e.test and "in 1 block," in e.test


def test_stage_repeats_the_relief_reason():
    reason = {"relief": "afm: with 0.120 µm/px, the σ1 of 0.111 µm is at 0.93 px, below 1 px"}
    ctx = SimpleNamespace(
        results={"relief": {"channel": "afm", "rms_nm": None, "noise_nm": None, "not_applicable": reason}}
    )
    feature_relief_stage(ctx)
    assert ctx.results["feature_relief"] == {"channel": "afm", "not_applicable": reason, "ledger": []}
