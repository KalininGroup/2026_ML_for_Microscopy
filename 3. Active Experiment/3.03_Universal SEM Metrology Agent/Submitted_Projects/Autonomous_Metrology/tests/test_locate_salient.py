"""Locate's fallback (no recogniser matched) must not drive to dust. See src/microscopy/locate/salient.py."""

import math

import numpy as np
import pytest

from microscopy import challenges, config
from microscopy.harness import truth
from microscopy.instrument.fake import FakeInstrument
from microscopy.locate import take_overview
from microscopy.locate.overview import StageMap
from microscopy.locate.recognise import find_target
from microscopy.locate.salient import dust_mask, salient_spot

PIXEL = 1.24e-6


def _empty(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.3, 0.02, (990, 1024)).astype(np.float32)


def _disc(img: np.ndarray, row: int, col: int, radius_m: float, level: float = 0.95) -> None:
    yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
    img[(yy - row) ** 2 + (xx - col) ** 2 < (radius_m / PIXEL) ** 2] = level


def test_dust_mask_takes_grains_and_leaves_targets():
    img = _empty()
    _disc(img, 100, 100, 12e-6)  # the biggest grain
    _disc(img, 100, 300, 2e-6)  # the smallest
    _disc(img, 300, 100, 8e-6)  # two touching grains
    _disc(img, 300, 113, 8e-6)
    img[500:537, 500:537] = 0.95  # 45 um bond pad
    img[700:725, 300:302] = 0.95  # 30 um long metal line
    img[700:712, 600:625] = 0.95  # 30 x 15 um cladding block
    dust = dust_mask(StageMap(img, PIXEL))
    for row, col in ((100, 100), (100, 300), (300, 100), (300, 113)):
        assert dust[row, col], (row, col)
    for row, col in ((518, 518), (712, 300), (706, 612)):
        assert not dust[row, col], (row, col)


def test_fallback_goes_to_a_faint_striped_patch_not_to_bright_dust():
    img = _empty()
    rng = np.random.default_rng(1)
    for _ in range(40):
        _disc(img, int(rng.integers(0, 990)), int(rng.integers(0, 1024)), float(rng.uniform(2e-6, 12e-6)))
    img[600:610, 400:412:2] += 0.15  # 15 x 12 um grating, far dimmer than the dust
    row, col, _ = salient_spot(StageMap(img, PIXEL))
    assert (row, col) == pytest.approx((604.5, 405), abs=3)


@pytest.mark.parametrize(("cid", "seed"), [
    ("um-mems-pitch", 1),  # the old fallback stopped 147 um from the comb centre, beside a dust grain
    ("um-pic-grating-pitch", 1),  # the old fallback went to dust 805 um away
    ("um-lens-period", 2),
])
def test_fallback_finds_the_offline_target(cid, seed):
    inst = FakeInstrument.for_challenge(cid, seed, scored=True)
    truth.make_aligned(inst)
    spec = challenges.spec(cid)
    inst.set(**config.LOCATE_BEAM.get(spec.specimen, {}))
    m = take_overview(inst)
    assert find_target(m, spec) is None  # these offline cartoons match no recogniser: the fallback decides
    row, col, _ = salient_spot(m)
    target = inst.s.scene.targets[cid]
    assert math.dist(m.to_stage(row, col), (target["x"], target["y"])) < 5e-6
