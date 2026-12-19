"""Locate on the REAL recorded stage maps (fixtures/mini, seed 1), offline.

EYE holds positions read off those maps by eye, as (column, row) in layers/L0.png. They are a rough check, not
the team's ground truth (that is labels.json, see fixtures/README.md). Where several copies of a target exist,
any of them counts.
"""

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from microscopy import challenges, config, locate, measure
from microscopy.instrument.fake import FakeInstrument
from microscopy.locate.overview import StageMap, stitch
from microscopy.locate.recognise import find_target

L0_PIXEL_M, L0_MIDDLE = 1.6536458e-06, 378
COMB = [(269, 412), (412, 412)]
GRATING = [(61, 372.5), (678, 372.5)]
EYE = {
    "um-asic-pad": [(c, r) for r in (65, 702) for c in (114, 182, 250, 318, 385, 453, 521, 589, 656)],
    "um-asic-m1-width": [(581.5, 353)], "um-asic-m2-width": [(610, 353)],
    "um-asic-m3-width": [(639, 353)], "um-asic-m4-width": [(668, 353)],
    "um-lens-diameter": [(378, 379)],
    "um-lens-period": [(559, 450)], "um-lens-pillar-diameter": [(559, 450)],
    "um-pic-cladding": [(520.5, 130.5)], "um-pic-spiral-pitch": [(382, 328)],
    "um-pic-grating-pitch": GRATING, "um-pic-grating-duty": GRATING,
    "um-mems-width": COMB, "um-mems-pitch": COMB, "um-mems-gap": COMB, "um-tilt-height": COMB,
}


def recorded(specimen: str) -> FakeInstrument:
    inst = FakeInstrument.from_fixture(config.FIXTURES_DIR / "mini" / specimen / "1")
    inst.scene.layers = inst.scene.layers[:1]  # the close-up layer has stitching seams a real frame would not have
    return inst


def miss_m(cid: str, x: float, y: float) -> float:
    """Distance from a stage position to the nearest copy of the target."""
    return min(math.dist((x, y), (-(c - L0_MIDDLE) * L0_PIXEL_M, -(r - L0_MIDDLE) * L0_PIXEL_M)) for c, r in EYE[cid])


@pytest.mark.parametrize("cid", challenges.challenge_ids())
def test_target_ends_up_inside_the_view_measure_uses(cid):
    inst = recorded(challenges.spec(cid).specimen)
    inst.set(**{k: v for k, v in challenges.snapshot()[cid]["start"]["controls"].items()
                if k in ("stageX", "stageY", "rot", "tilt", "srot", "bsX", "bsY", "mag")})
    writes = inst.ledger.writes
    res = locate.solve(inst, challenges.briefing(cid))
    assert res.debug["recognised"], res.why
    assert miss_m(cid, res.answer["x"], res.answer["y"]) < measure.FOV_M[cid] / 2
    stage = inst.readouts()["stage"]
    assert (stage["x"], stage["y"]) == pytest.approx((res.answer["x"], res.answer["y"]))  # left on the target
    assert inst.ledger.writes - writes <= 2 + config.FOCUS_MAX_LOOKS + 1  # map, one per focus image, final focus


@pytest.mark.parametrize("cid", challenges.challenge_ids())
def test_recognisers_follow_a_layout_that_moved(cid):
    """Shift the whole map: the answer must shift with it, which a memorised position would not."""
    m = locate.take_overview(recorded(challenges.spec(cid).specimen))
    down, right = 40, -25
    moved = StageMap(np.roll(m.image, (down, right), axis=(0, 1)), m.pixel_m)
    a, b = find_target(m, challenges.spec(cid)), find_target(moved, challenges.spec(cid))
    if cid == "um-asic-pad":  # 18 identical pads: it may pick another one
        assert miss_m(cid, b.stage_x + right * m.pixel_m, b.stage_y + down * m.pixel_m) < 10e-6
    else:
        assert (b.u - a.u, b.v - a.v) == pytest.approx((right, down), abs=2)


def test_empty_map_finds_nothing():
    noise = np.random.default_rng(0).normal(0.3, 0.02, (990, 1024)).astype(np.float32)
    for cid in challenges.challenge_ids():
        assert find_target(StageMap(noise, 1.24e-6), challenges.spec(cid)) is None, cid


def test_lone_pad_on_a_big_empty_map_is_found():
    """It covers only 0.2 % of the map, so the brightness cutoff must not treat it as noise."""
    img = np.random.default_rng(0).normal(0.3, 0.02, (990, 1024)).astype(np.float32)
    img[300:345, 600:645] = 0.7
    hit = find_target(StageMap(img, 1.24e-6), challenges.spec("um-asic-pad"))
    assert (hit.v, hit.u) == pytest.approx((322, 622), abs=1)


def test_stitch_places_tiles_where_the_stage_was():
    # One bright dot at world (0, +100 px): below centre. Seen from two stage heights.
    def tile(stage_y_px):
        img = np.zeros((300, 400), np.float32)
        img[150 + 100 + stage_y_px, 200] = 1.0
        return img, 0.0, stage_y_px * 1e-6

    m = stitch([tile(40), tile(-40)], 1e-6)
    row, col = np.argwhere(m.image > 0.9)[0]
    assert m.to_stage(row, col) == pytest.approx((0.0, -100e-6))


def test_metal_window_and_pads_on_the_live_map():
    """Stage map taken by our own code in the real sandbox (ASIC seed 2, badly out of focus), binned 2x."""
    img = np.asarray(Image.open(config.ROOT / "tests" / "data" / "live_asic2_map.png")).astype(np.float32) / 255
    m = StageMap(img, 2 * 1.240234375e-6)
    # Window read off the map by eye: columns 767 to 920, rows 293 to 625 at full size.
    for level in (1, 2, 3, 4):
        hit = find_target(m, challenges.spec(f"um-asic-m{level}-width"))
        assert hit is not None
        assert hit.u * 2 == pytest.approx(767 + (level - 0.5) * 153 / 4, abs=6)
        assert hit.v * 2 == pytest.approx(459, abs=6)
    assert find_target(m, challenges.spec("um-asic-pad")) is not None


# Real sandbox maps, each from its challenge's own start settings, that earlier versions got wrong.
# Positions (col, row) were read off the maps by eye; 15 um is what the view used for measuring tolerates.
@pytest.mark.parametrize(("seed", "cid", "col", "row"), [
    (3, "um-asic-m2-width", 804, None),  # glowing chip outline was taken for the metal window
    (3, "um-asic-m3-width", 843, None),
    (3, "um-pic-grating-duty", 902, 500),  # target much dimmer than the heater pads
    (3, "um-pic-cladding", 680, 181),
    (2, "um-pic-cladding", 720, 178),
    (3, "um-lens-diameter", 526, 527),
    (4, "um-mems-pitch", 432, 522),  # a folded spring was taken for the comb
])
def test_targets_on_live_maps_that_used_to_fail(seed, cid, col, row):
    img = np.asarray(Image.open(Path(__file__).parent / f"data/maps/seed{seed}_{cid}.png")).astype(np.float32) / 255
    hit = find_target(StageMap(img, 1.240234375e-06), challenges.spec(cid))
    assert hit is not None
    assert abs(hit.u - col) * 1.24 < 15
    if row is not None:
        assert abs(hit.v - row) * 1.24 < 15


@pytest.mark.parametrize("n", [1, 2, 4, 5, 16, 32])
def test_separable_square_morphology_matches_the_square(n):
    from scipy import ndimage

    from microscopy.locate import recognise

    rng = np.random.default_rng(n)
    m = ndimage.gaussian_filter(rng.random((120, 170)), 3) > 0.5
    assert (recognise._opening(m, n) == ndimage.binary_opening(m, np.ones((n, n)))).all()
    assert (recognise._closing(m, n) == ndimage.binary_closing(m, np.ones((n, n)))).all()


def test_known_settings_cost_one_write_and_one_frame():
    cid = "um-asic-pad"
    inst = FakeInstrument.for_challenge(cid, seed=2)
    t = inst.scene.targets[cid]
    known = {"x": t["x"], "y": t["y"], "focus": inst.s.focus_true()}
    w, r = inst.ledger.writes, inst.ledger.requests
    res = locate.solve(inst, challenges.briefing(cid), known=known)
    assert res.answer == pytest.approx({"x": t["x"], "y": t["y"]})
    assert (inst.ledger.writes - w, inst.ledger.requests - r) == (1, 2)
    assert inst.controls()["focus"] == pytest.approx(known["focus"])


def test_known_settings_with_nothing_there_fall_back_to_the_map():
    cid = "um-asic-pad"
    inst = FakeInstrument.for_challenge(cid, seed=2)
    res = locate.solve(inst, challenges.briefing(cid), known={"x": 5.9e-4, "y": 5.9e-4, "focus": 0.03})
    assert res.debug.get("candidate") is not None  # mapped and recognised instead
