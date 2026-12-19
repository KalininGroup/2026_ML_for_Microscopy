"""Autofocus: the score on real sandbox images, then the search on the offline microscope."""

import numpy as np
import pytest
from PIL import Image

from microscopy import align, config
from microscopy.align.focus import edge_score
from microscopy.imaging import sharpness
from microscopy.instrument.fake import FakeInstrument

PAD = "um-asic-pad"


def live(name: str) -> np.ndarray:
    """Crop of a real sandbox frame (ASIC seed 2, 2026-12-15)."""
    return np.asarray(Image.open(config.ROOT / "tests" / "data" / f"live_asic2_{name}.png"))


def test_score_ranks_real_images_correctly():
    sharp, blurred, empty = (edge_score(live(n)) for n in ("pad_sharp", "pad_blurred", "empty"))
    assert sharp[0] > 10 * blurred[0] > 0
    assert sharp[1] > config.FOCUS_MIN_SIGNIFICANCE
    assert empty[1] < config.FOCUS_MIN_SIGNIFICANCE  # noise and charging streaks, no specimen detail
    # The old metric got this backwards, which is why focus went the wrong way live.
    assert sharpness(live("empty")) > sharpness(live("pad_sharp"))


def on_pad(seed: int) -> FakeInstrument:
    inst = FakeInstrument.for_challenge(PAD, seed=seed, scored=False)
    t = inst.scene.targets[PAD]
    inst.set(stageX=t["x"], stageY=t["y"], mag=0.127 / config.FOCUS_FOV_M, srot=0.0, rot=0.0, tilt=0.0)
    return inst


@pytest.mark.parametrize("start_error_m", [-9e-4, -5e-4, 0.0, 3.3e-4, 9e-4])
def test_finds_focus_from_either_side(start_error_m):
    inst = on_pad(seed=2)
    inst.set(focus=inst.s.focus_true() + start_error_m)
    writes = inst.ledger.writes
    assert align.autofocus(inst) > 0
    assert abs(inst.s.errors()["focus"]) < 5e-5
    assert inst.ledger.writes - writes <= 12


def test_empty_view_leaves_focus_alone():
    inst = on_pad(seed=2)
    inst.scene.layers = []  # nothing but background and noise
    inst.set(focus=0.0107)
    assert align.autofocus(inst) == 0.0
    assert inst.controls()["focus"] == pytest.approx(0.0107)


def test_one_round_spoiled_by_charging_does_not_lose_the_peak():
    """Real readings from photonic seed 2: the middle three came after surface charge had changed the image."""
    from microscopy.align.focus import _peak

    focus_um = [9510.8, 10010.8, 10510.8, 11010.8, 11510.8, 11096.6, 11221.6, 11346.6]
    scores = [1240, 5036, 13717, 84036, 41444, 24650, 37755, 59018]
    assert abs(_peak([f * 1e-6 for f in focus_um], scores) * 1e6 - 10913) < 60  # 10913: the sandbox autofocus


def test_autostig_recovers_diagonal_astigmatism():
    from microscopy.align import autostig
    from microscopy.harness import truth
    from microscopy.instrument.fake import FakeInstrument

    cid = "um-mems-width"
    inst = FakeInstrument.for_challenge(cid, seed=2)
    truth.make_aligned(inst)
    truth.go_to_target(inst, cid)
    inst.set(mag=0.127 / 30e-6)
    true = inst.controls()["stigY"]
    inst.set(stigY=true + 0.3)
    assert autostig(inst) == pytest.approx(true, abs=0.05)


# ---- locate's focus search: bracket_search / focus_target ------------------------------------------------------
def curve(peak_m: float, width_m: float = 60e-6, top: float = 1e5):
    """Noise-free score against focus with the 1/blur shape of real sweeps, and a significance that follows it."""
    looked: list[float] = []

    def look(f: float) -> tuple[float, float]:
        looked.append(f)
        s = top / np.sqrt(1 + ((f - peak_m) / width_m) ** 2)
        return s, 30 * s / top

    return look, looked


@pytest.mark.parametrize("offset_m", [-180e-6, -100e-6, -40e-6, 0.0, 60e-6])
def test_bracket_search_inside_the_window_takes_7_or_8_images(offset_m):
    from microscopy.align.focus import bracket_search

    centre = 0.0105
    look, looked = curve(centre + offset_m)
    best = bracket_search(look, centre)
    assert abs(best - (centre + offset_m)) < 10e-6
    assert len(looked) <= 8  # 5 + 2 fine; +1 when an end reading still scores half the best (FOCUS_END_RATIO)


@pytest.mark.parametrize("offset_m", [-450e-6, 350e-6, 650e-6])
def test_bracket_search_follows_the_slope_out_of_the_window(offset_m):
    """Live um-asic-m3-width was in focus 0.55-0.75 mm above wd, far outside the window wd -0.3..+0.1 mm."""
    from microscopy.align.focus import bracket_search

    centre = 0.0105
    look, looked = curve(centre + offset_m, width_m=90e-6)
    best = bracket_search(look, centre)
    assert abs(best - (centre + offset_m)) < 30e-6
    assert len(looked) <= config.FOCUS_MAX_LOOKS


def test_bracket_search_real_m3_sweep():
    """Recorded live um-asic-m3-width locate sweep (2026-12-17), focus relative to the stage wd: the scores rose all
    the way to the end of the old +-1 mm sweep; the measure stage then found focus at about +0.75 mm. Beyond the
    recording (+0.55 mm) the curve is assumed to peak there and fall like the side that was recorded."""
    from microscopy.align.focus import bracket_search

    rel_um = [-1609, -1109, -609, -109, 266, 391, 485, 516, 547, 750, 950, 1250]
    score = [0, 2.1e4, 1.37e5, 2.03e5, 5.75e5, 6.1e5, 7.29e5, 7.5e5, 7.58e5, 8.0e5, 6.0e5, 3.0e5]
    wd = 0.009249863553

    def look(f: float) -> tuple[float, float]:
        s = float(np.interp((f - wd) * 1e6, rel_um, score))
        return s, 50 * s / 8e5

    best = bracket_search(look, wd + config.FOCUS_WD_OFFSET_M)
    assert (best - wd) * 1e6 > 547  # past everything the old sweep looked at


def test_bracket_search_gives_up_on_an_empty_view():
    from microscopy.align.focus import bracket_search

    looked = []
    assert bracket_search(lambda f: looked.append(f) or (1.0, 0.5), 0.0105) is None
    assert len(looked) == config.FOCUS_POINTS + 2


def test_peak_survives_repeated_readings():
    """Three readings at one focus made the fit singular (numpy LinAlgError, the stage failed)."""
    from microscopy.align.focus import _peak

    f = [0.0110, 0.0115, 0.0115, 0.0115, 0.0120]
    assert 0.0110 < _peak(f, [1e4, 5e4, 6e4, 5.5e4, 2e4]) < 0.0120


@pytest.mark.parametrize("focus_offset_m", [-2e-4, -5e-5, 1e-4, 2.5e-4])
def test_focus_target_on_the_fake_pad(focus_offset_m):
    """Starts 0.45 mm out of focus as scored challenges do; reads nothing; the move rides on the first frame."""
    from microscopy.align.focus import focus_target

    inst = FakeInstrument.for_challenge(PAD, seed=2, scored=False)
    inst.scene.truth["focus_offset"] = focus_offset_m
    t = inst.scene.targets[PAD]
    inst.set(srot=0.0, rot=0.0, tilt=0.0, focus=inst.s.focus_true() + 4.5e-4)
    ro = inst.readouts()
    writes, requests, images = inst.ledger.writes, inst.ledger.requests, inst.ledger.images
    score = focus_target(inst, ro["focus"], ro["stage"]["wd"],
                         first={"stageX": t["x"], "stageY": t["y"], "mag": 0.127 / config.FOCUS_FOV_M})
    assert score > 0
    assert abs(inst.s.errors()["focus"]) < 2e-5
    n = inst.ledger.images - images
    assert inst.ledger.writes - writes == n + 1  # one per image + the final focus: the move cost no write
    assert inst.ledger.requests - requests == 2 * n + 1  # no reads
    assert n <= config.FOCUS_MAX_LOOKS


def test_focus_target_empty_view_restores_focus():
    from microscopy.align.focus import focus_target

    inst = on_pad(seed=2)
    inst.scene.layers = []
    inst.set(focus=0.0107)
    assert focus_target(inst, 0.0107, float(inst.readouts()["stage"]["wd"])) == 0.0
    assert inst.controls()["focus"] == pytest.approx(0.0107)
