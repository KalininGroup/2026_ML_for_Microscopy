"""Measure: fewer requests for the same work (controls known within solve, merged writes, reused frames)."""

import numpy as np
import pytest
from scipy import ndimage

from microscopy import challenges, measure
from microscopy.harness import truth
from microscopy.instrument.fake import FakeInstrument
from microscopy.measure import asic


def _solve(cid: str, seed: int = 1) -> tuple[FakeInstrument, int, int]:
    inst = FakeInstrument.for_challenge(cid, seed)
    truth.make_aligned(inst)
    assert truth.go_to_target(inst, cid)
    led = inst.ledger
    w0 = led.writes
    reads = []
    orig = inst.controls
    inst.controls = lambda: reads.append(1) or orig()
    measure.solve(inst, challenges.briefing(cid))  # the count matters here, not the answer
    return inst, len(reads), led.writes - w0


@pytest.mark.parametrize("cid", ["um-asic-m1-width", "um-lens-pillar-diameter", "um-lens-period", "um-tilt-height",
                                 "um-pic-spiral-pitch", "um-pic-grating-duty"])
def test_solve_reads_the_controls_at_most_once(cid):
    _, reads, _ = _solve(cid)
    assert reads <= 1


def test_tilt_height_takes_the_tilt_from_the_set_reply():
    _, reads, _ = _solve("um-tilt-height")
    assert reads == 0


def test_known_controls_end_with_solve():
    inst, _, _ = _solve("um-asic-m1-width")
    assert id(inst) not in measure._KNOWN


def test_centring_and_zoom_are_one_write():
    inst = FakeInstrument.for_challenge("um-asic-m1-width", 1)
    inst.s.set(srot=0.0, rot=0.0, tilt=0.0)  # stage moves only at srot = rot = tilt = 0
    sets = []
    orig = inst.s.set
    inst.s.set = lambda **v: sets.append(sorted(v)) or orig(**v)
    measure._KNOWN[id(inst)] = measure._Known()
    try:
        moved = measure._centre_on_box(inst, (slice(10, 20), slice(10, 20)), inst.acquire()[1], "x", dead_frac=0.0,
                                       also={"mag": 5000.0, "dwell": 1.5e-6})
    finally:
        measure._KNOWN.pop(id(inst), None)
    assert moved and sets == [["dwell", "mag", "stageX", "stageY"]]


def test_find_tracks_long_and_central_fit_only_what_is_used():
    img = np.zeros((768, 1024))
    for k, x in enumerate(range(100, 900, 60)):
        img[100:700 if k % 3 else 300, x:x + 20] = 1.0  # long tracks, every third one short
    img[380:390, 500:560] = 1.0  # a short horizontal one near the centre
    img = ndimage.gaussian_filter(img, 1.5) + 0.02 * np.random.default_rng(0).standard_normal(img.shape)
    every = asic.find_tracks(img)
    longs = asic.find_tracks(img, "long")
    assert len(longs) < len(every)
    key = [[(t.cx, t.cy, t.width) for t in s] for s in asic.group_steps(every)]
    assert [[(t.cx, t.cy, t.width) for t in s] for s in asic.group_steps(longs)] == key
    central = asic.find_tracks(img, "central")
    assert central == [min(every, key=lambda t: np.hypot(t.cx - 512, t.cy - 384))]


class RunBudgetSpent(RuntimeError):  # stands in for microscopy.instrument.RunBudgetSpent (instrument branch)
    pass


def test_budget_stop_while_tuning_keeps_the_reading():
    from microscopy.measure import sharpen

    inst = FakeInstrument.for_challenge("um-asic-m1-width", 1)

    def refuse(**_):
        raise RunBudgetSpent("2 actions left")

    inst.set = refuse
    fa = {"ok": True, "sigma_px": 9.0, "W_px": 40.0, "value": 1.0}
    log, out = sharpen.sharpen(inst, fa, lambda im, px: {"ok": True, "sigma_px": 1.0, "W_px": 40.0}, 0.03)
    assert out is fa and sharpen.spent(log)


def test_other_runtime_errors_are_not_swallowed():
    from microscopy.measure import sharpen

    inst = FakeInstrument.for_challenge("um-asic-m1-width", 1)

    def broken(**_):
        raise RuntimeError("bug")

    inst.set = broken
    with pytest.raises(RuntimeError, match="bug"):
        sharpen.sharpen(inst, {"ok": True, "sigma_px": 9.0, "W_px": 40.0}, lambda im, px: {}, 0.03)


def test_budget_stop_in_solve_answers_with_capped_confidence():
    cid = "um-mems-width"
    inst = FakeInstrument.for_challenge(cid, 1)
    truth.go_to_target(inst, cid)
    # 120 um out of focus, so the solver tunes (11 writes on this seed). Since the comb works at beam spot 3 the
    # misaligned column alone no longer blurs the fingers enough to start the tuning.
    inst.set(focus=float(inst.controls()["focus"]) + 120e-6)
    orig, n = inst.set, [0]

    def limited(**kw):
        n[0] += 1
        if n[0] > 6:
            raise RunBudgetSpent("2 actions left")
        return orig(**kw)

    inst.set = limited
    res = measure.solve(inst, challenges.briefing(cid))
    assert res.answer.get("value") and res.confidence <= measure.BUDGET_CONFIDENCE
    assert "run budget spent" in res.why
