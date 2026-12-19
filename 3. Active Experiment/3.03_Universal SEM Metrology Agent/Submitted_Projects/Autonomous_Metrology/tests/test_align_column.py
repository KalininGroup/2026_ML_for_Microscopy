"""Column alignment: the maths on its own, then the whole thing on the offline microscope."""

import math

import numpy as np
import pytest

from microscopy import align, config, trace
from microscopy.align.column import (
    distance_meter_candidates,
    fit_distance_meter,
    gun_peak_offsets,
    gun_width,
    parabola_peak_offset,
    zero_of_distance_meter,
)
from microscopy.challenges import briefing
from microscopy.instrument.fake import FakeInstrument, FakeTwinError

REAL_GUN_WIDTHS = np.array([0.06, 0.06, 0.10, 0.10])  # fitted to every gun reading of the scored runs, 2026-12-17


def real_gun(inst):
    """Give the fake the gun meter of the real microscope (tilt and shift knobs have different widths)."""
    def transmission():
        e = inst.s.errors()
        return math.exp(-sum(e[k] ** 2 / w for k, w in zip(("gtX", "gtY", "gsX", "gsY"), REAL_GUN_WIDTHS)))

    inst.s.transmission = transmission


def test_gun_offsets_from_one_step_per_knob_with_known_widths():
    peak, here, step = np.array([-0.34, 0.08, 0.05, -0.32]), np.zeros(4), 0.15

    def log_t(p):
        return -float(np.sum((p - peak) ** 2 / REAL_GUN_WIDTHS))

    plus = [log_t(here + step * np.eye(4)[i]) for i in range(4)]
    assert gun_peak_offsets(log_t(here), np.array(plus), step, REAL_GUN_WIDTHS) == pytest.approx(peak - here)


def test_gun_width_from_three_readings():
    def f(x):
        return -((x - 0.3) ** 2) / 0.06

    assert gun_width(f(-0.15), f(0.0), f(0.15), 0.15) == pytest.approx(0.06)
    assert gun_width(0.0, 1.0, 2.0, 0.15) is None  # no peak


def test_three_meter_readings_give_the_target_among_two_answers():
    target = np.array([0.32, -0.46])
    pts = np.array([[0.0, 0.0], [0.2, 0.0], [0.0, 0.2]])
    values = 30.0 * np.linalg.norm(pts - target, axis=1)
    assert any(np.allclose(c, target) for c in distance_meter_candidates(pts, values))
    assert fit_distance_meter(pts, values) == pytest.approx(target, abs=1e-6)  # the far answer wins


@pytest.mark.parametrize("scale", [4.5, 30.0])
def test_meter_fit_with_rounded_readings_lands_close(scale):
    """The panel rounds to 0.1 px. With 4 readings the fit must land within a fraction of a pixel."""
    target = np.array([-0.4, 0.46])
    pts = np.array([[0.0, 0.0], [0.2, 0.0], [0.0, 0.2], [-0.3, 0.3]])
    values = np.round(scale * np.linalg.norm(pts - target, axis=1), 1)
    assert scale * np.linalg.norm(fit_distance_meter(pts, values) - target) < 0.15


def test_parabola_finds_the_exact_peak():
    def f(x):
        return -3.0 * (x - 0.4) ** 2

    assert parabola_peak_offset(f(-0.1), f(0.0), f(0.1), 0.1) == pytest.approx(0.4)


def test_parabola_without_a_peak_steps_uphill():
    assert parabola_peak_offset(0.0, 1.0, 2.0, 0.1) == pytest.approx(0.1)
    assert parabola_peak_offset(2.0, 1.0, 0.0, 0.1) == pytest.approx(-0.1)
    assert parabola_peak_offset(1.0, 1.0, 1.0, 0.1) == 0.0


def test_distance_meter_is_solved_for_any_scale():
    target = np.array([0.28, -0.25])
    pts = np.array([[0.0, 0.0], [0.2, 0.0], [-0.2, 0.0], [0.0, 0.2]])
    for scale in (6.0, 35.0):
        values = scale * np.linalg.norm(pts - target, axis=1)
        assert zero_of_distance_meter(pts, values) == pytest.approx(target)


def test_distance_meter_rejects_flat_readings():
    pts = np.array([[0.0, 0.0], [0.2, 0.0], [-0.2, 0.0], [0.0, 0.2]])
    assert zero_of_distance_meter(pts, np.full(4, 5.0)) is None


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
@pytest.mark.parametrize("cid", ["um-asic-pad", "um-mems-width"])
def test_column_is_aligned_from_the_challenge_start(cid, seed):
    inst = FakeInstrument.for_challenge(cid, seed=seed)  # scored-like: the autos are locked
    assert inst.s.transmission() < 0.9
    writes = inst.ledger.writes
    meters = align.align_column(inst)
    err = inst.s.errors()  # hidden truth: the solver never sees this
    assert inst.s.transmission() > 0.95
    assert math.hypot(err["apX"], err["apY"]) < 0.03
    assert math.hypot(err["scX"], err["scY"]) < 0.05
    assert meters["gun_pct"] >= 95
    assert inst.ledger.writes - writes <= 15  # the fake's gun widths are not the real ones: 3 writes extra
    assert inst.ledger.touch_alarms == 0


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_real_gun_takes_four_or_five_writes_for_everything(seed):
    """With the real gun widths, 3 steps fix the gun up to the sign of the 4th knob; the meters ride along."""
    inst = FakeInstrument.for_challenge("um-lens-diameter", seed=seed)
    real_gun(inst)
    meters = align.align_column(inst)
    err = inst.s.errors()
    assert inst.s.transmission() > 0.99
    assert meters["wobble_px"] <= config.WOBBLE_GOOD_ENOUGH_PX
    assert math.hypot(err["scX"], err["scY"]) < 0.05
    assert inst.ledger.writes <= 6
    assert inst.ledger.requests <= 13


def test_aperture_and_stig_centre_share_writes():
    inst = FakeInstrument.for_challenge("um-asic-pad", seed=3)
    align.align_column(inst)
    meter_writes = [e for e in inst.ledger.events if e["kind"] == "set" and ("apX" in e or "scX" in e)]
    assert all("apX" in e and "scX" in e for e in meter_writes[:2])  # the two probes move both


def test_stig_meter_that_also_reads_the_aperture_is_still_aligned():
    """If the stig-centre meter also depended on the aperture, sharing writes would mislead its fit: the
    stig centre is then aligned again on its own."""
    inst = FakeInstrument.for_challenge("um-asic-pad", seed=2)
    raw = inst.s.readouts

    def coupled():
        ro = raw()
        e = inst.s.errors()
        swing = 6.0 * math.hypot(e["scX"] + e["apX"], e["scY"] + e["apY"])
        ro["panel"] = {**ro["panel"], "scMeta": f"Image shift on stigmating ≈ {swing:.1f} px per modulation"}
        return ro

    inst.s.readouts = coupled
    seen = len(trace.get().events)
    meters = align.align_column(inst)
    err = inst.s.errors()
    assert math.hypot(err["apX"], err["apY"]) < 0.03
    assert meters["stig_shift_px"] <= config.STIG_SHIFT_GOOD_ENOUGH_PX
    assert any(e["action"] == "part_alone" for e in trace.get().events[seen:])


def test_good_start_setting_costs_one_write():
    inst = FakeInstrument.for_challenge("um-asic-pad", seed=3)
    truth = {k: inst.scene.truth.get(k, 0.0) for k in ("gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY")}
    meters = align.align_column(inst, start=truth)
    assert (inst.ledger.writes, inst.ledger.requests) == (1, 2)
    assert meters["gun_pct"] == 100 and meters["wobble_px"] == 0 and meters["stig_shift_px"] == 0


def test_wrong_start_setting_is_aligned_from_there():
    inst = FakeInstrument.for_challenge("um-asic-pad", seed=3)
    truth = inst.scene.truth
    align.align_column(inst, start={"gtX": truth.get("gtX", 0.0) + 0.2, "apX": truth.get("apX", 0.0) - 0.3})
    err = inst.s.errors()
    assert inst.s.transmission() > 0.95
    assert math.hypot(err["apX"], err["apY"]) < 0.03


def test_solve_on_the_real_meters_takes_about_ten_requests():
    inst = FakeInstrument.for_challenge("um-mems-gap", seed=2)
    real_gun(inst)
    align.solve(inst, briefing("um-mems-gap"))
    assert inst.ledger.writes <= 5
    assert inst.ledger.requests <= 11


def test_already_aligned_column_is_left_alone():
    inst = FakeInstrument.for_challenge("um-asic-pad", seed=2, scored=False)
    before = inst.s.errors()
    align.align_column(inst)
    assert inst.s.errors() == pytest.approx(before)
    assert inst.ledger.writes == 0


def test_missing_meters_change_nothing(stub_inst):
    meters = align.align_column(stub_inst)
    assert meters["gun_pct"] is None
    assert stub_inst.ledger.writes == 0


def break_server(inst, first_bad_write, bad_writes, status=503):
    """Make the fake server refuse `bad_writes` writes in a row, starting at the given one."""
    real, count = inst.s.set, {"n": 0}

    def flaky(**values):
        count["n"] += 1
        if first_bad_write <= count["n"] < first_bad_write + bad_writes:
            raise FakeTwinError(status, "server busy", "busy", retry_after=0.001)
        return real(**values)

    inst.s.set = flaky


@pytest.mark.parametrize("write", [2, 4, 6, 8])  # shared probes, first jump, gun width steps, last gun jump
def test_recovers_from_an_outage(write):
    inst = FakeInstrument.for_challenge("um-asic-pad", seed=2)
    inst.retry_until_s = 0  # client gives up at once, so the error reaches align's own outage recovery
    break_server(inst, write, 5)
    align.align_column(inst)
    err = inst.s.errors()
    assert inst.s.transmission() > 0.95
    assert math.hypot(err["apX"], err["apY"]) < 0.03
    assert math.hypot(err["scX"], err["scY"]) < 0.05


def test_server_that_stays_down_still_raises(monkeypatch):
    monkeypatch.setattr(config, "OUTAGE_PATIENCE_S", 0.05)
    inst = FakeInstrument.for_challenge("um-asic-pad", seed=2)
    inst.retry_until_s = 0  # client gives up at once, so only align's outage patience is tested
    break_server(inst, 8, 10_000)
    with pytest.raises(FakeTwinError):
        align.align_column(inst)


def test_other_errors_are_not_hidden():
    inst = FakeInstrument.for_challenge("um-asic-pad", seed=2)
    break_server(inst, 8, 1, status=409)  # e.g. the run is over: recovering would be wrong
    with pytest.raises(FakeTwinError):
        align.align_column(inst)


def test_every_probe_is_logged():
    inst = FakeInstrument.for_challenge("um-asic-pad", seed=2)
    seen = len(trace.get().events)
    align.align_column(inst)
    probes = [e["params"] for e in trace.get().events[seen:] if e["action"] == "probe"]
    assert {p["meter"] for p in probes} == {"gun_transmission", "wobble_px", "stig_shift_px"}
    assert all(math.isfinite(p["reading"]) for p in probes)
    assert {"gtX", "gtY", "gsX", "gsY"} <= set(probes[0])


def freeze_panel(inst, refresh_on_wait):
    """Panel texts keep their old value until the clock moves, as seen in the real sandbox."""
    raw_readouts, raw_wait = inst.s.readouts, inst.s.wait
    shown = {"panel": raw_readouts()["panel"]}

    def wait(seconds):
        out = raw_wait(seconds)
        if refresh_on_wait:
            shown["panel"] = raw_readouts()["panel"]
        return {**out, "readouts": {**raw_readouts(), **shown}}

    inst.s.readouts = lambda: {**raw_readouts(), **shown}
    inst.s.wait = wait


def test_aligns_when_the_panel_only_refreshes_with_the_clock():
    inst = FakeInstrument.for_challenge("um-asic-pad", seed=2)
    freeze_panel(inst, refresh_on_wait=True)
    align.align_column(inst)
    err = inst.s.errors()
    assert math.hypot(err["apX"], err["apY"]) < 0.03
    assert math.hypot(err["scX"], err["scY"]) < 0.05


def test_gives_up_early_on_a_meter_that_never_moves():
    inst = FakeInstrument.for_challenge("um-asic-pad", seed=2)
    freeze_panel(inst, refresh_on_wait=False)
    before, seen = inst.controls(), len(trace.get().events)
    align.align_column(inst)
    after, events = inst.controls(), trace.get().events[seen:]
    assert [e["params"]["meter"] for e in events if e["action"] == "meter_frozen"] == ["wobble_px", "stig_shift_px"]
    assert all(after[k] == before[k] for k in ("apX", "apY", "scX", "scY"))  # put back where they were
