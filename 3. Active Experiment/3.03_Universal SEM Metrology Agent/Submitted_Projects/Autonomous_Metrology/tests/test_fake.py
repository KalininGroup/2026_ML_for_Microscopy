"""FakeInstrument: same interface as Instrument, plausible physics, exact truth."""

import json

import numpy as np
import pytest
from scipy import ndimage
from skimage.registration import phase_cross_correlation

from microscopy import challenges
from microscopy.instrument import Instrument, TouchAlarmRisk
from microscopy.instrument.fake import FakeInstrument, FakeTwinError
from microscopy.instrument.fixtures import RecordPlan, load_scene, record_fixture
from microscopy.instrument.panel import parse_panel

CID = "um-asic-pad"


def grad_energy(img):
    a = ndimage.gaussian_filter(img.astype(float), 2.0)  # denoise first: shot noise is high-frequency
    return float(np.mean(np.diff(a, axis=1) ** 2) + np.mean(np.diff(a, axis=0) ** 2))


def on_target(seed=2, mag=1200.0):
    """Unscored fake, aligned, centred on the target, low noise."""
    inst = FakeInstrument.for_challenge(CID, seed=seed, scored=False)
    t = inst.scene.targets[CID]
    inst.set(stageX=t["x"], stageY=t["y"], mag=mag, dwell=5e-6, srot=0.0, rot=0.0, tilt=0.0)
    for a in ("autoSource", "autoLens", "autoFocus", "autoStig"):
        inst.act(a)
    return inst


def test_is_an_instrument_with_same_api():
    inst = FakeInstrument.for_challenge(CID)
    assert isinstance(inst, Instrument)
    for name in ("schema", "readouts", "controls", "state", "acquire", "set", "act", "wait", "move_to", "submit"):
        assert callable(getattr(inst, name))
    img, ro = inst.acquire()
    assert img.shape == (768, 1024) and img.dtype == np.uint16
    for key in ("mag", "hfw", "pixel", "focus", "stage", "wdMin", "touchAlarm", "frameTime", "probeCurrent", "panel"):
        assert key in ro
    assert inst.ledger.images == 1 and inst.ledger.dose_est_C > 0


def test_scored_fake_locks_autos_and_starts_misaligned():
    inst = FakeInstrument.for_challenge(CID, seed=3)
    assert "autoFocus" not in inst.schema()["actions"]
    with pytest.raises(FakeTwinError):
        inst.act("autoFocus")
    ro = inst.readouts()
    assert ro["gunTransmission"] < 0.5  # misaligned gun
    start = challenges.snapshot()[CID]["start"]["controls"]
    assert ro["mag"] == start["mag"] and inst.controls()["res"] == start["res"]


def test_defocus_and_stig_blur_and_autofocus_restores():
    inst = on_target()
    sharp = grad_energy(inst.acquire()[0])
    f0 = inst.controls()["focus"]
    inst.set(focus=f0 + 3e-4)
    blurred = grad_energy(inst.acquire()[0])
    inst.act("autoFocus")
    assert inst.controls()["focus"] == pytest.approx(f0)
    inst.set(stigX=inst.controls()["stigX"] + 0.5)
    astig = grad_energy(inst.acquire()[0])
    assert blurred < 0.8 * sharp and astig < 0.95 * sharp


def test_gun_misalignment_lowers_signal_to_noise():
    inst = on_target()
    good = inst.readouts()["gunTransmission"]
    inst.set(gtX=inst.controls()["gtX"] + 0.4)
    assert inst.readouts()["gunTransmission"] < 0.2 * good
    assert parse_panel(inst.readouts())["gun_pct"] < 0.2 * parse_panel({"panel": {"gunMeta": "current 100 %"}})["gun_pct"]


def test_stage_move_shifts_content_right():
    inst = on_target(mag=800.0)
    a, ro = inst.acquire()
    inst.set(stageX=inst.controls()["stageX"] + 40 * ro["pixel"])
    b, _ = inst.acquire()
    shift, _, _ = phase_cross_correlation(a.astype(float), b.astype(float), upsample_factor=4)
    assert shift[1] == pytest.approx(-40, abs=2)  # content moved +40 px in u (right)


def test_touch_guard_and_alarm():
    inst = FakeInstrument.for_challenge(CID)
    with pytest.raises(TouchAlarmRisk):
        inst.set(wd=3.05e-3)
    inst.s.set(wd=3.0e-3)  # bypass the guard: the fake raises the alarm like the server
    inst.readouts()
    assert inst.ledger.touch_alarms == 1


def test_fake_submit_judges_against_truth():
    inst = FakeInstrument.for_challenge(CID)
    truth = inst.scene.targets[CID]["value"]
    assert inst.submit(value=truth * 1.005)["correct"]
    assert not inst.submit(value=truth * 1.2)["correct"]


def test_panel_parses_real_sandbox_text():
    ro = {"panel": {
        "apMeta": "Wobble image swing ≈ 11.1 px · aim for 0 (no sideways motion)",
        "scMeta": "Image shift on stigmating ≈ 1.4 px per modulation · aim for 0",
        "gunMeta": "Transmitted beam current 4 % · Source Tilt for maximum brightness (Crossover)",
        "spotMeta": "Probe ≈ 4.83 nm · I ≈ 4.6 pA · 28.7 e⁻/px",
        "lensMeta": "Obj. lens 1.7481 A · sample WD 10.00 mm · DoF ≈ 98.4 µm"}}
    p = parse_panel(ro)
    assert (p["wobble_px"], p["stig_shift_px"], p["gun_pct"], p["electrons_per_px"]) == (11.1, 1.4, 4.0, 28.7)
    assert p["dof_m"] == pytest.approx(98.4e-6)
    assert parse_panel({})["wobble_px"] is None


def test_record_and_replay_fixture(tmp_path):
    inst = FakeInstrument.for_challenge(CID, seed=4, scored=False)
    plan = RecordPlan(map_grid=(1, 1), detail_grid=(1, 1), focus_offsets_m=(0.0, 1e-4), stig_offsets=(0.0,),
                      mag_ladder=(300.0,))
    out = record_fixture(inst, "asic", 4, tmp_path / "asic" / "4", challenge_id=CID, plan=plan, log=lambda *a: None)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["truth_controls"]["focus"] and len(meta["layers"]) == 2
    scene, seed = load_scene(out)
    assert seed == 4 and len(scene.frames) == meta["frames"]
    replay = FakeInstrument(scene, seed)
    fr = scene.frames[-1]
    replay.set(**{k: v for k, v in fr["controls"].items() if v is not None})
    assert np.array_equal(replay.acquire()[0], fr["image"])  # recorded frame comes back exactly
