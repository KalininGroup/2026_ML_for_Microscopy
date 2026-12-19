"""imaging/, trace, and the align helpers other modules call."""

import json

import numpy as np
import pytest
from scipy import ndimage

from microscopy import align, challenges, orchestrator, trace
from microscopy.imaging import METRICS, line_profile, normalize, pixel_for_stage, pixel_size, sharpness, stage_for_pixel
from microscopy.instrument.fake import FakeInstrument


def edges_image(seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((768, 1024))
    img[:, 300:500] = 1.0
    img[200:400, 600:900] = 1.0
    return img * 40000 + 10000 + rng.normal(0, 500, img.shape)


@pytest.mark.parametrize("method", list(METRICS))
def test_every_metric_prefers_sharp(method):
    sharp = edges_image()
    blur = ndimage.gaussian_filter(sharp, 6)
    assert sharpness(sharp, method) > sharpness(blur, method)


def test_geometry_round_trip_and_doc_convention():
    ro = {"pixel": 1e-7, "stage": {"x": 1e-4, "y": -2e-4, "tilt": 0.0, "rot": 0.0}}
    x, y = stage_for_pixel(612, 384, ro)  # feature 100 px right of centre
    assert x == pytest.approx(1e-4 - 100 * 1e-7) and y == pytest.approx(-2e-4)
    assert pixel_for_stage(x, y, ro) == pytest.approx((612, 384))
    assert pixel_size({"hfw": 1.024e-4}) == pytest.approx(1e-7)
    assert pixel_size({"mag": 300}) == pytest.approx(0.127 / 300 / 1024)
    with pytest.raises(NotImplementedError):
        stage_for_pixel(0, 0, ro, srot=0.3)


def test_normalize_and_profile():
    img = edges_image()
    n = normalize(img)
    assert n.min() == 0.0 and n.max() == 1.0
    prof = line_profile(img, (200, 100), (600, 100), width=7)
    assert prof[50] < 20000 < prof[200]


def test_trace_file_schema(tmp_path):
    with trace.run(tmp_path / "r1") as tr:
        inst = FakeInstrument.for_challenge("um-asic-pad", seed=1)
        inst.acquire()
        inst.set(focus=0.011)
        trace.emit("measure", "edges", params={"n": 3}, confidence=0.4, why="three edges")
    events = trace.load(tr.path)
    keys = {"v", "run_id", "seq", "ts", "t", "module", "action", "params", "image", "dose_C", "confidence", "why",
            "ledger"}
    assert all(set(e) == keys for e in events)
    assert [e["seq"] for e in events] == list(range(len(events)))
    acq = next(e for e in events if e["action"] == "acquire")
    assert acq["module"] == "instrument" and (tr.run_dir / acq["image"]).exists() and acq["dose_C"] > 0
    assert events[-1]["module"] == "measure" and events[-1]["confidence"] == 0.4
    assert events[-1]["ledger"] == {} and acq["ledger"]["images"] == 1
    json.dumps(events)


def test_orchestrator_events_reach_trace():
    tr = trace.MemoryTracer()
    prev = trace.set_current(tr)
    try:
        inst = FakeInstrument.for_challenge("um-mems-gap", seed=1)
        orchestrator.run(inst, challenges.briefing("um-mems-gap"))
    finally:
        trace.set_current(prev)
    mods = {(e["module"], e["action"]) for e in tr.events}
    assert {("align", "stage"), ("locate", "stage"), ("measure", "stage"), ("orchestrator", "decision")} <= mods


def test_autofocus_baseline_finds_focus_on_fake():
    cid = "um-asic-pad"
    inst = FakeInstrument.for_challenge(cid, seed=2, scored=False)
    t = inst.scene.targets[cid]
    inst.set(stageX=t["x"], stageY=t["y"], mag=1200.0, srot=0.0, rot=0.0, tilt=0.0, dwell=3e-6)
    for a in ("autoSource", "autoLens", "autoFocus"):
        inst.act(a)
    f_true = inst.controls()["focus"]
    inst.set(focus=f_true + 4e-4)
    align.autofocus(inst)
    assert abs(inst.controls()["focus"] - f_true) < 5e-5


def test_ensure_imaging_pumps_and_turns_beam_on():
    inst = FakeInstrument.for_challenge("um-asic-pad", seed=1)
    inst.s.act("vent")
    align.ensure_imaging(inst)
    ro = inst.readouts()
    assert ro["vacuum"] == "vac" and ro["beam"]


def test_trace_frames_are_written_off_the_run_thread(tmp_path):
    img = edges_image()
    with trace.run(tmp_path / "r2") as tr:
        ev = tr.emit("instrument", "acquire", image=img)
        img[:] = 0  # the caller may reuse its array: the saved frame is a copy
        tr.flush_frames()
        assert (tr.run_dir / ev["image"]).exists()
    from PIL import Image

    assert np.asarray(Image.open(tr.run_dir / ev["image"])).std() > 0
    assert not list((tr.run_dir / "frames").glob("*.part"))
