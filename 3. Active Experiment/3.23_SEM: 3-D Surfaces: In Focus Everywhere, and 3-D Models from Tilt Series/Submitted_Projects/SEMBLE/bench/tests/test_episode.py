"""The instrument proxy: logs calls, saves frames and thumbnails, refuses hidden state, restores the real object."""
import json

import pytest
from PIL import Image

from bench.episode import Episode, InstrumentProxy, TruthAccessError


def trace(run_dir):
    return [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]


def test_proxy_logs_and_saves_frames(fake_session, tmp_path):
    ep = Episode(fake_session, tmp_path / "run", tmp_path / "work", {"mag": 40000.0})
    real = fake_session.twin
    with ep.guarded() as scope:
        assert fake_session.twin is scope and isinstance(scope, InstrumentProxy)
        assert scope.Get("AP_MAG", 0) == (0, 40000.0)
        scope.Set("DP_IMAGE_STORE", "1024 * 768")
        assert scope.Grab(0, 0, 1024, 768, 0, str(tmp_path / "g.png")) == 0
        scope.MoveStage(0.065, 0.066, 0.042, 0.0, 0.0)
        assert scope.extra_s == 0.0          # attributes are forwarded (clock_s reads extra_s on the twin)
        ep.log("hello", x=1)
    assert fake_session.twin is real
    ep.close()
    ev = trace(tmp_path / "run")
    assert [e["name"] for e in ev] == ["Get", "Set", "Grab", "MoveStage", "hello"]
    assert [e["i"] for e in ev] == list(range(5))
    grab = ev[2]
    assert grab["kind"] == "frame" and grab["frame"] == "frames/000.png" and grab["thumb"] == "thumbs/000.jpg"
    assert grab["state"]["wd_mm"] == 5.0 and grab["state"]["stage_mm"][0] == 65.0
    assert grab["t_clock_s"] == 2.0
    assert ev[3]["state"]["stage_mm"][1] == 66.0
    assert ev[0]["state"] is None
    assert Image.open(tmp_path / "run" / "frames" / "000.png").size == (1024, 768)
    assert Image.open(tmp_path / "run" / "thumbs" / "000.jpg").size == (256, 192)
    meta = ep.recorder.meta("S2-a", 3, fake_session.clock_s)
    assert meta["kind"] == "focus_stack" and meta["image_size"] == [1024, 768]


@pytest.mark.parametrize("name", ["TwinTruth", "TwinLastTruth", "TwinProbe", "TwinColumn", "TwinSet",
                                  "TwinRandomize", "sem"])
def test_proxy_refuses_hidden_state(fake_session, tmp_path, name):
    ep = Episode(fake_session, tmp_path / "run", tmp_path / "work")
    with ep.guarded() as scope:
        with pytest.raises(TruthAccessError):
            getattr(scope, name)
        with pytest.raises(TruthAccessError):
            fake_session.truth()
    ep.close()
    assert trace(tmp_path / "run")[0]["result"] == "refused"


def test_real_object_restored_after_error(fake_session, tmp_path):
    ep = Episode(fake_session, tmp_path / "run", tmp_path / "work")
    real = fake_session.twin
    with pytest.raises(RuntimeError):
        with ep.guarded():
            raise RuntimeError("solver crashed")
    assert fake_session.twin is real
    ep.close()
