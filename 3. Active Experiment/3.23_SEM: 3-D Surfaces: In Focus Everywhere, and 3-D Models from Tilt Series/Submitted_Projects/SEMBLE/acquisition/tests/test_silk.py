from types import SimpleNamespace
import numpy as np
import pytest
from acquisition import silk


@pytest.mark.parametrize("count,step", [(5,15),(7,10),(13,5),(11,6),(16,4),(21,3)])
def test_plan(count,step):
    wds = silk.silk_wds_mm(.0058,count)
    assert len(wds) == count
    assert np.allclose(wds[[0,-1]], [5.74,5.8])
    assert np.allclose(np.diff(wds)*1000, step)


class Twin:
    def __init__(self):
        self.values = dict(AP_ACTUALKV=5000, AP_APERTURESIZE=7e-6, DP_DETECTOR_TYPE="InLens")
        self.calls = []

    def GetStagePosition(self):
        return 0,.105,.065,.0415,0,0,0

    def Get(self,key,_):
        return 0, self.values[key]

    def Set(self,key,value):
        self.calls.append(key)
        self.values[key] = value
        if key == "DP_APERTURE":
            self.values["AP_APERTURESIZE"] = 20e-6
        if key == "AP_WD":
            self.values.update(AP_MAG=8641, AP_PIXEL_SIZE=56.7e-9)
        if key == "AP_MAG":
            self.values["AP_PIXEL_SIZE"] = 24.497e-9
        return 0,value


@pytest.mark.parametrize("detector", ["InLens", "SE2"])
def test_reset_including_scored_frame(monkeypatch, detector):
    from reconstruction import s2
    twin = Twin()
    twin.values["DP_DETECTOR_TYPE"] = detector
    s = SimpleNamespace(twin=twin, task="S2-d",seed=3,clock_s=0)
    sem = SimpleNamespace(grab=lambda t: np.zeros((1536,2048),np.uint8))
    monkeypatch.setattr(silk.stacks, "_mlm3", lambda: (sem, {"S2-d":dict(mag=20000,eht_kv=5)}))
    monkeypatch.setattr(silk.stacks, "setup_s2", lambda s,petar,detector: .0058)
    monkeypatch.setattr(s2,"reconstruct", lambda *a: {"focus_wd_mm":np.array([5.77])})
    _,meta,_,log = silk.run(s,3,detector=detector)
    assert meta["frames"][0]["stage_mm"] == [105,65,41.5]
    assert meta["detector"] == detector
    with pytest.raises(RuntimeError, match="Expected"):
        silk.grab(s,5.77, "SE2" if detector == "InLens" else "InLens")
    assert len(meta["frames"]) == 3
    assert twin.calls[:9] == ["DP_APERTURE"] + ["AP_WD","AP_MAG"]*4
    assert log["final"]["before"] == 8641
    assert log["final"]["mag"] == 20000
    assert meta["pixel_nm"] == pytest.approx(24.497)
    def bad(t):
        t.values["AP_PIXEL_SIZE"] = 56.7e-9
    sem.grab = bad
    with pytest.raises(RuntimeError, match="AP_PIXEL_SIZE"):
        silk.grab(s,5.77,detector)


def test_failed_write():
    with pytest.raises(RuntimeError, match="AP_MAG"):
        silk.write(SimpleNamespace(Set=lambda *a: (4,0)), "AP_MAG", 20000)
