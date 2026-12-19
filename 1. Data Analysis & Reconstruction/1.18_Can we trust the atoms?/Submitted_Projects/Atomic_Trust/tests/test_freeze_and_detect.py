import numpy as np
import pytest

from trust118 import config, detect, freeze, tuning


def test_freeze_detects_any_change(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUT", tmp_path / "out")
    monkeypatch.setattr(config, "MODELS", tmp_path / "models")
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(tuning, "_TUNED", None)
    config.MODELS.mkdir(parents=True)
    (config.MODELS / "net.pt").write_bytes(b"weights")
    with pytest.raises(RuntimeError):
        freeze.check()  # no freeze yet
    freeze.write({"method": "bm3d", "detector": "v1"})
    assert freeze.check()["choice"]["method"] == "bm3d"
    (config.MODELS / "net.pt").write_bytes(b"retrained")
    with pytest.raises(RuntimeError):
        freeze.check()


def test_v2_resolves_columns_closer_than_v1_window():
    yy, xx = np.mgrid[:64, :64]
    pts = [(20.0, 32.0), (24.5, 32.0), (40.0, 20.0)]  # two columns 4.5 px apart
    img = sum(np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.0 ** 2)) for x, y in pts)
    d = detect.v2(img, a=4.5)
    xy = d["xy"][detect.v2_keep(d["score"], d["height"])]
    assert len(xy) == 3
    assert len(detect.v1(img)["xy"]) == 2  # 9x9 window merges the close pair
