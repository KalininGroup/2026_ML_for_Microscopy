import numpy as np
import pytest

from find_it_measure_it.config import ChannelConfig, load_config
from find_it_measure_it.ingestion import EmptyChannelError, load, read_channel


def test_brass_quadrants_have_2246_nan(data):
    scene = load("brass", data)
    for q in ("bsd_ne", "bsd_nw", "bsd_se", "bsd_sw"):
        c = scene.channels[q]
        assert c.data.shape == (1000, 1000) and int((~c.mask).sum()) == 2246


def test_brass_pixel_in_um(data):
    scene = load("brass", data)
    assert scene.channels["se"].px_um == pytest.approx((0.0279, 0.0279), abs=1e-4)
    cube = scene.channels["eds_cube"]
    assert cube.data.shape[:2] == (90, 90) and cube.px_um == pytest.approx((0.444, 0.444), abs=2e-3)
    assert cube.energy_kev is not None and cube.energy_kev.shape == (cube.data.shape[2],)


def test_empty_raw_becomes_a_finding(data):
    scene = load("brass", data)
    empties = {a["file"] for a in scene.findings if a["kind"] == "empty file"}
    assert {"composition_raw.tif", "height_shape_from_shading_raw.tif"} <= empties
    assert not any(n.endswith("_raw") for n in scene.channels)


@pytest.mark.parametrize("sample", ["brass", "polymer", "wire"])
def test_no_nan_inside_the_mask(data, sample):
    for c in load(sample, data).channels.values():
        m = c.mask if c.data.ndim == 2 else c.mask[..., None]
        assert np.isfinite(np.where(m, c.data, 0.0)).all() and c.px_um[0] > 0 and c.px_um[1] > 0


def test_polymer_uses_the_cube(data):
    scene = load("polymer", data)
    assert scene.channels["eds_cube"].data.ndim == 3 and not any(n.startswith("element_map") for n in scene.channels)


def test_read_channel_rejects_all_nan(tmp_path):
    np.save(tmp_path / "x.npy", np.full((4, 4), np.nan))
    with pytest.raises(EmptyChannelError):
        read_channel(tmp_path, ChannelConfig(name="x", file="x.npy", px_um=(1.0, 1.0), unit="u", px_source="test"))


def test_read_channel_with_declared_sidecar(tmp_path):
    np.save(tmp_path / "cube.npy", np.arange(8.0).reshape(2, 2, 2))
    (tmp_path / "meta.json").write_text('{"realTime": 0.5}', encoding="utf-8")
    cfg = ChannelConfig(name="x", file="cube.npy", px_um=(1.0, 1.0), unit="u", px_source="test", sidecar="meta.json")
    assert read_channel(tmp_path, cfg).origin["sidecar"] == {"realTime": 0.5}
    with pytest.raises(FileNotFoundError):  # the declared one must exist
        read_channel(tmp_path, cfg.model_copy(update={"sidecar": "missing.json"}))


def test_brass_cube_carries_the_time_per_pixel(data):
    cfg = next(c for c in load_config("brass").channels if c.name == "eds_cube")
    s = read_channel(data, cfg).origin["sidecar"]
    assert np.array_equal(s["per_pixel_metadata"]["realTime"], np.full((90, 90), 0.5))
