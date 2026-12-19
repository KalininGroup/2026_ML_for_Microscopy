"""Configuration per sample: the cited channels exist, and each frame declares an acquisition on a single grid."""

import pytest

from find_it_measure_it.config import load_config
from find_it_measure_it.ingestion import read_channel

SAMPLES = ["brass", "polymer", "wire"]


@pytest.mark.parametrize("sample", SAMPLES)
def test_cited_channels_exist_and_each_is_in_one_acquisition(sample):
    cfg = load_config(sample)
    px = {c.name: c.px_um for c in cfg.channels}
    e, c = cfg.state, cfg.contrast
    cited = {n for p in cfg.bridges for n in (p[0], p[1], p[3]) if n} | {n for q in cfg.frames for n in q}
    cited |= {e.grid, *filter(None, e.probe_height), *e.mechanics.values(), *filter(None, [e.check])}
    cited |= {c.grid, c.height, *c.responses, *cfg.features.pits, cfg.features.scratches}
    assert cited <= px.keys(), cited - px.keys()
    all_names = [n for q in cfg.frames for n in q]
    assert len(all_names) == len(set(all_names))
    assert all(px[n] == px[q[0]] for q in cfg.frames for n in q)


@pytest.mark.parametrize("sample", SAMPLES)
def test_each_frame_has_the_grid_shape(data, sample):
    channels = {c.name: c for c in load_config(sample).channels}
    for q in load_config(sample).frames:
        shapes = {n: read_channel(data, channels[n]).data.shape for n in q}
        assert len(set(shapes.values())) == 1, shapes
