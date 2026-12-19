"""The AFM as a sensor: the height in nm and the alignment of retrace to
trace (findings, section 3; correction of 16/12)."""

from dataclasses import replace

import numpy as np
import pytest
from scipy import ndimage as ndi

from find_it_measure_it.ingestion import load
from find_it_measure_it.core import Channel
from find_it_measure_it.sensors.afm import align_retrace, height_nm, retrace_shift


@pytest.mark.parametrize("d", [(0.0, 3.5), (-1.25, 2.4), (0.6, -4.15)])
def test_recovers_known_shift(d):
    rng = np.random.default_rng(0)
    base = ndi.gaussian_filter(rng.normal(size=(400, 400)), 3) + 0.3 * ndi.gaussian_filter(
        rng.normal(size=(400, 400)), 40
    )
    trace = base + 0.05 * rng.normal(size=base.shape)
    retrace = ndi.shift(base, -np.array(d), order=3, mode="nearest") + 0.05 * rng.normal(size=base.shape)
    # a hole with no data outside the mask, in both passes, like the pit or
    # the edge: it must not contaminate the estimate
    m = np.ones(base.shape, bool)
    m[300:340, 40:90] = False
    trace[~m], retrace[~m] = np.nan, np.nan
    # 0.2 px: on brass, the single estimate is up to 0.2 px from the best shift of each band and loses up to 0.005 of r
    assert retrace_shift(trace, retrace, m) == pytest.approx(d, abs=0.2)


@pytest.mark.slow
def test_brass_like_the_probes(data):
    """The displacement of case_relief.py and probe_final.py as redone on 16/12."""
    c = load("brass", data).channels
    t, r = c["afm_trace"], c["afm_retrace"]
    assert retrace_shift(t.data, r.data, t.mask & r.mask) == pytest.approx([-0.05, 3.55], abs=0.05)


def test_height_nm_from_channel_unit():
    c = Channel("h", np.array([[0.002, np.nan], [0.5, 1.0]]), np.ones((2, 2), bool), (0.05, 0.05), "µm", {})
    h = height_nm(c)
    assert h[0, 0] == pytest.approx(2.0) and h[1, 1] == pytest.approx(1000.0) and np.isnan(h[0, 1])
    assert height_nm(replace(c, unit="nm"))[1, 0] == 0.5
    with pytest.raises(KeyError):
        height_nm(replace(c, unit="a.u."))


def test_align_retrace_shifts_and_flags_the_edge():
    base = ndi.gaussian_filter(np.random.default_rng(0).normal(size=(200, 200)), 3)
    trace = Channel("t", base, np.ones(base.shape, bool), (0.05, 0.05), "µm", {})
    retrace = replace(trace, name="r", data=ndi.shift(base, (0, -3.0), order=3, mode="nearest"))
    aligned, d = align_retrace(trace, retrace)
    assert d == pytest.approx([0.0, 3.0], abs=0.2) and aligned.name == "r"
    assert not aligned.mask[:, :3].any() and aligned.mask[:, 5:].all()  # what entered through the edge is not data
    m = aligned.mask
    assert np.corrcoef(aligned.data[m], base[m])[0, 1] > 0.99
