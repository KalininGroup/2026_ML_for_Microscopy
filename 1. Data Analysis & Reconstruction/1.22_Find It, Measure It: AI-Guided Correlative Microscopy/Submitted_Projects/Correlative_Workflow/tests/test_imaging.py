"""
On the brass crop, with fixed seeds, each function in imaging.py gives the same result as the one in probe_rigor.py.
"""

import importlib
import sys

import numpy as np
import pytest

from find_it_measure_it.imaging import place, masked_ncc, band_pass, pearson, peaks, peak_z
from find_it_measure_it.ingestion import load


@pytest.fixture
def original(data, monkeypatch):
    # The probe reads the folder and section from the command line when imported;
    # a section that does not exist does nothing.
    monkeypatch.setattr(sys, "argv", ["probe_rigor.py", str(data), "none"])
    return importlib.import_module("probe_rigor")


@pytest.fixture(scope="module")
def crop(data):
    c = load("brass", data)
    rng = np.random.default_rng(0)
    fixed, moving = c.channels["saved_height"].data[200:456, 300:556], c.channels["afm_trace"].data[150:278, 150:278]
    fixed_mask, moving_mask = rng.random(fixed.shape) > 0.1, rng.random(moving.shape) > 0.1
    return fixed, moving, fixed_mask, moving_mask


def test_ncc_and_peaks_like_the_original(original, crop):
    fixed, moving, fixed_mask, moving_mask = crop
    r0, y0, x0 = original.masked_ncc(fixed, moving, fixed_mask, moving_mask, 0.5)
    r = masked_ncc(fixed, moving, fixed_mask, moving_mask, 0.5)
    np.testing.assert_array_equal(r, r0)
    assert (y0, x0) == (-(moving.shape[0] - 1), -(moving.shape[1] - 1))
    pk0, z0 = original.peaks(r0, y0, x0, radius=12)
    pk = peaks(r, y0, x0, radius=12, n=2)
    assert [(y, x, v) for v, y, x in pk0] == pk and peak_z(r, pk[0][2]) == z0


def test_band_pass_and_pearson_like_the_original(original, crop):
    fixed, _, fixed_mask, _ = crop
    a = np.nan_to_num(fixed)
    np.testing.assert_array_equal(band_pass(a, fixed_mask, 1.5, 12), original.bandpass(a, fixed_mask, 1.5, 12))
    u, v = band_pass(a, fixed_mask, 1, 4), band_pass(a, fixed_mask, 4, 12)
    assert pearson(u, v, fixed_mask) == original.pearson(u, v, fixed_mask)


@pytest.mark.parametrize("rotation", [0.0, -1.0])
def test_place_like_the_original(original, crop, rotation):
    _, moving, _, _ = crop
    np.testing.assert_array_equal(
        place(moving, rotation, 1.73, 1.72, 40, -15, (300, 280)),
        original.place(moving, rotation, 1.73, 1.72, 40, -15, (300, 280)),
    )
