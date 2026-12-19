"""Reader smoke tests (require real NHF files from the official datasets; skipped if absent).

Run:  python -m pytest tests -q
Environment override: AFM_MINI_DATA=<datasets directory>
"""
from __future__ import annotations

import os
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from afm_nhf_io import (  # noqa: E402
    load_image,
    metadata_summary,
    official_reader_crosscheck,
    open_nma,
)

DATA = pathlib.Path(os.environ.get("AFM_MINI_DATA", r"G:\\michack-afm\\datasets"))
IMG = DATA / "1.12" / "Albert_A_1.nhf"
NMA_SMALL = DATA / "1.14" / "2026-10-13_11-47-28_WMNMA_WM0.8PTD_SBS-PS_SP0.06.nhf"

pytestmark = pytest.mark.skipif(not IMG.exists(), reason="official 1.12 sample not downloaded")


def test_image_reader_physical_units_and_both_directions():
    img = load_image(IMG)
    assert img.shape == (500, 500)
    assert img.units["Topography"] == "m"
    assert img.units["Deflection"] == "V"
    for d in ("forward", "backward"):
        a = getattr(img, d)["Topography"]
        assert a.shape == (500, 500)
        assert np.isfinite(a).all()
        # Raw absolute scanner Z is ~1.3 um; surface corrugation is much smaller than the absolute value
        assert 1e-7 < np.nanmean(a) < 1e-5
        assert np.ptp(a) < 5e-7
    # Forward and backward are related but not identical (different trace directions)
    corr = np.corrcoef(img.forward["Topography"].ravel(), img.backward["Topography"].ravel())[0, 1]
    assert corr > 0.5


def test_image_reader_agrees_with_official_nanosurf_reader():
    res = official_reader_crosscheck(IMG)
    assert res["channel"] == "Topography"
    assert res["unit"] == "m"
    assert res["agree"] and res["max_abs_diff"] == 0.0


def test_nma_reader_smoke_and_lazy_blocks():
    if not NMA_SMALL.exists():
        pytest.skip("official 1.14 smallest sample not downloaded")
    with open_nma(NMA_SMALL) as f:
        m = f.meta
        assert m.shape == (256, 256)
        assert m.samples == 166 and m.n_points == 65536
        assert set(m.scans) == {"Forward", "Backward"}
        assert m.sampling_rate_hz == pytest.approx(m.frequency_hz * m.samples)
        assert 0 < m.sensitivity_m_per_v < 1e-5
        assert 0 < m.spring_constant_n_per_m < 100
        c = f.curve(0, "Forward")
        assert c["force"].shape == (166,)
        assert np.isfinite(c["force"]).all() and np.isfinite(c["z"]).all()
        # WaveMode NMA force is interaction * sensitivity * spring constant
        expected = c["interaction"] * m.sensitivity_m_per_v * m.spring_constant_n_per_m
        assert np.allclose(c["force"], expected, rtol=0, atol=1e-30)
        # Force magnitude is in the nN range, z modulation in tens of nm
        assert 1e-11 < np.max(np.abs(c["force"])) < 1e-7
        assert 1e-9 < np.ptp(c["z"]) < 1e-6
        blk = f.block(1000, 1004, "Backward")
        assert blk["force"].shape == (4, 166)
        # same global z wave for all curves, but per-pixel force differs
        assert np.allclose(blk["z"][0], blk["z"][1])
        assert not np.array_equal(blk["force"][0], blk["force"][1])


def test_metadata_summary_is_hdf5_container_for_official_files():
    s = metadata_summary(IMG)
    assert s["hdf5_signature"] is True
    assert s["nsf_file_version"][0] == 2
    assert s["measurements"][0]["group_type"] == "image_line_based"
    chans = [c["name"] for seg in s["measurements"][0]["segments"] for c in seg["channels"]]
    assert "Topography" in chans and "Deflection" in chans

