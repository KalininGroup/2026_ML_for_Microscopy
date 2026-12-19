"""Unit tests on small procedural images (no challenge data needed)."""

import numpy as np
import pytest

from trustatoms.evidence import raw_evidence
from trustatoms.finder import FinderParams, find_columns
from trustatoms.scale import dominant_period, to_original
from trustatoms.trust import merge_sets


def lattice(shape=(128, 128), a=11.0, s=2.2, amp=50.0, bg=2.0, seed=0, offset=(8.0, 8.0)):
    rng = np.random.default_rng(seed)
    h, w = shape
    xy = np.array([(x, y) for y in np.arange(offset[1], h - 4, a) for x in np.arange(offset[0], w - 4, a)])
    xy = xy + rng.uniform(-0.4, 0.4, xy.shape)
    yy, xx = np.mgrid[:h, :w]
    clean = bg + sum(amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s**2)) for x, y in xy)
    return rng.poisson(clean).astype(float), xy, clean


def match_rate(pred, ref, tol=2.0):
    d = np.hypot(*(pred[:, None, :] - ref[None, :, :]).transpose(2, 0, 1))
    return np.mean(d.min(0) < tol), np.mean(d.min(1) < tol)


def test_finder_recovers_lattice():
    img, xy, _ = lattice()
    out = find_columns(img, FinderParams())
    recall, precision = match_rate(out["xy"], xy)
    assert recall > 0.97 and precision > 0.97
    assert 9.0 < out["spacing"] < 13.0


def test_finder_constant_image_has_no_columns():
    out = find_columns(np.full((64, 64), 3.0), FinderParams())
    assert len(out["xy"]) == 0


def test_glrt_rejects_invented_column_between_real_ones():
    img, xy, _ = lattice(amp=30.0)
    # an invented column halfway between two real neighbours
    fake = (xy[10] + xy[11]) / 2
    ev = raw_evidence(img, np.vstack([xy, fake]))
    z_true, z_fake = ev["z"][:-1], ev["z"][-1]
    assert np.median(z_true) > 10
    assert z_fake < 3
    assert 1.6 < ev["width"] < 3.0


def test_crlb_tracks_empirical_scatter():
    # repeated noise realisations of one scene: CRLB should be within ~2x of the true std
    _, xy, clean = lattice(amp=20.0)
    rng = np.random.default_rng(1)
    errs, bounds = [], []
    for k in range(6):
        img = rng.poisson(clean).astype(float)
        out = find_columns(img, FinderParams())
        ev = raw_evidence(img, out["xy"])
        d = np.hypot(*(out["xy"][:, None, :] - xy[None]).transpose(2, 0, 1))
        j = d.argmin(1)
        ok = d.min(1) < 2
        errs.append((out["xy"][ok] - xy[j[ok]]).ravel())
        bounds.append(ev["crlb"][ok])
    rms_axis = np.sqrt(np.mean(np.concatenate(errs) ** 2))
    crlb = np.nanmedian(np.concatenate(bounds))
    assert 0.5 * crlb < rms_axis < 4 * crlb


def test_merge_sets_one_point_per_source():
    a = np.array([[10.0, 10.0], [30.0, 30.0]])
    b = np.array([[10.5, 10.2], [50.0, 50.0]])
    xy, member, index = merge_sets([a, b], 2.0)
    assert len(xy) == 3
    assert member.sum() == 4
    assert (index[member] >= 0).all()


@pytest.mark.parametrize("a", [8.0, 14.0, 24.0])
def test_dominant_period(a):
    img, _, _ = lattice(shape=(256, 256), a=a, s=a / 5, offset=(a / 2, a / 2))
    assert abs(dominant_period(img) - a) / a < 0.15


def test_to_original_inverts_resampling_convention():
    z = 0.5
    xy_small = np.array([[4.75, 9.75]])
    assert np.allclose(to_original(xy_small, z, (100, 100)), [[10.0, 20.0]])
