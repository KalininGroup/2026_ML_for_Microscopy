"""Tests of check 7 (unlabelled cracks, T029) on a synthetic lamella with known answers.

    uv run --with pytest pytest tests/test_fibsem_cracks.py -q
"""

import numpy as np

from hack.features import fibsem_checks as C
from hack.features.fibsem import BACKGROUND, CRACK, GIS, LAMELLA, VACUUM
from hack.features.fibsem_features import features

PX = 26.0  # nm
CRACK_AT = (slice(140, 200), slice(200, 204))  # 60 x 4 px slit (100 nm wide) rising from the GIS edge
BAND_AT = (slice(150, 154), slice(100, 180))  # dark band along the rows: a milling step, not a crack


def _scene(noise: float = 0.02, seed: int = 0):
    """Vacuum window above and below, lamella with a GIS strip on its lower edge, bulk on both sides."""
    h, w = 300, 400
    label = np.full((h, w), BACKGROUND, np.uint8)
    label[:, 80:320] = VACUUM
    label[120:200, 80:320] = LAMELLA
    label[200:210, 80:320] = GIS
    image = np.full((h, w), 0.7, np.float32)
    image[label == VACUUM] = 0.05
    image[label == GIS] = 1.0
    lam = label == LAMELLA
    image[lam] = (0.7 + 0.2 * np.linspace(0, 1, w)[None, :] * np.ones((h, 1)))[lam]  # slow drift across the lamella
    image[BAND_AT] = 0.1
    image[CRACK_AT] = 0.08
    label[CRACK_AT] = CRACK
    image = image + np.random.default_rng(seed).normal(0, noise, image.shape).astype(np.float32)
    return image, label


def _check(image, label):
    return C.unlabelled_cracks(label, image, PX)


def test_right_label_has_no_missed_crack():
    image, label = _scene()
    r = _check(image, label)
    assert r.values["unlabelled_crack_share"] == 0.0
    assert r.values["labelled_crack_support"] > 0.8
    assert not r.map[BAND_AT].any()


def test_deleted_crack_is_missed():
    image, label = _scene()
    bad = label.copy()
    bad[CRACK_AT] = LAMELLA
    r = _check(image, bad)
    assert r.values["unlabelled_crack_share"] > 0.005  # most of the 240 px slit, over a zone of about 21 000 px
    assert r.map[CRACK_AT].mean() > 0.6
    assert np.isnan(r.values["labelled_crack_support"])


def test_crack_drawn_in_part_is_missed():
    image, label = _scene()
    bad = label.copy()
    bad[170:200, 200:204] = LAMELLA  # only the upper half of the slit is drawn
    r = _check(image, bad)
    assert r.values["unlabelled_crack_share"] > 0.002
    assert r.map[175:200, 200:204].mean() > 0.6
    thin = label.copy()
    thin[140:200, 203] = LAMELLA  # drawn 1 px thinner than the slit: an outline matter, not a missed crack
    assert _check(image, thin).values["unlabelled_crack_share"] == 0.0


def test_crack_as_vacuum_is_missed():
    image, label = _scene()
    bad = label.copy()
    bad[CRACK_AT] = VACUUM
    r = _check(image, bad)
    assert r.values["unlabelled_crack_share"] > 0.005
    assert r.map[CRACK_AT].mean() > 0.6


def test_stable_under_more_noise():
    image, label = _scene(noise=0.05, seed=1)
    r = _check(image, label)
    assert r.values["unlabelled_crack_share"] < 1e-3
    bad = label.copy()
    bad[CRACK_AT] = LAMELLA
    assert _check(image, bad).values["unlabelled_crack_share"] > 0.005


def test_transposed_label_gives_the_same_values():
    image, label = _scene()
    bad = label.copy()
    bad[CRACK_AT] = LAMELLA
    for lab in (label, bad):
        a = _check(image, lab).values
        b = _check(np.ascontiguousarray(image.T), np.ascontiguousarray(lab.T)).values
        assert np.isclose(a["unlabelled_crack_share"], b["unlabelled_crack_share"])


def test_feature_columns():
    image, label = _scene()
    bad = label.copy()
    bad[CRACK_AT] = LAMELLA
    good, worse = features(image, label, PX), features(image, bad, PX)
    assert good["unlabelled_crack_share"] == 0.0
    assert worse["unlabelled_crack_share"] < good["unlabelled_crack_share"]  # higher is better
    assert "labelled_crack_support" in good
