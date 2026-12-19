"""E21: the band and shell measurements on synthetic slow-BSE images whose answer is known (a carbide disk with
a dark ring at its edge, a disk with a dark core and a light shell), the offset direction, the arithmetic of
the 'with' and 'without' fractions, and the read-only model errors when the result files are present."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

pytest.importorskip("cv2")
pytest.importorskip("sklearn")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import e21_count_both_ways as E  # noqa: E402

N = 512


def radius(cy=N / 2, cx=N / 2, n=N):
    yy, xx = np.mgrid[:n, :n]
    return np.hypot(yy - cy, xx - cx)


def band_image(ring=(140, 162), noise=4.0, seed=0, carbide=100, matrix=200, band=20):
    """Carbide disk (radius 150) in matrix with a dark ring at its edge; returns (uint8 image, true label,
    ring mask)."""
    r = radius()
    img = np.where(r < 150, carbide, matrix).astype(float)
    ring_mask = np.zeros(r.shape, bool) if ring is None else (r >= ring[0]) & (r < ring[1])
    img[ring_mask] = band
    img += np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), r < 150, ring_mask


def test_edge_length_of_a_disk():
    lab = radius() < 150
    assert E.edge_length_px(lab) == pytest.approx(2 * math.pi * 150, rel=0.03)


def test_move_and_offset_direction():
    rng = np.random.default_rng(3)
    img_mask = np.zeros((256, 256), bool)
    for _ in range(12):
        cy, cx, rr = rng.uniform(30, 226), rng.uniform(30, 226), rng.uniform(6, 20)
        img_mask |= radius(cy, cx, 256) < rr
    img = np.where(img_mask, 60, 200).astype(np.uint8)
    d = (5, -7)
    label = E.move(img_mask, -d[0], -d[1])  # label(x + d) = image(x)
    dy, dx, peak, zero = E.edge_offset(label, img, w=192)
    assert (dy, dx) == d and peak > zero
    moved = E.move(label, dy, dx)
    inner = (slice(20, 236), slice(20, 236))
    assert np.array_equal(moved[inner], img_mask[inner])
    assert E.zero_shift_corr(moved, img, w=192) > E.zero_shift_corr(label, img, w=192)


def test_band_ring_is_recovered_and_split_by_the_label():
    img, lab, ring = band_image()
    b = E.detect_band(img, lab, o=0)
    true_px = ring.sum()
    assert b["measurable"] and b["resolved"]
    assert b["band_px"] == pytest.approx(true_px, rel=0.10)
    assert (b["band"] & ring).sum() >= 0.97 * true_px  # the whole ring is found
    n = lab.size
    assert b["band_in_pts"] == pytest.approx(100 * (ring & lab).sum() / n, rel=0.2)
    assert b["band_out_pts"] == pytest.approx(100 * (ring & ~lab).sum() / n, rel=0.15)
    official = 100 * lab.mean()
    w, wo, rng = E.band_fractions(official, b)
    assert w == pytest.approx(official + b["band_out_pts"]) and wo == pytest.approx(official - b["band_in_pts"])
    assert rng == pytest.approx(b["band_pts"]) and rng == pytest.approx(100 * true_px / n, rel=0.10)
    assert b["width_px"] == pytest.approx(22, rel=0.15)
    assert b["coverage"] > 0.95


def test_black_core_is_inside_the_band_and_drops_a_soft_flank():
    img, lab, ring = band_image()
    r = radius()
    soft = (r >= 162) & (r < 168)  # a soft grey flank outside the black ring, darker than both phases
    img = img.copy()
    img[soft] = 70
    b = E.detect_band(img, lab, o=0)
    assert b["core_pts"] <= b["band_pts"]
    assert b["band_px"] >= 0.95 * (ring | soft).sum()  # the whole band takes the flank too
    assert b["core_pts"] == pytest.approx(100 * ring.sum() / lab.size, rel=0.10)  # the core is the black ring


def test_no_band_gives_no_band():
    img, lab, _ = band_image(ring=None)
    b = E.detect_band(img, lab, o=0)
    assert b["measurable"] and not b["resolved"]
    assert b["band_pts"] < 0.05


def test_offset_label_is_handled_by_the_wider_window():
    img, lab, ring = band_image()
    shifted = E.move(lab, 0, -20)  # label disk 20 px to the right of the carbide
    wide = E.detect_band(img, shifted, o=20)
    narrow = E.detect_band(img, shifted, o=0)
    assert wide["band_px"] == pytest.approx(ring.sum(), rel=0.10)
    assert narrow["band_px"] < 0.97 * wide["band_px"]


def test_a_pore_at_the_edge_is_not_a_band():
    img, lab, _ = band_image(ring=None)
    pore = radius(N / 2, N / 2 + 150) < 40
    img = img.copy()
    img[pore] = 5
    b = E.detect_band(img, lab, o=0)
    assert b["band_px"] < 0.10 * pore.sum()


def shell_image(noise=4.0, texture_sd=10.0, seed=1, with_shell=True):
    """Overview-like: one carbide with a dark core (r < 110) and a light shell (110-150), one all-dark carbide,
    one tiny light island; matrix brightest. Correlated texture (sd 10) as real carbide grey levels have, so
    that the two tones have similar spreads, as in the real shell fields."""
    img = np.full((N, N), 200.0)
    lab = np.zeros((N, N), bool)
    r1 = radius(180, 180)
    lab |= r1 < 150
    img[r1 < 150] = 160 if with_shell else 80
    img[r1 < 110] = 80
    r2 = radius(400, 400)
    lab |= r2 < 60
    img[r2 < 60] = 80
    r3 = radius(60, 450)
    lab |= r3 < 3
    img[r3 < 3] = 160 if with_shell else 80
    shell = ((r1 >= 110) & (r1 < 150)) | (r3 < 3) if with_shell else np.zeros((N, N), bool)
    rng = np.random.default_rng(seed)
    texture = ndimage.gaussian_filter(rng.normal(0, 1, img.shape), 3)  # grain-like, correlated over a few px
    img += texture / texture.std() * texture_sd + rng.normal(0, noise, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), lab, shell


def test_shell_area_is_recovered():
    img, lab, shell = shell_image()
    s = E.shell_tones(img, lab, 0, 0)
    n = lab.size
    assert s["resolved"] and s["fit"]["sep"] > 5
    assert s["main"]["light_pts"] == pytest.approx(100 * shell.sum() / n, rel=0.05)
    # the tiny island is light and alone; the ring sits on a dark core
    assert s["main"]["alone_pts"] == pytest.approx(100 * (radius(60, 450) < 3).sum() / n, rel=0.01)
    assert s["main"]["on_core_pts"] == pytest.approx(100 * (shell & (radius(180, 180) < 150)).sum() / n, rel=0.05)
    # the all-dark carbide gets no light pixel
    assert not (s["light"] & (radius(400, 400) < 60)).any()
    # cuts at one third and two thirds bracket the main cut
    assert s["third"]["light_pts"] >= s["main"]["light_pts"] >= s["two_thirds"]["light_pts"]


def test_shell_with_offset_label_moved_back():
    img, lab, shell = shell_image()
    d = (4, -3)
    label = E.move(lab, -d[0], -d[1])  # the given label sits off the image by d
    s = E.shell_tones(img, label, *d)
    assert s["main"]["light_pts"] == pytest.approx(100 * shell.sum() / lab.size, rel=0.05)


def test_one_tone_carbide_is_not_resolved():
    img, lab, _ = shell_image(with_shell=False)
    s = E.shell_tones(img, lab, 0, 0)
    assert not s["resolved"]


def test_starter_errors_are_read_not_recomputed():
    if not E.ERRORS_CSV.exists() or not E.E16_TABLES.exists():
        pytest.skip("result files not present")
    err = E.starter_errors()
    assert set(E.FIELDS) <= set(err.index)
    assert E.check_errors_against_e16(err) >= 20
    assert err.loc["Q980_9h_AC_Overview_Nital", "fast_err_pp"] == pytest.approx(-4.69, abs=0.01)
