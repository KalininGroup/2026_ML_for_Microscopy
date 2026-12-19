"""Known-answer tests for the diffraction extractors (synthetic SAED patterns with exact spot positions)."""

import math

import numpy as np
import pytest

from mic3 import physics as P
from mic3.audit import expr as E
from mic3.audit import measures_diffraction as D


def synth_pattern(n=256, kpp=0.00685, a=4.078, zone="001", center=(128.3, 127.6), sigma=0.9,
                  intens=None, bg=1.0, ellip=0.0):
    """Gaussian spots of an fcc [001] / [011] zone at exact sub-pixel positions plus a direct beam."""
    yy, xx = np.indices((n, n), dtype=float)
    img = np.full((n, n), bg)
    cy, cx = center
    img += 1e6 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2))
    if zone == "001":
        u, v = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        hkls = [(h, k, 0) for h in range(-6, 7) for k in range(-6, 7) if (h % 2 == 0 and k % 2 == 0) and (h or k)]
    else:  # [011]: in-plane axes [100] and [0 1 -1]/sqrt2
        u, v = np.array([1.0, 0, 0]), np.array([0, 1.0, -1.0]) / math.sqrt(2)
        hkls = [(h, k, -k) for h in range(-5, 6) for k in range(-5, 6)
                if (h or k) and len({h % 2, k % 2, (-k) % 2}) == 1]
    for hkl in hkls:
        g = np.array(hkl, float) / a
        gx, gy = g @ u, g @ v
        gm = math.hypot(gx, gy)
        if gm > 0.8:
            continue
        I = (intens or {}).get(tuple(sorted(map(abs, hkl))), 1e4)
        x = cx + gx / kpp * (1 + ellip)
        y = cy + gy / kpp
        img += I * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma**2))
    return img


def test_family_g_subpixel_fcc001():
    img = synth_pattern()
    for hkl in [(2, 0, 0), (2, 2, 0)]:
        spots, c = D.family_spots(img, 0.00685, D.cubic_g(4.078, *hkl))
        g, err, n = D.family_g(spots)
        assert n == 4
        assert g == pytest.approx(D.cubic_g(4.078, *hkl), rel=1e-3)


def test_family_g_fcc011():
    img = synth_pattern(zone="011")
    spots, c = D.family_spots(img, 0.00685, D.cubic_g(4.078, 1, 1, 1))
    g, err, n = D.family_g(spots)
    assert n == 4 and g == pytest.approx(math.sqrt(3) / 4.078, rel=1e-3)


def test_family_intensity_and_ratio():
    img = synth_pattern(intens={(0, 0, 2): 2e4, (0, 2, 2): 5e3})
    s200, _ = D.family_spots(img, 0.00685, 2 / 4.078)
    s220, _ = D.family_spots(img, 0.00685, math.sqrt(8) / 4.078)
    r = D.family_intensity(s220, 4) / D.family_intensity(s200, 4)
    assert r == pytest.approx(0.25, rel=0.02)  # same spot shape -> disk fractions cancel


def test_friedel_asymmetry_zero_and_detected():
    img = synth_pattern()
    spots, _ = D.family_spots(img, 0.00685, 2 / 4.078)
    asy = D.friedel_asymmetry_family(spots, 3 * 0.00685)
    assert len(asy) == 2 and max(map(abs, asy)) < 2e-3  # sub-pixel offset bias of the integer-pixel disk
    # break symmetry: brighten +g200 along x by 50 %
    yy, xx = np.indices(img.shape, dtype=float)
    x = 127.6 + (2 / 4.078) / 0.00685
    img2 = img + 0.5e4 * np.exp(-((yy - 128.3) ** 2 + (xx - x) ** 2) / (2 * 0.9**2))
    spots, _ = D.family_spots(img2, 0.00685, 2 / 4.078)
    asy = D.friedel_asymmetry_family(spots, 3 * 0.00685)
    assert max(map(abs, asy)) == pytest.approx(0.5 / 2.5, rel=0.05)


def test_ellipticity_visible_in_family_radii():
    img = synth_pattern(ellip=0.05)
    spots, _ = D.family_spots(img, 0.00685, 2 / 4.078, rel_win=0.1)
    ks = sorted(s["k"] for s in spots)
    assert ks[-1] / ks[0] == pytest.approx(1.05, rel=2e-3)


def test_theory_helpers():
    assert D.cubic_g(5.431, 2, 2, 0) == pytest.approx(math.sqrt(8) / 5.431)
    assert D.hex_g(2.46, 1, 0) == pytest.approx(0.46943, rel=1e-4)
    dB = D.dw_delta_B(77, 293.1, 165, 196.97)
    assert dB == pytest.approx(P.debye_waller_B(77, 165, 196.97) - P.debye_waller_B(293.1, 165, 196.97))
    assert dB < 0
    assert "cubic_g" in E.FUNCTIONS and E.safe_eval("cubic_g(4.078, 2, 0, 0)", {}) == pytest.approx(2 / 4.078)


def test_allowed_g_values_extinctions():
    fcc = D.allowed_g_values(4.078, "fcc", 0.75)
    assert any(abs(g - 2 / 4.078) < 1e-9 for g in fcc) and not any(abs(g - 1 / 4.078) < 1e-9 for g in fcc)
    dia = D.allowed_g_values(5.431, "diamond", 0.8)
    assert not any(abs(g - 2 / 5.431) < 1e-9 for g in dia)  # Si 200 forbidden
    assert any(abs(g - 4 / 5.431) < 1e-9 for g in dia)  # Si 400 allowed
    assert any(abs(g - math.sqrt(8) / 5.431) < 1e-9 for g in dia)
    hexg = D.allowed_g_values(2.46, "hex2d", 0.9)
    assert hexg[0] == pytest.approx(D.hex_g(2.46, 1, 0)) and hexg[1] == pytest.approx(D.hex_g(2.46, 1, 1))


def test_lattice_scale_and_inner_family_known_answer():
    kpp = 0.00685
    for scale in (1.0, 1.01):
        img = synth_pattern(kpp=kpp / scale, zone="011")  # spots appear `scale` x further out
        spots, c = D.all_spots(img, kpp, 0.1, kpp * 124, n_max=12)
        r, err, per = D.lattice_scale_ratio(spots, D.allowed_g_values(4.078, "fcc", 1.2))
        assert r == pytest.approx(scale, abs=1.5e-3)
        g, n = D.inner_family_g(spots)
        assert g == pytest.approx(scale * math.sqrt(3) / 4.078, rel=1.5e-3) and n == 4


def test_debye_copy_matches_physics():
    assert D._debye_B(105.7, 165, 196.97) == pytest.approx(P.debye_waller_B(105.7, 165, 196.97), rel=1e-12)
