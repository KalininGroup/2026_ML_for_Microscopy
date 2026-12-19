"""comb.comb_frame on the edge shape of live frames (steep outer jump, bright rim, plateau; floors that differ
between the narrow and the wide gap; a dark halo beside the edge), with the horizontal structure that broke it live
(the comb's backbone bar and scan streaks), and on three crops of recorded live frames in tests/data/."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from microscopy.measure import comb, opm

DATA = Path(__file__).parent / "data"
RNG = np.random.default_rng(7)

# px, about the scored um-mems-gap comb at 60 nm/px
W, G_NARROW, G_WIDE, RIM = 45.3, 25.7, 141.2, 2.0  # RIM: decay length of the bright band, 0.12 um at 60 nm/px
TILT_DEG = 4.0


def live_like_profile(x: np.ndarray, x0: float = 40.3) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Brightness across the fingers (no blur) and the drawn finger edges (the gap-facing side of each rim).

    Shape from the live profiles (sandbox seed 1 frame 16, scored gap frame 76): wide-gap floor ~21k counts with a
    dark halo next to the edge, narrow-gap floor ~16k, a steep jump to a ~38k rim that settles to the ~28k plateau."""
    v = np.full_like(x, 21000.0)  # wide-gap floor
    fingers, pos, k = [], x0, 0
    while pos + W < x[-1]:
        fingers.append((pos, pos + W))
        pos += W + (G_NARROW if k % 2 == 0 else G_WIDE)
        k += 1
    for i, (a, b) in enumerate(fingers):
        if i % 2 == 0 and i + 1 < len(fingers):  # narrow gap after even fingers: a darker floor
            v[(x >= b) & (x < fingers[i + 1][0])] = 16000.0
        halo = (x < a) & (x > a - 4)  # dark halo on the wide-gap side, deepest at the edge (frame 76: ~4 px)
        v[halo] = np.minimum(v[halo], 15000.0 + 1500.0 * (a - x[halo]))
        v[(x >= a) & (x < b)] = 28500.0
        inside = (x >= a) & (x < b)  # steep jump into the bright band, which then settles at the finger's level
        v[inside] += 12000.0 * np.exp(-np.minimum(x[inside] - a, b - x[inside]) / RIM)
    return v, fingers


def live_like_frame(tilt_deg: float = TILT_DEG, blur: float = 1.5) -> tuple[np.ndarray, list[tuple[float, float]]]:
    h, w, over = 768, 1024, 8
    xf = (np.arange(w * over) + 0.5) / over
    prof, fingers = live_like_profile(xf)
    t = math.tan(math.radians(tilt_deg))
    img = np.empty((h, w))
    for r in range(h):  # lines where x - (r - r0) tan(tilt) is constant: sheared_profile's +tilt
        img[r] = np.interp(np.arange(w) + 0.5 - (r - (h - 1) / 2) * t, xf, prof)
    img = ndimage.gaussian_filter(img, blur)
    # backbone bar above the fingers: much brighter than they are, its glow fading over ~100 rows (live frame 17:
    # row means 45k counts in the bar, 19-23k below it), at right angles to the fingers
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    across = yy + (xx - w / 2) * t  # distance along the fingers, constant along the bar
    glow = np.clip((450.0 - across) / 110.0, 0.0, 1.0)
    img = np.where(across < 450.0, 20000.0 + 25000.0 * glow, img)
    img[:450] += 2500.0 * ndimage.gaussian_filter(RNG.standard_normal((450, w)), 2.0)
    img += RNG.normal(0, 1500, img.shape)
    rows = RNG.choice(h, 40, replace=False)
    img[rows] += RNG.uniform(3000, 9000, (40, 1))  # horizontal scan streaks
    return img, fingers


@pytest.fixture(scope="module")
def frame():
    return live_like_frame()


def test_finger_angle_has_the_sign_sheared_profile_straightens():
    h, w = 768, 1024
    y, x = np.mgrid[0:h, 0:w].astype(float)
    a = (np.mod(x - (y - 383.5) * math.tan(math.radians(4.0)), 60.0) < 25.0) * 1000.0
    phi, _ = comb.finger_angle(a)
    assert abs(math.degrees(phi) - 4.0) < 1.5
    assert abs(math.degrees(opm.line_angle(a, 6, 600)[0]) + 4.0) < 1.5  # opm's angle has the other sign


def test_finger_angle_looks_only_near_vertical(frame):
    """Live, opm.line_angle read -86 deg on the scored gap run's frames 16/17 (backbone bar edges) and the old
    comb_frame then took its profile along the fingers. finger_angle only looks within CONE_DEG of vertical."""
    img, _ = frame
    phi0, _ = comb.finger_angle(img)
    assert abs(math.degrees(phi0)) < comb.CONE_DEG
    assert abs(math.degrees(comb.finger_angle(np.ascontiguousarray(img.T))[0])) < comb.CONE_DEG


def _truth(fingers):
    w = np.median([b - a for a, b in fingers])
    gaps = [fingers[i + 1][0] - fingers[i][1] for i in range(len(fingers) - 1)]
    return w * math.cos(math.radians(TILT_DEG)), min(gaps) * math.cos(math.radians(TILT_DEG))


def test_comb_frame_reads_live_edge_shape(frame):
    img, fingers = frame
    w_true, g_true = _truth(fingers)
    out = comb.comb_frame(img, 6e-8, "gap")
    assert out["ok"] and out["method"] == "rim-box" and not out.get("transposed")
    assert abs(out["phi_deg"] - TILT_DEG) < 0.2
    assert abs(out["width_px"] / w_true - 1) < 0.02  # um-mems-width tolerance
    assert abs(out["gap_px"] / g_true - 1) < 0.03  # um-mems-gap tolerance
    assert abs(out["closure"] - 1) < comb.CLOSURE_TOL


def test_comb_frame_turns_lying_fingers(frame):
    img, _ = frame
    up = comb.comb_frame(img, 6e-8, "gap")
    lying = comb.comb_frame(np.ascontiguousarray(img.T), 6e-8, "gap")  # srot 0 on the live comb
    assert lying["ok"] and lying["transposed"]
    assert abs(lying["gap_px"] / up["gap_px"] - 1) < 0.01


def test_comb_frame_refuses_frames_without_a_comb():
    noise = 20000 + RNG.normal(0, 1500, (768, 1024))
    noise[RNG.choice(768, 40, replace=False)] += 6000
    assert not comb.comb_frame(noise, 6e-8, "gap")["ok"]
    img, _ = live_like_frame()
    assert not comb.comb_frame(img[:, 380:700], 6e-8, "gap")["ok"]  # two fingers: no interior finger pair


def test_self_check_names_absurd_readings():
    tiny = {"width_px": 0.4, "gap_px": 0.26, "gap_wide_px": 0.5}  # the scored run's reading, px
    assert len(comb._check(tiny, 309.0, 1.0)) == 3
    ok = {"width_px": 45.0, "gap_px": 26.0, "gap_wide_px": 141.0}
    assert comb._check(ok, 257.0, 1.0) == []
    assert comb._check(ok, 290.0, 1.0)  # parts do not add up to the period
    assert comb._check(ok, 257.0, 0.3)  # fit a third of its run: latched on a rim


def _crop(name: str) -> np.ndarray:
    return np.asarray(Image.open(DATA / name), dtype=np.float64)


def test_scored_gap_frame_reads_the_accepted_answer():
    """Scored um-mems-gap, frame 76 (rows 60-188, 8-bit): the server accepted 1.5416 um (3 % tolerance) from it."""
    px = 0.127 / 2500 / 1024
    out = comb.comb_frame(_crop("mems_gap_scored_f76_rows60-188.png"), px, "gap")
    assert out["ok"] and out["method"] == "rim-box"
    assert abs(out["gap_px"] * px / 1.5416e-6 - 1) < 0.015
    assert abs(out["width_px"] * px / 2.70e-6 - 1) < 0.01  # 2.70 um on all sharp frames of that run
    assert comb.methods_diff(out, "gap") < 0.005 and comb.methods_diff(out, "width") < 0.005


def test_blurred_sandbox_frame_is_flagged_by_the_two_readings():
    """Sandbox seed 1, frame 17 (68 nm/px, blur 2.7 px; rows 100-196): truth 3.319 / 1.675 um from zoomed views.
    Rim-box stays near the truth, jumps does not, and their difference is what makes solve_comb retune."""
    px = 0.127 / 1818.341 / 1024
    out = comb.comb_frame(_crop("mems_sandbox_seed1_f17_rows100-196.png"), px, "gap")
    assert out["ok"] and out["method"] == "rim-box"
    assert abs(out["width_px"] * px / 3.319e-6 - 1) < 0.02
    assert abs(out["gap_px"] * px / 1.675e-6 - 1) < 0.03
    assert comb.methods_diff(out, "gap") > 0.015 and comb.methods_diff(out, "width") > 0.01


def test_darkened_fingers_are_refused():
    """Old-main sandbox frame 31: after many scans the fingers went darker than the gaps; only the rims stand out."""
    out = comb.comb_frame(_crop("mems_sandbox_seed1_darkened_rows100-164.png"), 0.127 / 4233.33 / 512, "gap")
    assert not out["ok"]
