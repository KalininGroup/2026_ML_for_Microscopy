"""Offline tests for hunt_track_short.py (no server, no key).

    python tests/test_track_short.py          unit tests + fake end-to-end runs (seeds 1 2 3, or the digits given)
    python tests/test_track_short.py quick    unit tests only

Synthetic M3 frames use the LIVE geometry measured on the user's 642x BSE screenshot (tests/data/
live_track_short_particle_642x.png, copy of hunt_runs/track_short/particle_spotted_on_wire_from_eyes.png): horizontal
wires, pitch ~1.0 um, wires ~0.5 um, gaps ~0.5 um; a compact particle ~1-1.6 um across, brighter than the metal in
BSE. Scan pixel 90 nm (hunt_track_short.SCAN_PIXEL); final zoom ~47 nm (particle ~32 px). Levels, noise (0.15-0.5 x
the wire-gap contrast), Gaussian blur, 1-row scan streaks, small residual rotation; distractors: dust touching one
wire, dust on a wire, dust floating in a gap, scratches across the wires (bright or dark), a bright strip along a gap.
The fake microscope (tests/fake_specimen.py, pitch 3.2 um, particle 2.2-3 um) is covered by the coarse-geometry
tests and the end-to-end runs. test_live_screenshot_dot runs the detector on the real screenshot crop.
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import asic_nav as AN                                      # noqa: E402
import hunt_common as HC                                   # noqa: E402
import hunt_track_short as TS                              # noqa: E402

SCRATCH = os.path.join(HERE, '_scratch_short')
H, W = 768, 1024


def _blur(a, s):
    if s <= 0:
        return a
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.rfftfreq(a.shape[1])[None, :]
    return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * math.pi ** 2 * s * s * (fx * fx + fy * fy)), s=a.shape)


def _seg_dist(X, Y, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    t = np.clip(((X - ax) * dx + (Y - ay) * dy) / (dx * dx + dy * dy + 1e-30), 0, 1)
    return np.hypot(X - ax - t * dx, Y - ay - t * dy)


def synth(seed=0, pixel=0.09e-6, pitch=1.0e-6, width=0.5e-6, orient='h', angle=0.004, noise=0.25, blur_px=1.0,
          bridge=True, bridge_d=None, bridge_off=0.0, bridge_level=2.0, dust_one=0, dust_on=0, dust_float=0,
          scratch=0, scratch_level=1.0, strip=0, streaks=60, band=None):
    """Synthetic frame (uint16) + truth dict. Coordinates in metres with the image centre at 0; x right, y down.
    ``band``: (lo, hi) image columns (orient 'h') occupied by the wires (rest = dielectric), default whole frame."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    X = (xx - (W - 1) / 2) * pixel
    Y = (yy - (H - 1) / 2) * pixel
    if orient == 'v':                        # wires vertical: swap the roles (across = x)
        X, Y = Y, X
    ca, sa = math.cos(angle), math.sin(angle)
    U = ca * X + sa * Y                      # along the wires
    V = -sa * X + ca * Y                     # across
    off = rng.uniform(0, pitch)
    d = np.abs(np.mod(V - off, pitch) - pitch / 2)          # distance from a wire centre line
    metal = np.clip((width / 2 - d) / pixel + 0.5, 0, 1)
    img = 0.25 + 0.5 * metal                                 # gap 0.25, metal 0.75 -> contrast 0.5
    con = 0.5
    truth = dict(pixel=pixel, orient=orient, bridge=None)
    gap_centres = None

    def disk(xc, yc, r, val):
        nonlocal img
        cov = np.clip((r - np.hypot(U - xc, V - yc)) / pixel + 0.5, 0, 1)
        img = img * (1 - cov) + val * cov

    def gap_v(k):                       # across coordinate of the centre of gap k
        return off + k * pitch

    def wire_v(k):
        return off + pitch / 2 + k * pitch
    lim_u = 0.35 * W * pixel
    lim_k = int(0.30 * H * pixel / pitch)
    used = []

    def pick_u():
        for _ in range(100):
            u = rng.uniform(-lim_u, lim_u)
            if all(abs(u - q) > 6e-6 for q in used):
                used.append(u)
                return u
        return rng.uniform(-lim_u, lim_u)
    gap_w = pitch - width
    if bridge:
        D = bridge_d or max(rng.uniform(0.9e-6, 1.6e-6), 1.4 * gap_w)
        k = int(rng.integers(-lim_k, lim_k + 1))
        u = pick_u()
        v = gap_v(k) + bridge_off
        disk(u, v, D / 2, 0.25 + con * bridge_level)
        truth['bridge'] = (u, v, D)
    for _ in range(dust_one):            # touches one wire only (edge overlap), leaves the gap open on the other side
        k = int(rng.integers(-lim_k, lim_k + 1))
        r = rng.uniform(0.25, 0.4) * gap_w
        side = rng.choice([-1, 1])
        disk(pick_u(), gap_v(k) + side * (gap_w / 2 - 0.55 * r), r, 0.25 + con * rng.uniform(0.8, 1.3))
    for _ in range(dust_on):             # sits on a wire
        k = int(rng.integers(-lim_k, lim_k + 1))
        disk(pick_u(), wire_v(k), rng.uniform(0.2, 0.45) * width, 0.25 + con * rng.choice([0.2, 1.4]))
    for _ in range(dust_float):          # in the gap, touching neither wire
        k = int(rng.integers(-lim_k, lim_k + 1))
        disk(pick_u(), gap_v(k), rng.uniform(0.15, 0.3) * gap_w, 0.25 + con * rng.uniform(0.8, 1.4))
    for _ in range(scratch):             # thin straight line across several wires
        u0 = pick_u()
        ang = rng.uniform(0.6, 1.4) * rng.choice([-1, 1])
        L = max(rng.uniform(4e-6, 10e-6), 3 * pitch)
        a = (u0 - L / 2 * math.cos(ang), gap_v(0) - L / 2 * math.sin(ang))
        b = (u0 + L / 2 * math.cos(ang), gap_v(0) + L / 2 * math.sin(ang))
        wsc = rng.uniform(0.25e-6, 0.45e-6)
        cov = np.clip((wsc / 2 - _seg_dist(U, V, a, b)) / pixel + 0.5, 0, 1)
        img = img * (1 - cov) + (0.25 + con * scratch_level) * cov
    for _ in range(strip):               # bright strip along a gap, centred in it, long
        k = int(rng.integers(-lim_k, lim_k + 1))
        u0 = pick_u()
        cov = np.clip((0.3 * gap_w - np.abs(V - gap_v(k))) / pixel + 0.5, 0, 1) * \
            np.clip((25e-6 - np.abs(U - u0)) / pixel + 0.5, 0, 1)
        img = img * (1 - cov) + 0.9 * cov
    if band is not None:
        cols = np.arange(W) if orient == 'h' else np.arange(H)
        m = (cols >= band[0]) & (cols < band[1])
        if orient == 'h':
            img = np.where(m[None, :], img, 0.2)
        else:
            img = np.where(m[:, None], img, 0.2)
    img = _blur(img, blur_px)
    img = img + rng.normal(0, noise * con, img.shape)
    for _ in range(streaks):             # 1-row scan dashes, up to 14 px, ~3 sigma
        r, c0 = int(rng.integers(0, H)), int(rng.integers(0, W - 14))
        img[r, c0:c0 + int(rng.integers(3, 15))] += 3 * noise * con
    out = np.clip(img * 30000, 0, 65535).astype(np.uint16)
    if truth['bridge'] is not None:
        u, v, D = truth['bridge']
        x = ca * u - sa * v
        y = sa * u + ca * v
        if orient == 'v':
            x, y = y, x
        truth['uv'] = (x / pixel + (W - 1) / 2, y / pixel + (H - 1) / 2)
        truth['D_px'] = D / pixel
    return out, truth


def run_detector(img, orient, pixel, roi=None):
    roi = roi or (4, 4, W - 4, H - 4)
    cands, wf, lay = AN.detect_in_roi(img, roi, orient, pixel, TS.detect_shorts)
    return cands, lay


def _err_um(c, truth):
    return math.hypot(c['u'] - truth['uv'][0], c['v'] - truth['uv'][1]) * truth['pixel'] * 1e6


# ---- tests --------------------------------------------------------------------------------------------------------

FAKE_GEO = dict(pitch=3.2e-6, width=1.6e-6)          # tests/fake_specimen.py M3 (particle 2.2-3.0 um)
LIVE_PNG = os.path.join(HERE, 'data', 'live_track_short_particle_642x.png')
LIVE_PNG_ORIG = os.path.join(ROOT, 'hunt_runs', 'track_short', 'particle_spotted_on_wire_from_eyes.png')


def test_bridge_found_many(n=20):
    """Live geometry (pitch 1 um), particle 0.9-1.6 um at 1.5-3x the wire contrast, distractors."""
    errs, miss = [], []
    for sd in range(n):
        orient = 'h' if sd % 2 == 0 else 'v'
        img, tr = synth(seed=sd, orient=orient, noise=0.15 + 0.3 * (sd % 3) / 2, dust_one=2, dust_on=2, dust_float=1,
                        bridge_off=(sd % 5 - 2) * 0.15e-6, bridge_level=1.5 + 0.25 * (sd % 7))
        cands, lay = run_detector(img, orient, tr['pixel'])
        ok = [c for c in cands if c['ok']]
        if not ok:
            miss.append((sd, [(c['why'], round(_err_um(c, tr), 2)) for c in cands[:3]]))
            continue
        e = _err_um(ok[0], tr)
        errs.append(e)
        if e > 0.3:
            miss.append((sd, f'best ok at {e:.2f} um', ok[0]['why'], ok[0]['centre_method']))
        if len(ok) > 1:
            miss.append((sd, f'{len(ok)} passing candidates', [round(_err_um(c, tr), 1) for c in ok]))
    assert not miss, miss
    return f'max err {max(errs):.3f} um, median {np.median(errs):.3f} um over {len(errs)}'


def test_live_geometry_one_um_particle():
    """d) synthetic frame with the measured real geometry and a ~1 um particle (only ~11 px at the scan pixel),
    moderate blur and noise, plus distractors; also at metal-like level (1.1x) through the residual path."""
    out = []
    for sd, (lvl, nz, bl) in enumerate([(3.0, 0.3, 1.5), (2.0, 0.4, 2.0), (1.1, 0.2, 1.0), (4.0, 0.5, 2.5)]):
        img, tr = synth(seed=800 + sd, bridge_d=1.0e-6, bridge_level=lvl, noise=nz, blur_px=bl, dust_one=2,
                        dust_on=2, dust_float=2, scratch=1, scratch_level=0.0)
        cands, lay = run_detector(img, 'h', tr['pixel'])
        ok = [c for c in cands if c['ok']]
        assert len(ok) == 1, (lvl, [(round(_err_um(c, tr), 2), c['why']) for c in cands[:5]])
        e = _err_um(ok[0], tr)
        assert e <= 0.2, (lvl, e)
        assert abs(ok[0]['pitch_m'] - 1.0e-6) < 0.05e-6 and ok[0]['resolved']
        assert 0.6e-6 <= ok[0]['diam_m'] <= 1.5e-6, ok[0]['diam_m']
        out.append(round(e, 3))
    return f'errors {out} um'


def test_coarse_geometry_fake_like(n=6):
    """The fake microscope geometry (pitch 3.2 um, particle 2.2-3 um, dust on one wire ~1.1 um): still found."""
    errs = []
    for sd in range(n):
        img, tr = synth(seed=900 + sd, bridge_d=1.6e-6 + (0.6e-6 + 0.15e-6 * sd), dust_on=3, dust_one=2,
                        noise=0.25, **FAKE_GEO)
        cands, _ = run_detector(img, 'h', tr['pixel'])
        ok = [c for c in cands if c['ok']]
        assert len(ok) == 1, (sd, [(round(_err_um(c, tr), 2), c['why']) for c in cands[:5]])
        errs.append(round(_err_um(ok[0], tr), 3))
    assert max(errs) <= 0.3, errs
    return f'errors {errs} um'


def test_no_false_positive_on_distractors(n=12):
    bad = []
    for sd in range(n):
        orient = 'h' if sd % 2 == 0 else 'v'
        geo = FAKE_GEO if sd % 3 == 2 else {}
        img, tr = synth(seed=100 + sd, orient=orient, bridge=False, dust_one=4, dust_on=3, dust_float=2,
                        noise=0.15 + 0.15 * (sd % 3), **geo)
        cands, _ = run_detector(img, orient, tr['pixel'])
        ok = [c for c in cands if c['ok']]
        if ok:
            bad.append((sd, [(round(c['u']), round(c['v']), round(c['diam_px'], 1), round(c['z_peak'], 2)) for c in ok]))
    assert not bad, bad


def test_scratch_rejected(n=10):
    bad = []
    for sd in range(n):
        lvl = (1.0, 0.0, 2.0)[sd % 3]                      # metal-level, dark and very bright scratches
        img, tr = synth(seed=200 + sd, bridge=False, scratch=2, scratch_level=lvl, noise=0.2)
        cands, _ = run_detector(img, 'h', tr['pixel'])
        ok = [c for c in cands if c['ok']]
        if ok:
            bad.append((sd, lvl, [(round(c['u']), round(c['v']), round(c['aspect'], 2)) for c in ok]))
    assert not bad, bad


def test_strip_along_gap_rejected():
    img, tr = synth(seed=300, bridge=False, strip=1, noise=0.2)
    cands, _ = run_detector(img, 'h', tr['pixel'])
    assert not [c for c in cands if c['ok']], [(c['len_px'], c['why']) for c in cands]


def test_bridge_with_scratch_and_strip():
    img, tr = synth(seed=301, scratch=2, strip=1, dust_one=3, noise=0.25)
    cands, _ = run_detector(img, 'h', tr['pixel'])
    ok = [c for c in cands if c['ok']]
    assert len(ok) == 1 and _err_um(ok[0], tr) <= 0.3, [(round(_err_um(c, tr), 2), c['why']) for c in cands[:4]]


def test_blur_and_noise_robust():
    out = []
    for sd, (bl, nz) in enumerate([(2.0, 0.3), (3.0, 0.2), (1.0, 0.5), (2.5, 0.45)]):
        img, tr = synth(seed=400 + sd, blur_px=bl, noise=nz, dust_one=1)
        cands, _ = run_detector(img, 'h', tr['pixel'])
        ok = [c for c in cands if c['ok']]
        assert ok and _err_um(ok[0], tr) <= 0.3, (bl, nz, [(round(_err_um(c, tr), 2), c['why']) for c in cands[:3]])
        out.append(round(_err_um(ok[0], tr), 3))
    return f'errors {out} um'


def test_off_centre_bridge_centre():
    """Particle centred off the gap axis (mostly on one wire, still covering the gap): blob centroid."""
    errs = []
    for sd, off in enumerate((-0.3e-6, -0.15e-6, 0.15e-6, 0.3e-6)):
        img, tr = synth(seed=500 + sd, bridge_off=off, bridge_d=1.4e-6, bridge_level=2.5, noise=0.2)
        cands, _ = run_detector(img, 'h', tr['pixel'])
        ok = [c for c in cands if c['ok']]
        assert ok, [c['why'] for c in cands]
        errs.append(round(_err_um(ok[0], tr), 3))
    assert max(errs) <= 0.2, errs
    return f'errors {errs} um'


def test_final_zoom_scale():
    """Final magnification: particle ~32 px (pixel ~47 nm); ROI around the prior as asic_nav.make_detect builds it."""
    errs = []
    for sd in range(4):
        pix = 0.047e-6
        img, tr = synth(seed=600 + sd, pixel=pix, noise=0.3, blur_px=2.0, dust_one=1, bridge_d=1.5e-6)
        u, v = tr['uv']
        R = min(max(4 * 1.0e-6 / pix, 0.22 * 768, 60), 512)
        roi = (max(4, u - R), max(4, v - R), min(W - 4, u + R), min(H - 4, v + R))
        cands, lay = run_detector(img, 'h', pix, roi)
        ok = [c for c in cands if c['ok']]
        assert ok, [(c['why'], c['len_px']) for c in cands]
        assert 25 <= ok[0]['size_px'] <= 40, ok[0]['size_px']
        errs.append(round(_err_um(ok[0], tr), 3))
    assert max(errs) <= 0.1, errs
    return f'errors {errs} um'


def test_band_roi_with_neighbours():
    """Scan frame: M3 band (horizontal wires) between dielectric / other bands; ROI = band only."""
    img, tr = synth(seed=700, band=(400, 900), noise=0.25)
    u = tr['uv'][0]
    roi = (402, 4, 898, H - 4)
    cands, lay = run_detector(img, 'h', tr['pixel'], roi)
    ok = [c for c in cands if c['ok']]
    if 410 < u < 890:
        assert ok and _err_um(ok[0], tr) <= 0.3
    else:
        assert not ok, [(c['u'], c['v']) for c in ok]
    wf = AN.WireFrame(img.astype(float), roi, 'h', AN.estimate_slope(img, roi, 'h')[0])
    geo = TS.fine_geometry(wf.W, wf.margin, tr['pixel'])
    assert geo and abs(geo['pitch_m'] - 1.0e-6) < 0.05e-6, geo and geo['pitch_m']


def _live_crop():
    p = LIVE_PNG if os.path.exists(LIVE_PNG) else LIVE_PNG_ORIG
    if not os.path.exists(p):
        return None
    from PIL import Image
    return np.asarray(Image.open(p).convert('RGB')).astype(np.float64).mean(axis=2)


def test_live_screenshot_geometry():
    """a) the live M3 geometry from the screenshot: image area x 18..714 = 198 um (0.284 um/px); band C pitch."""
    g = _live_crop()
    if g is None:
        return 'skipped (no screenshot)'
    pix = 198e-6 / 697
    pc = TS.profile_pitch(g[90:500, 300:450].mean(axis=1)) * pix
    pd = TS.profile_pitch(g[90:500, 465:612].mean(axis=0)) * pix
    assert 0.9e-6 < pc < 1.1e-6, pc
    assert 1.9e-6 < pd < 2.2e-6, pd
    return f'band C (M3) pitch {pc * 1e6:.2f} um, band D (M4) pitch {pd * 1e6:.2f} um'


def test_live_screenshot_dot():
    """d) real screenshot crop (band C only, GUI chrome removed): the dot near display (410, 150) is the one and
    only passing candidate."""
    g = _live_crop()
    if g is None:
        return 'skipped (no screenshot)'
    pix = 198e-6 / 697
    roi = (297, 90, 453, 500)                    # band C x 294..455, below the title overlay (rows < 86)
    cands, wf, lay = AN.detect_in_roi(g, roi, 'h', pix, TS.detect_shorts)
    ok = [c for c in cands if c['ok']]
    assert len(ok) == 1, [(round(c['u']), round(c['v']), c['why']) for c in cands[:6]]
    c = ok[0]
    assert math.hypot(c['u'] - 410, c['v'] - 150) <= 3.0, (c['u'], c['v'])
    assert 1.0e-6 <= c['diam_m'] <= 2.2e-6, c['diam_m']
    return f"dot at display ({c['u']:.1f}, {c['v']:.1f}), diameter {c['diam_m'] * 1e6:.2f} um, snr {c['snr']:.0f}"


def test_real_frame_m3_band_no_short():
    """Real sandbox 100x frame (no defect visible): the M3 band (C) must give no passing short."""
    p = os.path.join(ROOT, 'hunt_runs', 'specimens', 'try-hunt-track-short.npz')
    if not os.path.exists(p):
        return 'skipped (no specimen file)'
    z = np.load(p)
    img = z['frame4'].astype(np.float64)
    roi = (745 + 89, 175 + 25, 745 + 120, 175 + 315)        # band C of the window (100x, 1.24 um/px)
    cands, lay = run_detector(img, 'h', 1.24e-6, roi)
    ok = [c for c in cands if c['ok']]
    assert not ok, [(c['u'], c['v'], c['diam_px'], c['z_peak']) for c in ok]
    return f"{len(cands)} rejected candidate(s)"


def test_particle_metric_sees_astigmatism():
    """c) the particle metric drops for blur along the wires (the wire profile metric is blind to it)."""
    img, tr = synth(seed=950, pixel=0.047e-6, noise=0.05, blur_px=0.5, bridge_d=1.5e-6, bridge=True)
    a = img.astype(np.float64)
    u, v = tr['uv']
    m = TS.particle_metric((u, v), tr['D_px'])
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.rfftfreq(a.shape[1])[None, :]
    along = np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * math.pi ** 2 * 16.0 * fx * fx), s=a.shape)   # 4 px along x
    wm = AN.wire_metric([((4, 4, W - 4, H - 4), 'h', 0.004)])
    assert m(along) < 0.8 * m(a), (m(along), m(a))
    assert wm(along) > 0.9 * wm(a)           # the wire metric hardly notices


def test_final_checks_competing():
    """final_checks: a second passing short far away -> no_competing False; bridge checks forwarded."""
    class _Sc:
        alarm = False
    h = TS.TrackShort.__new__(TS.TrackShort)
    h.sc = _Sc()
    h.S = {}
    h.scan_good = [dict(sx=0.0, sy=0.0, score=50.0), dict(sx=20e-6, sy=0.0, score=45.0)]
    img = np.zeros((768, 1024))
    last = dict(ok=True, size_px=32, extent_px=36, resolved=True,
                checks=dict(spans_gap=True, touches_left_wire=True, touches_right_wire=True, not_a_thin_line=True,
                            round_enough=True, not_a_strip_along_gap=True, not_a_scratch_chain=True))
    ro = dict(pixel=0.05e-6, charging=False)
    c = h.final_checks(img, ro, (511.5, 383.5), last, dict(x=0.0, y=0.0, spread_m=0.0), dict(status='fit'))
    assert c['bridges_two_wires'] and c['not_a_scratch'] and c['centred<=0.3um'] and c['wires_resolved']
    assert c['no_competing'] is False
    h.scan_good = h.scan_good[:1]
    c = h.final_checks(img, ro, (511.5, 383.5), last, dict(x=0.0, y=0.0, spread_m=0.0), dict(status='fit'))
    assert c['no_competing'] is True and all(c.values()), c


def test_scan_pixel_and_budget():
    """Scan pixel <= 0.15 um and the band (47 x ~420 um) covered in few frames."""
    h = TS.TrackShort.__new__(TS.TrackShort)
    pix = h.scan_pixel(dict(width_m=5e-6, pitch_m=9.5e-6))
    assert pix <= 0.15e-6 and 1.5e-6 / pix >= 9.5            # live particle ~1.5 um -> >= 10 px
    field_al = pix * 768
    n = int(math.ceil((420e-6 - 8e-6 - field_al) / (0.85 * field_al))) + 1
    assert pix * 1024 > 47e-6 and n <= 10, n
    # asic_nav.measure_band may zoom in (pitch < 12 px), down to TrackShort.scan_pixel_range[0]
    p2 = TS.TrackShort.scan_pixel_range[0]
    n2 = int(math.ceil((420e-6 - 8e-6 - p2 * 768) / (0.85 * p2 * 768))) + 1
    assert p2 * 1024 > 47e-6 and n2 <= 12, n2
    assert n <= 5, n                                           # review: 150 nm -> 4 tiles (90 nm was 7)
    for sd in range(3):                                        # the 1.5 um bridge is still found at the scan pixel
        img, tr = synth(seed=880 + sd, pixel=pix, noise=0.3, bridge_d=1.5e-6)
        cands, lay = run_detector(img, 'h', pix, (4, 4, W - 4, H - 4))
        ok = [c for c in cands if c['ok']]
        assert ok and _err_um(ok[0], tr) <= 0.3, [(c['why'], c['size_px']) for c in cands[:3]]
    return f'scan pixel {pix * 1e9:.0f} nm, {n} frames along 420 um ({n2} at the {p2 * 1e9:.0f} nm floor)'


def test_practice_id_hardcoded():
    assert TS.PRACTICE_ID == 'try-hunt-track-short'
    assert HC.check_practice_id(TS.PRACTICE_ID) == 'hunt-track-short'
    assert TS.TrackShort.layer == 'M3'


def _save_example():
    os.makedirs(SCRATCH, exist_ok=True)
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    img, tr = synth(seed=3, dust_one=3, dust_on=2, dust_float=1, scratch=1, strip=1, noise=0.25)
    cands, _ = run_detector(img, 'h', tr['pixel'])
    a = img.astype(float)
    lo, hi = np.percentile(a, (1, 99))
    im = Image.fromarray(np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)).convert('RGB')
    d = ImageDraw.Draw(im)
    for c in cands:
        col = (0, 255, 0) if c['ok'] else (255, 0, 0)
        d.ellipse([c['u'] - 12, c['v'] - 12, c['u'] + 12, c['v'] + 12], outline=col, width=2)
    u, v = tr['uv']
    d.line([u - 6, v, u + 6, v], fill=(255, 255, 0))
    d.line([u, v - 6, u, v + 6], fill=(255, 255, 0))
    im.save(os.path.join(SCRATCH, 'synth_example.png'))


def dry_run(seed=0, submit=True, extra=(), keep_log=False):
    """End-to-end dry run on tests/fake_specimen.py (procedural asic look-alike; another agent's fake)."""
    import argparse
    import tempfile
    import fake_specimen as FS
    cli = FS.make_client('track-short', seed=seed)
    with tempfile.TemporaryDirectory() as d:
        log = HC.RunLog('track_short_test', root=SCRATCH if keep_log else d, echo=None)
        sess = HC.open_practice(cli, TS.PRACTICE_ID, log=log, allow_submit=submit)
        raw = cli.open[sess.id] if hasattr(cli, 'open') and sess.id in getattr(cli, 'open', {}) else cli.last
        args = AN.add_common_args(argparse.ArgumentParser()).parse_args([a for a in extra if a != '--no-fine-focus'])
        args.no_fine_focus = '--no-fine-focus' in extra
        hunt = TS.TrackShort(sess, HC.Scope(sess, log), log, args, TS.PRACTICE_ID)
        t0 = time.time()
        res = hunt.run(submit=submit)
        lines = open(log.path, encoding='utf-8').read().splitlines()
    assert 'hunt-track-short' not in getattr(cli, 'started', [])
    tr = raw.truth()
    out = dict(seed=seed, result=hunt.S.get('result'), actions=getattr(raw, 'actions', None), writes=sess.writes,
               sim_t=round(raw.t, 1), wall=round(time.time() - t0, 1),
               layers=(hunt.S.get('window_model') or {}).get('rule'),
               passing=len(hunt.S.get('shorts_passing') or []))
    if res and res.get('answer'):
        out['err_um'] = round(math.hypot(res['answer'][0] - tr[0], res['answer'][1] - tr[1]) * 1e6, 3)
        out['failed_checks'] = [k for k, v in (res.get('checks') or {}).items() if not v]
    if res and res.get('verdict'):
        v = res['verdict']
        out['verdict'] = v.get('reason')
        dbg = v.get('debug') or {}
        out.update({k: (round(dbg[k], 2) if isinstance(dbg.get(k), float) else dbg.get(k))
                    for k in ('dist_um', 'size_px', 'sigma_px', 'sharp_limit_px') if k in dbg})
    out['_log'] = lines
    return out


def _fake_runs(seeds):
    try:
        import fake_specimen  # noqa: F401
    except ImportError:
        print('SKIP fake end-to-end (tests/fake_specimen.py missing)')
        return 0
    fails = 0
    for sd in seeds:
        try:
            r = dry_run(sd)
            lines = r.pop('_log')
            ok = r.get('verdict') == 'accepted'
            if not ok:
                print('\n'.join(lines[-60:]))
            fails += 0 if ok else 1
            print(f"{'PASS' if ok else 'FAIL'} fake run: {r}")
        except Exception as e:                           # noqa: BLE001
            fails += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL fake run seed {sd}: {type(e).__name__}: {e}')
    return fails


def main(argv):
    fails = 0
    only_fake = 'fake' in argv
    for n, f in sorted(globals().items()):
        if n.startswith('test_') and callable(f) and not only_fake:
            t0 = time.time()
            try:
                r = f()
                print(f'PASS {n} ({time.time() - t0:.1f} s)' + (f' {r}' if r else ''))
            except Exception as e:                       # noqa: BLE001
                fails += 1
                import traceback
                traceback.print_exc()
                print(f'FAIL {n}: {type(e).__name__}: {e}')
    _save_example()
    if 'quick' not in argv:
        fails += _fake_runs([int(a) for a in argv if a.isdigit()] or [1, 2, 3])
    print('all passed' if not fails else f'{fails} failure(s)')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
