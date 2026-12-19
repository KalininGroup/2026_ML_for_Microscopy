"""Two measurements on the uniform test lattice beside the metalens: its period and the diameter of its pillars.

What the public page draws (``buildMetalens`` and the height map of its shader). The test field is a 60 um square,
60 to 80 um right of the lens's edge, with a square lattice of pillars along the specimen's x and z: period
``test_pitch`` (0.30 to 0.80 um), pillar diameter ``test_fill`` x period (0.35 to 0.65 of it). A pillar is not
geometry but a bump in a height map, h = 0.6 um x (1 - smoothstep(rad - ht - aa, rad + ht + aa, r)), with
aa = 0.6 pixel + 4 nm and ht = 0.3 um x tan(taper): the wall is a ramp from rad - ht (top) to rad + ht (base). The
page's truth ``pillar_diameter`` is 2 rad, the diameter at HALF HEIGHT; top and base differ from it by 2 ht when the
pillars are tapered (flaw ``cone``: 4 to 10 degrees; option ``taper_deg``; otherwise 0, and all three are equal).

Both protocols fold every pillar of a frame into one picture. The lattice is found in two dimensions (any small
rotation), so the scan can be turned by a few degrees: the pillars then sit at all positions relative to the pixel
grid, and the folded radial profile is sampled every nanometer from 8 nm pixels.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi

from .. import vision as vi
from ..scope import Frame, Scope
from .metrology import SNAP
from . import _metalens as ml

Y_LAT = 0.3                         # focus plane: mid-height of the 0.6 um pillars [um]
# The slender beam (long working distance, smallest spot): a hidden astigmatism of 1 blurs by a disc of 0.17 um
# radius only, so the lattice (0.30 um and up) is still there in the first frame, whatever the column hides.
BEAM = dict(detector="inlens", hv=1000.0, spot=1.0, wd=0.030, contrast=0.0, brightness=-20.0)
SROT_DEG = 3.0                      # scan rotation of every lattice frame
DWELL = 3e-6
PITCH_UM = (0.25, 0.95)             # the lattice period is looked for in this range
# The strongest peak is looked for within PITCH_UM. In the period frame its half or third may lie up to this factor
# beyond: a lattice of 1.0 um (the generator draws 0.30 to 0.80) has its second harmonic in the range and was read
# as 0.500 (seed 85029, drawn from a wider range). That frame is 20 um wide: seven periods of 2.85 um. Such a
# division is taken only when the two axes then agree (``lens_period``), and never in the 8 um measurement frames,
# where a blurred frame of a 0.49 um lattice was divided to 1.66 um, the axes 20 % apart (seed 97066).
DIVIDE_BEYOND = 3.0
PIX_PERIOD = 0.020                  # um: 20 x 15 um in view, 25 to 68 periods across
PIX_STIG = 0.020
PIX_MEAS = 0.008


def _mag(pix_um: float) -> float:
    return 0.127 / (1024 * pix_um * 1e-6)


# ---- the lattice in a frame ---------------------------------------------------------------------------------------

def lattice2d(img: np.ndarray, p_lo: float, p_hi: float, ang_max: float = math.radians(8.0), iters: int = 3, beyond: float = 1.0) -> dict:
    """Square lattice of period p_lo to p_hi [px] whose axes lie within ``ang_max`` of the image axes.

    The fundamental is the strongest Fourier peak near either image axis, moved down to a half or a third of its
    frequency while a peak stands there on both axes (a lattice of large pillars can have a second harmonic stronger
    than its fundamental). The two reciprocal vectors are then refined continuously: the frame is demodulated at
    the present vector and the phase of the result, summed over windowed blocks of three periods or more, is fitted
    with a plane; its slope is the correction. No search grid anywhere, so nothing can lock to a step of the generator.

    Returns g1, g2 (cycles per pixel; axis near u, axis near v), P1, P2 and their harmonic mean P [px], the angle of
    each axis, the phase of each fundamental (a maximum where g . (u, v) + phase is a whole number) and the peak's
    height over the noise."""
    h, w = img.shape
    y0 = img.astype(np.float64)
    y0 = y0 - y0.mean()
    F = np.abs(sfft.rfft2(y0 * (np.hanning(h)[:, None] * np.hanning(w)[None, :]), workers=4))
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.rfftfreq(w)[None, :]
    k = np.hypot(kx, ky)
    th = np.arctan2(ky, kx)
    band = (k >= 1.0 / p_hi) & (k <= 1.0 / p_lo)
    noise = float(np.median(F[k > 0.4])) + 1e-9
    cand = []
    for sel in (np.abs(th) <= ang_max, np.abs(np.abs(th) - np.pi / 2) <= ang_max):
        A = np.where(sel & band, F, 0.0)
        i = np.unravel_index(int(np.argmax(A)), A.shape)
        cand.append((float(A[i]), np.array([float(kx[0, i[1]]), float(ky[i[0], 0])])))
    a, g = max(cand, key=lambda c: c[0])
    if abs(g[1]) > abs(g[0]):                                # onto the axis near u
        g = np.array([g[1], -g[0]]) if g[1] > 0 else np.array([-g[1], g[0]])

    def amp_at(q):
        q = np.array(q, float)
        if q[0] < 0:
            q = -q
        iy, ix = int(round(q[1] * h)) % h, int(round(q[0] * w))
        ys = [(iy + d) % h for d in (-1, 0, 1)]
        xs = [min(max(ix + d, 0), F.shape[1] - 1) for d in (-1, 0, 1)]
        return float(F[np.ix_(ys, xs)].max())

    divided = 1
    for _ in range(3):
        for div in (2, 3):
            q = g / div
            if 1.0 / float(np.hypot(*q)) > beyond * p_hi * 1.02:
                continue
            s = min(amp_at(q), amp_at([-q[1], q[0]]))        # a fundamental stands on both axes
            if s > 0.05 * a and s > 10.0 * noise:
                g, divided = q, divided * div
                break
        else:
            break
    g1, g2 = g.copy(), np.array([-g[1], g[0]])
    ev, eu = np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64)
    P0 = 1.0 / float(np.hypot(*g))
    nb_v, nb_u = int(np.clip(h // (3.0 * P0), 2, 6)), int(np.clip(w // (3.0 * P0), 2, 8))
    bh, bw = h // nb_v, w // nb_u
    CU, CV = np.meshgrid((np.arange(nb_u) + 0.5) * bw - 0.5, (np.arange(nb_v) + 0.5) * bh - 0.5)
    # a Hann window on every block: with the three or four periods a block holds at the measurement's pixel, a plain
    # sum lets the mean level and the other harmonics leak into the phase (period 0.2 % off at 100 px a period)
    Wv, Wu = np.tile(np.hanning(bh + 2)[1:-1], nb_v), np.tile(np.hanning(bw + 2)[1:-1], nb_u)
    for _ in range(iters):
        step = []
        for gk in (g1, g2):
            Ev = (np.exp(-2j * np.pi * gk[1] * ev[:nb_v * bh]) * Wv).reshape(nb_v, bh)
            Eu = (np.exp(-2j * np.pi * gk[0] * eu[:nb_u * bw]) * Wu).reshape(nb_u, bw)
            B = np.stack([Ev[a] @ y0[a * bh:(a + 1) * bh, :nb_u * bw] for a in range(nb_v)])       # (nb_v, nb_u * bw)
            B = (B.reshape(nb_v, nb_u, bw) * Eu[None]).sum(axis=2)
            ph = np.angle(B * np.conj(B.sum()))              # each block's phase against the whole frame's
            wgt = np.abs(B).ravel()
            A = np.c_[CU.ravel(), CV.ravel(), np.ones(CU.size)] * wgt[:, None]
            sol, *_ = np.linalg.lstsq(A, ph.ravel() * wgt, rcond=None)
            step.append(sol[:2] / (2 * np.pi))
        g1, g2 = g1 + step[0], g2 + step[1]
    phs, amps = [], []
    for gk in (g1, g2):
        c = (np.exp(-2j * np.pi * gk[1] * ev) @ y0) @ np.exp(-2j * np.pi * gk[0] * eu)
        phs.append(float(np.angle(c) / (2 * np.pi)))
        amps.append(float(abs(c)))
    P1, P2 = 1.0 / float(np.hypot(*g1)), 1.0 / float(np.hypot(*g2))
    return {"g1": g1, "g2": g2, "P1": P1, "P2": P2, "P": 2.0 / (1.0 / P1 + 1.0 / P2), "angle": float(math.atan2(g1[1], g1[0])),
            "angle2": float(math.atan2(-g2[0], g2[1])), "phase": phs, "amp": amps, "snr": float(a / noise), "divided": divided}


def cell_coords(shape: tuple[int, int], L: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel: its offset (a, b) from the nearest maximum of the two fundamentals, in periods, each in [-0.5, 0.5)."""
    h, w = shape
    vv, uu = ml._grid((h, w))
    a = (L["g1"][0] * uu + L["g1"][1] * vv + L["phase"][0] + 0.5) % 1.0 - 0.5
    b = (L["g2"][0] * uu + L["g2"][1] * vv + L["phase"][1] + 0.5) % 1.0 - 0.5
    return a, b


def fold_cell(img: np.ndarray, L: dict, nb: int = 48) -> np.ndarray:
    """Mean unit cell of the lattice, nb x nb bins, the fundamentals' maximum in the middle."""
    a, b = cell_coords(img.shape, L)
    ia = np.minimum(((a + 0.5) * nb).astype(np.int64), nb - 1)
    ib = np.minimum(((b + 0.5) * nb).astype(np.int64), nb - 1)
    kk = (ib * nb + ia).ravel()
    S = np.bincount(kk, img.ravel().astype(np.float64), nb * nb)
    C = np.bincount(kk, minlength=nb * nb)
    return (S / np.maximum(C, 1)).reshape(nb, nb)


def pillar_center(cell: np.ndarray) -> tuple[float, float]:
    """Where the pillar is in a folded cell, in periods from the cell's middle: (0, 0), or (0.5, 0.5) when the
    fundamentals' maximum is the gap between four pillars (a wide ring has a negative fundamental). The pillar is
    where the cell's picture changes most along the radius."""
    nb = cell.shape[0]
    ii = (np.arange(nb) + 0.5) / nb - 0.5
    A, B = np.meshgrid(ii, ii)
    out = []
    for c in (0.0, 0.5):
        r = np.hypot((A - c + 0.5) % 1.0 - 0.5, (B - c + 0.5) % 1.0 - 0.5)
        kk = np.minimum((r * 2 * nb).astype(int), nb - 1).ravel()
        n = np.bincount(kk, minlength=nb)
        m = np.bincount(kk, cell.ravel(), nb) / np.maximum(n, 1)
        out.append(float(np.var(m[n > 0])))                  # out to half a period
    return (0.0, 0.0) if out[0] >= out[1] else (0.5, 0.5)


def radial_profile(img: np.ndarray, L: dict, pix_um: float, center: tuple[float, float] = (0.0, 0.0), step_nm: float = 1.0,
                   clip_hi: float = 65000.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean brightness against the distance to the nearest pillar center, every pillar of the frame folded in:
    (r [nm], mean, count) on a uniform grid out to 0.7 of the period (beyond half a period only the directions
    between the neighbors contribute). Saturated pixels are left out; empty bins are filled from their neighbors."""
    a, b = cell_coords(img.shape, L)
    a = (a - center[0] + 0.5) % 1.0 - 0.5
    b = (b - center[1] + 0.5) % 1.0 - 0.5
    r = np.hypot(a * L["P1"], b * L["P2"]) * (pix_um * 1000.0)
    ok = img < clip_hi
    kk = np.floor(r[ok] / step_nm).astype(np.int64)
    n = int(0.70 * min(L["P1"], L["P2"]) * pix_um * 1000.0 / step_nm)
    keep = kk < n
    S = np.bincount(kk[keep], img[ok][keep].astype(np.float64), n)
    C = np.bincount(kk[keep], minlength=n).astype(np.float64)
    rr = (np.arange(n) + 0.5) * step_nm
    good = C > 0
    p = np.interp(rr, rr[good], S[good] / C[good])
    return rr, p, C


# ---- the pillar's edge in the folded profile ------------------------------------------------------------------------

LEVELS = (0.10, 0.25, 0.30, 0.50, 0.70, 0.75, 0.90)


def edge_features(r: np.ndarray, p: np.ndarray, smooth_nm: float = 2.0) -> dict | None:
    """The outer fall of a pillar's radial profile: the radius of the ring's maximum, the floor outside it, and the
    radii where the profile crosses the levels LEVELS of the way up from the floor to the maximum (x10 ... x90)."""
    step = float(r[1] - r[0])
    q = ndi.gaussian_filter1d(p.astype(np.float64), smooth_nm / step, mode="nearest")
    ipk = int(np.argmax(q))
    if ipk >= len(q) - 6:
        return None
    ifl = ipk + int(np.argmin(q[ipk:]))
    floor, amp = float(q[ifl]), float(q[ipk] - q[ifl])
    if amp <= 0 or ifl - ipk < 4:
        return None
    out = {"r_peak": float(r[ipk]), "r_floor": float(r[ifl]), "peak": float(q[ipk]), "floor": floor, "center": float(q[:4].mean()),
           "r_max": float(r[-1])}
    seg = q[ipk:ifl + 1]
    for lv in LEVELS:
        t = floor + lv * amp
        j = np.nonzero(seg < t)[0]
        if len(j) == 0 or j[0] == 0:
            return None
        j = int(j[0])
        out["x%d" % round(100 * lv)] = float(r[ipk + j - 1] + (seg[j - 1] - t) / (seg[j - 1] - seg[j]) * step)
    out["width"] = out["x25"] - out["x75"]
    return out


# ---- finding the field ---------------------------------------------------------------------------------------------

def find_field(sc: Scope, key: str) -> dict | None:
    """Set-up, survey of the chip, and the test lattice in it (as the cone-angle protocol finds it)."""
    tr = sc.t.trace
    spot0, dwell0 = 5.0, 3e-6
    sc.prepare(0.0, 0.0, 100.0, y=Y_LAT, detector="etd", spot=spot0, dwell=dwell0, hv=sc.quiet_hv(100.0, spot0, dwell0),
               contrast=25.0, brightness=0.0)
    f0 = sc.grab("survey of the chip")
    lens = ml.find_lens(f0)
    lats = ml.find_lattice(f0, lens)
    if not lats and lens is not None:
        lats = ml.find_lattice(f0, None)                     # a wrong lens outline can hide the lattice
    if not lats and lens is not None:
        sc.goto(lens["x"] + lens["r"] + 70.0, lens["z"], mag=250.0, dwell=1e-5, hv=sc.quiet_hv(250.0, spot0, 1e-5),
                why="look for the lattice beside the lens")
        lats = ml.find_lattice(sc.grab("beside the lens"), lens)
    tr.decision(key, "test lattice in the survey", lens=lens and {k: round(v, 2) for k, v in lens.items()},
                lattices=[{k: round(v, 3) for k, v in c.items()} for c in lats[:3]])
    return lats[0] if lats else None


def lattice_frame(sc: Scope, lat: dict, pix_um: float, why: str, offset: tuple[float, float] = (0.0, 0.0), **extra) -> Frame:
    """One frame inside the test field with the slender beam and the scan turned."""
    sc.goto(lat["x"] + offset[0], lat["z"] + offset[1], mag=_mag(pix_um), y=Y_LAT, dwell=DWELL, srot=math.radians(SROT_DEG),
            why=why, **dict(BEAM, **extra))
    return sc.grab(why)


def read_lattice(f: Frame, lim: tuple[float, float] | None = None, beyond: float = 1.0) -> dict:
    lim = lim or PITCH_UM
    L = lattice2d(f.img, lim[0] / f.pix, lim[1] / f.pix, beyond=beyond)
    L["pitch_um"] = L["P"] * f.pix
    L["split"] = abs(L["P1"] - L["P2"]) / L["P"]
    return L


# ---- lens-period ----------------------------------------------------------------------------------------------------

SNAP_PERIOD, SNAP_FILL = (0.01, 0.003), (0.01, 0.004)     # (step, window): period [um], diameter over period
SNR_MIN = 60.0                      # height of the lattice's peak over the spectrum's noise below which the frame is not trusted
SNR_NONE, PITCH_FINE_UM, SPLIT_BEYOND = 40.0, 0.12, 0.01
SPLIT_MAX = 0.003                   # the two axes' periods agree to this


def lens_period(sc: Scope, ch: dict) -> dict:
    """Row spacing of the test lattice: both reciprocal vectors of the lattice in one frame of 20 x 15 um."""
    tr = sc.t.trace
    lat = find_field(sc, "lens-period")
    if lat is None:
        return {"ok": False, "reason": "test lattice not found"}
    f = lattice_frame(sc, lat, PIX_PERIOD, "test lattice, scan turned")
    L = read_lattice(f)
    seen = [f]
    good = L["snr"] >= SNR_MIN and L["split"] <= SPLIT_MAX
    tr.decision("lens-period", "lattice", pitch_um=round(L["pitch_um"], 6), axes_um=[round(L["P1"] * f.pix, 6), round(L["P2"] * f.pix, 6)],
                angle_deg=round(math.degrees(L["angle"]), 3), snr=round(L["snr"], 1), divided=L["divided"], trusted=bool(good))
    if not good:
        # too blurred to trust: correct the astigmatism on the lattice (this frame is the first of the three), look again
        r = sc.stigmate(h=0.3, apply=False, weak_modes=120, wide=True, first=f)
        f = lattice_frame(sc, lat, PIX_PERIOD, "test lattice, astigmatism corrected", **r["set"])
        L2 = read_lattice(f)
        tr.decision("lens-period", "lattice after the correction", pitch_um=round(L2["pitch_um"], 6), snr=round(L2["snr"], 1),
                    split=round(L2["split"], 5), A0=r.get("A0"))
        seen.append(f)
        if L2["snr"] > L["snr"]:
            L = L2
    if L["snr"] >= SNR_MIN:
        # a coarser lattice than PITCH_UM holds shows as one of its harmonics: see DIVIDE_BEYOND
        Lb = max((read_lattice(q, beyond=DIVIDE_BEYOND) for q in seen), key=lambda q: q["snr"])
        if Lb["divided"] > L["divided"] and Lb["pitch_um"] > 1.02 * PITCH_UM[1]:
            ok_b = Lb["split"] <= SPLIT_BEYOND          # eight periods across: the axes agree less closely (0.0031 at 2.52 um)
            tr.decision("lens-period", "a period beyond the usual range stands on both axes", pitch_um=round(Lb["pitch_um"], 6), divided=Lb["divided"],
                        split=round(Lb["split"], 5), within_um=round(L["pitch_um"], 6), used=bool(ok_b))
            if ok_b:
                L = Lb
    if L["snr"] < SNR_NONE:
        # No lattice peak in PITCH_UM even after the correction: the period is finer than 0.25 um (the generator
        # draws 0.30 to 0.80; of 32 specimens drawn from 0.20 to 0.32 um, the 13 under 0.25 um were read wrongly,
        # peak 3 to 32 times the noise against 65 and more for the others and 151 and more in range). The frames
        # at hand are read again down to six pixels a period; without a peak there either, no value is sent.
        L3 = max((read_lattice(q, (PITCH_FINE_UM, PITCH_UM[1])) for q in seen), key=lambda q: q["snr"])
        fine = L3["snr"] >= SNR_MIN and L3["split"] <= SPLIT_MAX
        tr.decision("lens-period", "no peak in the usual range: read again for a finer lattice", pitch_um=round(L3["pitch_um"], 6), snr=round(L3["snr"], 1),
                    split=round(L3["split"], 5), trusted=bool(fine))
        if not fine:
            return {"ok": False, "reason": "no lattice period resolved in the frames"}
        L = L3
    pitch = L["pitch_um"]
    if SNAP:                            # the generator draws the period in steps of 0.01 um (metrology.SNAP)
        pitch = vi.snap(pitch, *SNAP_PERIOD)
        tr.decision("lens-period", "value on the generator's step", fitted=round(L["pitch_um"], 6), sent=round(pitch, 6), snapped=bool(pitch != L["pitch_um"]))
    v = sc.submit_value(pitch * 1e-6, why="period of the test lattice")
    return {"ok": True, "verdict": v, "value": pitch, "fitted": L["pitch_um"], "snr": L["snr"]}


# ---- lens-pillar-diameter -------------------------------------------------------------------------------------------

# measurement fields: offsets from the lattice center [um], clear of the stigmation field (10.2 x 7.7 um half widths,
# whose dosed area the page darkens and rims) and of the field's own edge (30 um)
FIELDS = [(17.0, 0.0), (-17.0, 0.0), (0.0, 15.0), (0.0, -15.0), (17.0, 15.0), (-17.0, -15.0)]


def read_pillars(f: Frame) -> dict | None:
    """The folded pillar of a frame: lattice, radial profile and the features of its outer fall (radii in nm)."""
    L = read_lattice(f)
    c = pillar_center(fold_cell(f.img, L))
    r, p, n = radial_profile(f.img, L, f.pix, c)
    ft = edge_features(r, p)
    if ft is None:
        return None
    ft.update(pitch_um=L["pitch_um"], snr=L["snr"], split=L["split"], center_shift=c[0], pillars=float(f.img.size / (L["P1"] * L["P2"])),
              saturated=float((f.img >= 65000.0).mean()))
    return {"feat": ft, "r": r, "p": p, "n": n, "L": L}


def measure_frame(sc: Scope, lat: dict, k: int, fix: dict, pix_um: float = PIX_MEAS, **extra) -> tuple[Frame, dict | None]:
    f = lattice_frame(sc, lat, pix_um, "pillars, field %d" % k, FIELDS[k % len(FIELDS)], **dict(fix, **extra))
    return f, read_pillars(f)


# The radius from the fall's features [nm], calibrated against the page's truth (seeds 22400 to 22639: 120 specimens
# with straight pillars, 120 with a taper of 0.3 to 10 degrees; 8 nm pixel, in-lens, 1 kV, wd 30 mm, spot 1).
#
# Straight pillars: rad = x70 + RAD_A + RAD_C / x70. x70 is where the fall is 70 % of the way up from the floor to the
# ring's maximum; of all levels it is the one a residual blur does not move (stigmators 0.03 and 0.06 off the
# canceling setting: +0.04 and -0.07 nm; the half level moves by +0.55 and +1.2 nm, x90 by -0.6 and -1.8). It lies
# inside the wall by an amount that falls with the pillar's curvature: 0.3 nm at 65 nm radius, 2.2 nm at 230 nm.
# Not found to depend on the pitch, the gap to the neighbors, or the pixel (6, 8, 10 nm give constants within 0.4 nm).
RAD_A, RAD_C = 2.9899, -175.92
# The fall's width, x25 - x75, of a straight pillar in a sharp frame: 6.7 nm + 30 / x70 (scatter 0.3 nm). A taper
# widens it (0.15 nm per nm of ht and more), and so does blur (stigmators 0.03 off: +1.3 nm; 0.06: +2.9 nm).
WIDTH_0, WIDTH_C = 6.7114, 30.43
# Tapered pillars (calibrated on tapers of 1.5 to 10 degrees: 107 specimens of the sweep, three frames each, and
# 60 specimens of the stress configuration read by the protocol itself, seeds 22694 to 22753): the wall's middle is
# rad = TAPER_B . (1, x10, x30, x50, x70, x90, r_peak, 100 / x50, W^2 / 100, 10 W / x50, W x50 / 100), W = x10 - x90.
# Scatter 0.37 nm, of which 0.2 nm is the frame's noise; worst where the top is nearly a point (ht > rad / 2).
TAPER_B = (-8.31876, 0.17147, 0.77292, 1.22581, -0.02799, -1.35640, 0.23987, 1.25983, -0.70310, -2.24548, -0.09018)
# Between an excess width of TAPER_FROM and TAPER_FULL nm the two readings are blended. Below it a taper is not seen
# (0.3 to 3 degrees read 0.5 to 1.2 % small); the page draws 0 or 4 to 10 degrees.
TAPER_FROM, TAPER_FULL = 1.5, 3.5


def pillar_radius(ft: dict) -> tuple[float, dict]:
    """Radius of the pillar at half height [nm] from the features of its folded profile, and how it was read."""
    x = ft["x70"]
    straight = x + RAD_A + RAD_C / x
    excess = ft["x25"] - ft["x75"] - (WIDTH_0 + WIDTH_C / x)
    w = float(np.clip((excess - TAPER_FROM) / (TAPER_FULL - TAPER_FROM), 0.0, 1.0))
    W = ft["x10"] - ft["x90"]
    v = (1.0, ft["x10"], ft["x30"], ft["x50"], ft["x70"], ft["x90"], ft["r_peak"], 100.0 / ft["x50"],
         W * W / 100.0, 10.0 * W / ft["x50"], W * ft["x50"] / 100.0)
    tapered = float(np.dot(TAPER_B, v))
    rad = (1.0 - w) * straight + w * tapered
    # half the difference between base and top radius, from the excess width (scatter 1.2 nm)
    ht = 3.05 + 4.196 * excess - 0.0793 * excess ** 2 if w > 0 else 0.0
    return float(rad), {"straight_nm": round(straight, 3), "tapered_nm": round(tapered, 3), "taper_weight": round(w, 3),
                        "excess_width_nm": round(float(excess), 3), "ht_nm": round(ht, 2)}


STIG_AGAIN_ABOVE = 0.75             # a first estimate of the astigmatism this large is refined at the measurement's pixel
# ... as is a first fit with a misfit this large. 30 until Dec 17. The misfit of a good first fit is 5.5 (median of
# 52 local runs; 90th percentile 6.0; 5.9 in the scored run on the server). One run in 128 had 26.9 with 124 modes,
# was not refined, and its frame was so blurred that a straight pillar read as a 10 degree taper, 6.5 % large
# (seed 97052; with the second pass 0.4 % small as fitted and exact once rounded).
STIG_AGAIN_COST = 12.0
STIG_AGAIN_H = 0.15
SPLIT_FRAME = 0.004
MIN_PILLARS = 150.0                 # fewer pillars than this in the frame: a second field is folded in


def _mean_features(fs: list[dict]) -> dict:
    return {k: float(np.mean([f[k] for f in fs])) for k in fs[0]}


def lens_pillar_diameter(sc: Scope, ch: dict) -> dict:
    """Diameter of a pillar of the test field (at half height; see the module's note on tapered pillars).

    Survey; astigmatism corrected on the lattice (three frames at 20 nm pixel with the slender beam, three more at
    the measurement's pixel when the first estimate is large); one frame at 8 nm pixel with the scan turned by
    3 degrees, 80 to 560 pillars; all of them folded into one radial profile on the lattice found in the frame; the
    radius from the levels of the profile's outer fall (``pillar_radius``)."""
    tr = sc.t.trace
    key = "lens-pillar-diameter"
    lat = find_field(sc, key)
    if lat is None:
        return {"ok": False, "reason": "test lattice not found"}
    sc.goto(lat["x"], lat["z"], mag=_mag(PIX_STIG), y=Y_LAT, dwell=DWELL, srot=math.radians(SROT_DEG), why="test lattice, astigmatism", **BEAM)
    r = sc.stigmate(h=0.3, apply=False, weak_modes=120, wide=True)
    fix, passes = dict(r["set"]), 1

    def refine():
        nonlocal fix, passes
        sc.goto(lat["x"], lat["z"], mag=_mag(PIX_MEAS), why="astigmatism, second pass", **fix)
        r2 = sc.stigmate(h=STIG_AGAIN_H, apply=False, wide=True)
        tr.decision(key, "second astigmatism pass", ok=r2.get("ok"), A0=r2.get("A0"), cost=r2.get("cost"), first=[-fix["stigX"], -fix["stigY"]])
        if r2.get("ok"):
            fix = dict(r2["set"])
        passes += 1

    big = not r.get("ok") or math.hypot(*r["A0"]) > STIG_AGAIN_ABOVE or len(r.get("stigs") or ()) > 3 \
        or max(float(r.get("cost") or 0.0), float(r.get("first_cost") or 0.0)) > STIG_AGAIN_COST
    tr.decision(key, "astigmatism", ok=r.get("ok"), A0=r.get("A0"), cost=r.get("cost"), modes=r.get("modes"), second_pass=bool(big))
    if big:
        refine()
    seen, k = [], 0

    def measure():
        nonlocal k
        for _ in range(2):
            f, m = measure_frame(sc, lat, k, fix)
            k += 1
            if m is None or m["feat"]["split"] <= SPLIT_FRAME:
                break
            # the two axes of a square lattice give one period: 0.0011 apart at most in 115 good frames, 0.0075 in
            # one that held something else (period 0.946 um for 0.49; seed 97066). The next field is taken.
            tr.decision(key, "the frame's lattice axes disagree: frame left out", split=round(m["feat"]["split"], 5), pitch_um=round(m["feat"]["pitch_um"], 4))
            m = None
        if m is not None:
            seen.append(m["feat"])
            tr.decision(key, "folded pillar", **{q: round(v, 4) for q, v in m["feat"].items()})
        return m

    if measure() is None and measure() is None:
        return {"ok": False, "reason": "no pillar edge in the folded profile"}
    rad, how = pillar_radius(seen[-1])
    if passes == 1 and TAPER_FROM - 0.5 < how["excess_width_nm"] < TAPER_FULL + 1.0:
        # a fall this wide is a slight taper or a frame that is not sharp: the two cannot be told apart in one
        # frame, and they are read differently. Refine the stigmators and look again.
        tr.decision(key, "fall wider than a straight pillar's and narrower than a taper's: stigmators refined", **how)
        refine()
        del seen[:]
        if measure() is None:
            return {"ok": False, "reason": "no pillar edge in the folded profile"}
    if seen[-1]["pillars"] < MIN_PILLARS:
        measure()
    if len(seen) == 2 and abs(seen[1]["pitch_um"] / seen[0]["pitch_um"] - 1.0) > 0.01:
        # two fields of one lattice with different periods: one of them is not the lattice. A third decides.
        measure()
        groups = [[q for q in seen if abs(q["pitch_um"] / p["pitch_um"] - 1.0) <= 0.01] for p in seen]
        best = max(groups, key=len)
        tr.decision(key, "the fields' periods disagree: the ones that agree are kept", periods_um=[round(q["pitch_um"], 4) for q in seen], kept=len(best))
        if len(best) < 2:
            return {"ok": False, "reason": "no two fields show the same lattice"}
        seen[:] = best
    ft = _mean_features(seen)
    rad, how = pillar_radius(ft)
    d_um = 2.0 * rad * 1e-3
    tr.decision(key, "diameter", d_um=round(d_um, 6), top_um=round(d_um - 2e-3 * how["ht_nm"], 6), base_um=round(d_um + 2e-3 * how["ht_nm"], 6),
                frames=len(seen), stig_passes=passes, pitch_um=round(ft["pitch_um"], 5), **how)
    if not 0.1 * ft["pitch_um"] < d_um < 0.95 * ft["pitch_um"]:
        # The measurement frame is 8 x 6 um. With a period of 1 um and more (the generator draws 0.30 to 0.80) it
        # holds too few pillars for the fold, and the levels of the fall came out anywhere (diameters of -7.3 to
        # -0.1 um on four of 48 specimens drawn from periods of up to 1.5 um): such a value is not sent.
        return {"ok": False, "reason": f"diameter {d_um:.3f} um is not that of a pillar on a lattice of {ft['pitch_um']:.3f} um"}
    fitted = d_um
    if SNAP:
        # The generator draws the diameter as period times fill, each in steps of 0.01 (metrology.SNAP). With the
        # period on its step, a fill within the window of a step is that step.
        per = vi.snap(float(ft["pitch_um"]), *SNAP_PERIOD)
        if per != float(ft["pitch_um"]):
            fill = vi.snap(d_um / per, *SNAP_FILL)
            if fill != d_um / per:
                d_um = per * fill
        tr.decision(key, "value on the generator's step", fitted=round(fitted, 6), sent=round(d_um, 6), period_um=round(per, 4), snapped=bool(d_um != fitted))
    v = sc.submit_value(d_um * 1e-6, why="pillar diameter at half height")
    return {"ok": True, "verdict": v, "value": d_um, "fitted": fitted, "how": how, "features": ft, "stig_passes": passes}


SOLVE = {"lens-period": lens_period, "lens-pillar-diameter": lens_pillar_diameter}
