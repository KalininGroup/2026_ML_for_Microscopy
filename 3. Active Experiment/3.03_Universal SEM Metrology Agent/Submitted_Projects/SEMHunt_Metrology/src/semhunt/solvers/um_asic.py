"""Measurements on the mixed-signal ASIC: the side of a bond pad, and the track width of M1 to M4 in the stepped
passivation window (tasks.METROLOGY keys asic-pad, asic-m1-width .. asic-m4-width).

Layout used (public simulator page, ``buildASIC``; fixed, not drawn from the seed): the stepped window of
``_asic.py`` (x 300..540 um, five bands of 48 um, M1 at the left; M1 and M3 run along x, M2 and M4 along z), and the
pad ring: pads on a row whose outer edges are at z = -560 um, one of them within 70 um of x = 0; the passivation is
open over each pad except for a border of 4 um, under which the pad's metal continues.

Track widths. One routine for the four levels (``track_width``):
  1. the column is aligned at the M3 | M4 boundary of the window, which has lines in both directions, and its
     astigmatism is corrected there on three secondary-electron frames (slender beam, magnification 4000);
  2. two backscatter frames of the level's band, scan turned by 2 degrees, one a known distance above focus and one
     as far below it (a beam disc of 0.8 px), side by side along the tracks; every pixel is binned along the tracks'
     normal in quarter pixels (``across``);
  3. each track is read between the steepest points of its two edges; the answer is the mean over the tracks of
     both frames.
Why backscatter: its image of a track is a step in material contrast (aluminum on oxide) with a weak edge signal,
and the steepest point of that step is the wall. Measured minus true width on the local page: mean within 0.1 nm, sd
0.1 nm, largest 0.3 nm, for every level, with no dependence on width, space, passivation thickness, level or
magnification (6000 to 14000) that could be seen. So NO offset is applied. (With the secondary-electron detector
the bright rim inside each edge moves the steepest point, and the rims of a 0.14 um track merge.) The pitch comes
out of the same frames to 0.01 nm, but a width from the pitch needs the share of the pitch that is metal, which is
read at the same edges: it brings nothing the direct width does not have. Why out of focus: see ``track_width``.

Bond pad (``pad_size``): the pad's metal under the passivation shows in a backscatter frame at 30 kV (electron
range 9 um against 1.2 to 1.8 um of nitride) as a sharp step at the buried edge, 4 um outside the opening's edge
(at 5 kV only the opening shows). Survey at magnification 400, then three frames of one pad with the scan turned by
2 degrees; each of the four buried edges is read on three stretches of its length by balancing areas about the step
(``step_balance``). The answer is the distance between the two edges that run along the image's columns; the other
pair, which the frame's line noise blurs more, has to agree. Measured minus true side: within 0.07 um, mean 0.
"""
from __future__ import annotations

import math
import os

import numpy as np
from scipy import ndimage as ndi

from .. import physics as ph
from ..scope import Frame, Scope
from . import _asic as A
from . import _soimems as so

SROT_DEG = float(os.environ.get("SEMHUNT_ASIC_SROT", "2.0"))     # scan rotation of every measuring frame
WD_SLENDER, SPOT = 0.030, 1.0                                    # alpha 0.0011 rad: astigmatism 0.05 blurs by 8 nm
Z_VIEW = 100.0                                                   # um; away from the window's walls and from both flaws

# level: lines along, band center x [um], top of the lines above the substrate [um], magnification of the measuring
# frames, and the generator's range of width [um] (used only to refuse a reading far outside it)
LEVELS = {
    "m1": dict(along="x", x=A.WIN_X0 + 0.5 * A.BAND_W, y=1.26, mag=10000.0, w=(0.14, 0.30)),
    "m2": dict(along="z", x=A.WIN_X0 + 1.5 * A.BAND_W, y=1.96, mag=10000.0, w=(0.14, 0.30)),
    "m3": dict(along="x", x=A.WIN_X0 + 2.5 * A.BAND_W, y=A.M3_TOP, mag=6000.0, w=(0.30, 0.60)),
    "m4": dict(along="z", x=A.WIN_X0 + 3.5 * A.BAND_W, y=A.M4_TOP, mag=5500.0, w=(0.60, 1.20)),
}
STIG_SITES = ((A.M4_X0 + 0.5, 4.0), (A.M3_X0 + 0.5, 2.0))        # band boundaries: lines along x and along z in one view
STIG_MAG, STIG_DWELL = 4000.0, 3e-6
WIDTH_DWELL = float(os.environ.get("SEMHUNT_ASIC_DWELL", "1e-5"))
# The measuring frames are taken out of focus by the distance that makes the beam a disc of BLUR_PX pixels radius,
# once above and once below the tracks' top (see ``track_width`` for why).
BLUR_PX = float(os.environ.get("SEMHUNT_ASIC_BLUR_PX", "0.8"))
EDGE_SMOOTH_PX = 0.3          # Gaussian smoothing of the profile across before its gradient is taken [px]
# Width of an edge (10 % to 90 %) above which the astigmatism correction is repeated [px].
SPREAD_MAX_PX = float(os.environ.get("SEMHUNT_ASIC_SPREAD_PX", "3.0"))
PAIR_MAX_PX = 0.06            # the two frames' widths may differ by this much [px]; beyond it a third frame decides


# ---- a profile across parallel lines, from a frame whose scan is turned by a small angle --------------------------------

def across(img: np.ndarray, slope: float, over: int = 4, cols=None) -> tuple[np.ndarray, float]:
    """Mean brightness against the coordinate across lines that run along the rows of ``img`` with ``slope``
    [rows per column]: every pixel is binned on v - slope * (u - center) in steps of 1 / ``over`` px. The bins at
    both ends that the slanted strip does not fill are left out. Returns the profile and the coordinate [px] of
    its first bin's center.

    The renderer samples the scene at pixel centers, so a frame with the lines along the rows places an edge
    within half a pixel only; turned by 2 degrees an edge crosses a row every 29 columns and the bins sample it
    evenly."""
    H, W = img.shape
    uu = np.arange(W, dtype=np.float64) - (W / 2.0 - 0.5)
    if cols is not None:
        img, uu = img[:, cols], uu[cols]
    sv = np.arange(H, dtype=np.float64)[:, None] - slope * uu[None, :]
    lo = float(sv.min())
    b = np.floor((sv - lo) * over).astype(np.int64).ravel()
    n = np.bincount(b)
    raw = np.bincount(b, np.asarray(img, np.float64).ravel()) / np.maximum(n, 1)
    full = n >= 0.9 * np.median(n)
    i0, i1 = np.nonzero(full)[0][[0, -1]]
    return raw[i0:i1 + 1], lo + (i0 + 0.5) / over


def _edge_energy(img: np.ndarray, slope: float) -> float:
    p, _ = across(img, slope, over=2, cols=slice(None, None, 4))
    g = np.diff(ndi.gaussian_filter1d(p, 2.0))
    return float((g * g).sum())


def slant_of(img: np.ndarray, angle: float) -> tuple[float, float]:
    """Slope of lines along the rows of ``img`` in a frame whose scan is turned by ``angle`` [rad]: +tan or -tan of
    it, whichever gives the sharper profile across. Second value: how much sharper (ratio of the gradient energies;
    near 1 means the frame holds no lines along the rows)."""
    t = math.tan(angle)
    ep, em = _edge_energy(img, t), _edge_energy(img, -t)
    return (t, ep / max(em, 1e-12)) if ep >= em else (-t, em / max(ep, 1e-12))


def _crossing(y: np.ndarray, level: float) -> float | None:
    """Mean position [samples] of the crossings of ``level`` by y (linear between samples)."""
    seg = y - level
    k = np.nonzero((seg[:-1] <= 0) != (seg[1:] <= 0))[0]
    if len(k) == 0:
        return None
    return float(np.mean(k + seg[k] / (seg[k] - seg[k + 1])))


def edge_positions(prof: np.ndarray, step: float, pix: float) -> tuple[list[dict], dict]:
    """Edges of a two-level profile across lines. ``step``: um per bin of the profile, ``pix``: um per pixel of the
    frame. Returns the edges (``x`` [um from the first bin], ``sign`` +1 rising) and ``spread_px``, the 10 % to 90 %
    width of the mean edge.

    An edge is found coarsely where the profile, smoothed over a pixel, crosses the middle of its two levels, and
    placed at the steepest point within 1.5 px of that (profile smoothed over EDGE_SMOOTH_PX only; parabola through
    the three samples at the gradient's extremum)."""
    y = prof.astype(np.float64)
    k = pix / step                                            # bins per pixel
    coarse = ndi.gaussian_filter1d(y, max(k, 1.0))
    lo, hi = np.percentile(coarse, (15, 85))
    lev = 0.5 * (lo + hi)
    on = coarse > lev
    g = np.gradient(ndi.gaussian_filter1d(y, max(EDGE_SMOOTH_PX * k, 0.5)))
    r, n2 = int(round(1.5 * k)), int(round(4.0 * k))
    t = np.arange(-n2, n2 + 1)
    out, segs = [], []
    for i in np.nonzero(on[1:] != on[:-1])[0]:
        sgn = 1 if on[i + 1] else -1
        c = int(round(i + (lev - coarse[i]) / (coarse[i + 1] - coarse[i])))
        a, b = c - r, c + r
        if a < 1 or b > len(g) - 2:
            continue
        gg = g * sgn
        j = a + int(np.argmax(gg[a:b + 1]))
        d = gg[j - 1] - 2 * gg[j] + gg[j + 1]
        out.append({"x": (j + (0.5 * (gg[j - 1] - gg[j + 1]) / d if d < 0 else 0.0)) * step, "sign": sgn})
        if j - n2 >= 0 and j + n2 < len(y):
            segs.append(y[j + sgn * t])                       # outer side at t < 0
    spread = float("nan")
    if len(segs) >= 3:
        m = np.median(np.stack(segs), axis=0)
        q = int(round(2.5 * k))
        l_out, l_in = float(m[:n2 - q + 1].mean()), float(m[n2 + q:].mean())
        if l_in > l_out:
            x10, x90 = _crossing(m, l_out + 0.1 * (l_in - l_out)), _crossing(m, l_out + 0.9 * (l_in - l_out))
            if x10 is not None and x90 is not None:
                spread = abs(x90 - x10) / k
    return out, {"spread_px": spread}


def grating(prof: np.ndarray, step: float, pix: float, w_um: tuple[float, float]) -> dict | None:
    """The lines of a grating profile: each whole line between a rising and the next falling edge. Returns the mean
    width over the lines that agree with the others, the pitch (line fitted through the edges against the line
    number, in which any offset of the edges cancels) and the edges' spread. None when the profile is not a grating
    of lines of a plausible width (0.6 to 1.5 times the range given)."""
    e, info = edge_positions(prof, step, pix)
    pairs = [(e[k], e[k + 1]) for k in range(len(e) - 1) if e[k]["sign"] == 1 and e[k + 1]["sign"] == -1]
    if len(pairs) < 3:
        return None
    a = np.array([p[0]["x"] for p in pairs])
    b = np.array([p[1]["x"] for p in pairs])
    w = b - a
    ok = (w > 0.6 * w_um[0]) & (w < 1.5 * w_um[1])
    if ok.sum() < 3:
        return None
    med = float(np.median(w[ok]))
    sd = float(1.4826 * np.median(np.abs(w[ok] - med)))
    keep = ok & (np.abs(w - med) <= max(5.0 * sd, 0.004))          # a line with a mark on an edge is left out
    c = 0.5 * (a + b)[keep]
    d = np.diff(c)
    p0 = float(np.median(d[d < 1.6 * np.median(d)])) if len(d) else float("nan")
    pitch = float("nan")
    if np.isfinite(p0) and p0 > 0:
        i = np.round((c - c[0]) / p0)
        if len(np.unique(i)) >= 3:
            pitch = float(0.5 * (np.polyfit(i, a[keep], 1)[0] + np.polyfit(i, b[keep], 1)[0]))
    return {"w": float(w[keep].mean()), "sd": float(w[keep].std()), "n": int(keep.sum()), "seen": int(len(w)), "pitch": pitch,
            "median": med, **info}


DEBUG = os.environ.get("SEMHUNT_ASIC_DEBUG", "0") == "1"
LAST: dict = {}                    # with SEMHUNT_ASIC_DEBUG=1: the profiles across of the last run (calibration scripts read them)


def lines_in(f: Frame, along: str, w_um: tuple[float, float]) -> dict | None:
    """``grating`` of a frame taken with the scan turned by SROT_DEG; ``along``: "x" lines along the image rows
    (M1, M3), "z" along the columns (M2, M4)."""
    img = f.img if along == "x" else f.img.T
    slope, gain = slant_of(img, math.radians(SROT_DEG))
    prof, _ = across(img, slope)
    step = f.pix / math.sqrt(1.0 + slope * slope) / 4.0
    if DEBUG:
        LAST.setdefault("profs", []).append(dict(prof=prof.copy(), step=step, pix=f.pix))
    g = grating(prof, step, f.pix, w_um)
    if g is not None:
        g.update(slope=slope, slant_gain=gain, pix=f.pix)
    return g


# ---- track widths ------------------------------------------------------------------------------------------------------

def _stigmate(sc: Scope, tr, key: str, sites=STIG_SITES, first: bool = True) -> dict:
    """Astigmatism from three secondary-electron frames at a band boundary of the window. The first call also
    aligns the column there. Returns the stigmator setting for the next write ({} when no fit could be made)."""
    st = {}
    for i, (x, y) in enumerate(sites):
        hv = sc.quiet_hv(STIG_MAG, SPOT, STIG_DWELL)
        if first and i == 0:
            sc.prepare(x, Z_VIEW, STIG_MAG, y=y, detector="etd", spot=SPOT, dwell=STIG_DWELL, wd=WD_SLENDER, hv=hv)
        else:
            sc.goto(x, Z_VIEW, mag=STIG_MAG, y=y, detector="etd", dwell=STIG_DWELL, hv=hv, srot=0.0, why="astigmatism: a band boundary")
        st = so.stigmate(sc, apply=False, why="astigmatism on lines in both directions")
        tr.decision(key, "stigmators", site=x, **{k: v for k, v in st.items() if k in ("ok", "set", "cost", "modes", "why_not")})
        if st.get("ok"):
            return dict(st["set"])
    return {}


def width_frame(sc: Scope, level: str, side: float, blur_px: float, stig: dict, mag: float | None = None) -> tuple[dict | None, Frame]:
    """One measuring frame of a level's tracks: backscatter, scan turned by SROT_DEG, out of focus by the distance
    that makes the beam a disc of ``blur_px`` pixels (above the tracks' top for ``side`` +1, below for -1), and
    beside the band's center along the tracks on that side (other stretches of the same tracks)."""
    L = LEVELS[level]
    mag = float(mag or L["mag"])
    pix0 = ph.DISPLAY_W_M / mag / ph.IMG_W * 1e6
    defocus = side * blur_px * pix0 / ph.alpha_rad(SPOT, WD_SLENDER)       # um
    half = side * 0.26 * pix0 * (ph.IMG_W if L["along"] == "x" else ph.IMG_H)
    x, z = (L["x"] + half, Z_VIEW) if L["along"] == "x" else (L["x"], Z_VIEW + half)
    hv = sc.quiet_hv(mag, SPOT, WIDTH_DWELL)
    sc.goto(x, z, mag=mag, y=L["y"] + defocus, detector="bse", dwell=WIDTH_DWELL, hv=hv, srot=math.radians(SROT_DEG),
            why=f"{level.upper()} tracks, backscatter, scan turned {SROT_DEG:g} deg, {defocus:+.1f} um out of focus", **stig)
    f = sc.grab(f"{level.upper()} tracks")
    g = lines_in(f, L["along"], L["w"])
    if g is not None:
        g.update(defocus_um=defocus, hv=hv)
    return g, f


def track_width(sc: Scope, ch: dict, level: str) -> dict:
    """Width of a track of one metal level of the stepped window.

    Why the frames are taken out of focus. The instrument's image is the scene sampled at pixel centers and then
    spread by the beam: each pixel is a mean over taps that fall on its own sample or on a neighbor's, and how
    they fall depends on the beam's radius AT THAT PIXEL'S HEIGHT; below a third of a pixel the instrument switches
    to a fixed pattern of four taps. In focus and with the astigmatism nearly canceled the radius is near that
    switch: the top of a track can be on one side of it and the floor on the other, or the four taps straddle two
    samples, and a wall then shows in the profile across as two steps a pixel apart, differently at the two edges of
    a track (seen at 6000 x in focus: +1 px and -0.4 px on an M1 width, 7 % and 4 %). A known defocus that makes the
    beam a disc of BLUR_PX pixels puts every pixel far from the switch and gives both edges the same spread. What
    is left is the difference of the disc between top and floor (0.36 or 0.85 um of height against 9 to 17 um of
    defocus), which changes sign with the defocus: one frame above and one below focus, and the mean. Should the
    two disagree by more than PAIR_MAX_PX, a third frame is taken and the two closest are used."""
    key = f"asic-{level}-width"
    tr = sc.t.trace
    stig = _stigmate(sc, tr, key)
    got, f = [], None

    def take(side: float, blur: float, note: str = "") -> None:
        nonlocal f
        g, f = width_frame(sc, level, side, blur, stig)
        tr.decision(key, "tracks" + note, **({k: (round(v, 5) if isinstance(v, float) else v) for k, v in g.items()} if g else {"found": False}))
        if g is not None:
            got.append(g)

    for attempt in range(2):
        got = []
        take(1.0, BLUR_PX)
        take(-1.0, BLUR_PX)
        blurred = len(got) < 2 or not all(np.isfinite(g["spread_px"]) and g["spread_px"] <= SPREAD_MAX_PX for g in got)
        if not blurred or attempt == 1:
            break
        # blurred, or no grating: the astigmatism correction once more, starting from the setting in use
        stig = _stigmate(sc, tr, key, first=False) or stig
    if not got:
        return {"ok": False, "reason": f"no {level.upper()} tracks found in the band"}
    if len(got) == 2 and abs(got[0]["w"] - got[1]["w"]) > PAIR_MAX_PX * got[0]["pix"]:
        take(1.0, 1.5 * BLUR_PX, ", third frame (the two disagree)")
    ws = sorted(g["w"] for g in got)
    if len(ws) == 3:
        ws = ws[:2] if ws[1] - ws[0] <= ws[2] - ws[1] else ws[1:]
    w = float(np.mean(ws))
    pitch = float(np.nanmean([g["pitch"] for g in got]))
    tr.decision(key, "width", width_um=round(w, 5), each_um=[round(g["w"], 5) for g in got], pitch_um=round(pitch, 5), tracks=[g["n"] for g in got],
                spread_px=[round(g["spread_px"], 3) for g in got])
    w = _on_step(tr, f"asic-{level}-width", w, SNAP_UM[level])
    v = sc.submit_value(w * 1e-6, why=f"{level.upper()} track width")
    return {"ok": True, "verdict": v, "value": w, "each": [g["w"] for g in got], "pitch": pitch, "tracks": [g["n"] for g in got],
            "sharp": [g["spread_px"] for g in got], "spread": [g["sd"] for g in got], "frame": f}


# ---- bond pad ----------------------------------------------------------------------------------------------------------

PAD_ROW_Z = -515.0                 # um; the pads' row: their outer edge is at z = -560, their side 60 to 90 um
PAD_UM = (45.0, 110.0)             # a bright square of this side in the survey is a pad
PAD_HV = 30000.0
PAD_SURVEY_MAG = 400.0
PAD_MARGIN_UM = 14.0               # passivation in view beyond each buried edge
PAD_FRAMES = int(os.environ.get("SEMHUNT_ASIC_PAD_FRAMES", "3"))
PAD_FIT_UM = 1.0                   # a buried edge is read on this much of the profile to either side (the opening's edge is 4 um inside)
PAD_CORE_UM = 0.3                  # and the edge itself lies within this much of the middle
STRAP_HALF_UM = 7.0                # the M4 strap (8 um wide) leaves the pad's inner side at its middle
PAD_ALONG = 0.75                   # an edge is read over this share of its length, about its middle
PAD_STRIPS = 3                     # in so many separate stretches
PAD_SCATTER_UM = 0.8               # the stretches of an edge lie within this of each other
PAD_AGREE_UM = 0.8                 # and the two sides of the square within this
PAD_OPENING_IN_UM = 9.15           # the opening's two edges (their steepest points) lie this much inside the buried ones, together
PAD_BIAS_UM = float(os.environ.get("SEMHUNT_ASIC_PAD_BIAS", "0.0"))   # measured minus true side, calibrated [um]


def _quiet_dwell(sc: Scope, mag: float, hv: float = PAD_HV) -> float:
    """Longest dwell that does not charge the passivation at ``hv`` (backscatter at 30 kV, smallest spot)."""
    return next((d for d in (3e-6, 2e-6, 1.5e-6, 1e-6, 7e-7, 5e-7, 3e-7, 2e-7, 1e-7) if ph.charge_free_hv(sc.insulation, SPOT, d, mag, hv) >= hv), 1e-7)


PAD_UM_WIDE = (25.0, 200.0)


def find_pads(f: Frame, lim: tuple[float, float] | None = None) -> list[dict]:
    """Pads in a survey frame: bright squares of 45 to 110 um that lie wholly inside the frame, nearest the center
    first (x, z of the center and the side, um; good to a pixel or two)."""
    img = ndi.gaussian_filter(f.img.astype(np.float32), 2.0)
    bg = float(np.median(img))
    hi = float(np.percentile(img, 99.5))
    if hi - bg <= 0:
        return []
    mask = img > bg + 0.3 * (hi - bg)
    lim = lim or PAD_UM
    mask = so.open_square(mask, max(int(round(min(20.0, 0.45 * lim[0]) / f.pix)), 3))          # straps and the seal ring (8 um wide) go
    lab, n = ndi.label(mask)
    out = []
    H, W = mask.shape
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        v0, v1, u0, u1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        hh, ww = (v1 - v0) * f.pix, (u1 - u0) * f.pix
        if u0 <= 2 or v0 <= 2 or u1 >= W - 2 or v1 >= H - 2:
            continue
        if not (lim[0] < hh < lim[1] and lim[0] < ww < lim[1] and abs(hh - ww) < 0.15 * max(hh, ww)):
            continue
        x, z = f.xz(0.5 * (u0 + u1 - 1), 0.5 * (v0 + v1 - 1))
        out.append({"x": float(x), "z": float(z), "side": float(0.5 * (hh + ww)), "fill": float((lab[sl] == k).mean())})
    out.sort(key=lambda p: math.hypot(p["x"] + f.sx, p["z"] + f.sy))
    return out


def step_balance(x: np.ndarray, y: np.ndarray, e0: float, half: float = PAD_FIT_UM, margin: float = PAD_CORE_UM) -> dict | None:
    """A step on sloping ground near e0 in profile y(x) (x evenly spaced; the step rises toward larger x). A line
    is fitted to each side, ``margin`` to ``half`` from the step; the step is put where it has the same area under
    it, between the two lines and within ``margin``, as the profile. Repeated about each answer until it stays.
    Continuous in the data and in the answer (the profile is interpolated between its samples): no search that could
    wander, no grid to snap to. Returns e, the step's height there and ``width``, the 10 % to 90 % width of the
    profile between the two lines."""
    dx = abs(float(x[1] - x[0]))
    tc = np.linspace(-margin, margin, 2 * int(math.ceil(2.0 * margin / dx)) + 1)      # the middle, on its own fine grid
    wts = np.full(len(tc), tc[1] - tc[0])
    wts[0] = wts[-1] = 0.5 * (tc[1] - tc[0])
    e, out = float(e0), None
    for _ in range(8):
        t = x - e
        lo, hi = (t >= -half) & (t <= -margin), (t >= margin) & (t <= half)
        if lo.sum() < 6 or hi.sum() < 6:
            return None
        f1, f0 = np.polyfit(t[lo], y[lo], 1)
        g1, g0 = np.polyfit(t[hi], y[hi], 1)
        d0, d1 = g0 - f0, g1 - f1
        if d0 <= 0:
            return None
        yc = np.interp(e + tc, x, y)                            # the profile between the samples: continuous in e
        area = float((wts * (yc - (f0 + f1 * tc))).sum())
        q = margin - area / d0
        for _ in range(3):
            q += (d0 * (margin - q) + 0.5 * d1 * (margin * margin - q * q) - area) / max(d0 + d1 * q, 0.2 * d0)
        q = float(np.clip(q, -margin, margin))
        norm = ndi.gaussian_filter1d((yc - (f0 + f1 * tc)) / np.maximum(d0 + d1 * tc, 1e-9), 2.0)
        c10, c90 = _crossing(norm, 0.1), _crossing(norm, 0.9)
        e = e + q
        out = {"e": float(e), "height": float(d0 + d1 * q), "width": abs(c90 - c10) * (tc[1] - tc[0]) if c10 is not None and c90 is not None else float("nan"),
               "moved": float(e - e0), "last": q}
        if abs(q) < 0.002:
            break
    return out if out is not None and abs(out["last"]) < 0.25 * margin else None


def _pad_edge(xi: np.ndarray, prof: np.ndarray, guess: float, step: float) -> dict | None:
    """One buried edge in a profile across it. ``xi`` [um] grows INTO the pad; ``guess``: where the survey put the
    pad's outline (within 1.5 um of the buried edge, or else at the opening's edge 4 um further in).

    Coarse: coming from outside, the first place where the profile (smoothed over 0.3 um) has risen by 35 % of the
    way from the passivation outside to the level just inside the outline. Fine: ``step_balance`` there."""
    if xi[0] > xi[-1]:
        xi, prof = xi[::-1], prof[::-1]
    outside = (xi > guess - 9.5) & (xi < guess - 5.5)
    inside = (xi > guess + 0.8) & (xi < guess + 2.4)
    if outside.sum() < 8 or inside.sum() < 8:
        return None
    l_out, l_in = float(np.median(prof[outside])), float(np.median(prof[inside]))
    if l_in - l_out <= 0:
        return None
    sm = ndi.gaussian_filter1d(prof, 0.3 / step)
    idx = np.nonzero((xi > guess - 5.5) & (xi < guess + 2.4))[0]
    above = sm[idx] > l_out + 0.35 * (l_in - l_out)
    if not above.any() or above[0]:
        return None
    e0 = float(xi[idx[int(np.argmax(above))]])
    fit = step_balance(xi, prof, e0)
    if fit is None or abs(fit["moved"]) > 1.0:
        return None
    # the opening's edge: the strongest rise 2.5 to 5.5 um inside the buried edge
    g = np.gradient(ndi.gaussian_filter1d(prof, 0.15 / step))
    m = (xi > fit["e"] + 2.5) & (xi < fit["e"] + 5.5)
    fit["opening"] = float(xi[m][np.argmax(g[m])]) if m.sum() > 3 else None
    return fit


def pad_edges(img: np.ndarray, pix: float, slope_x: float, slope_z: float, cu: float, cv: float, side: float, strips: int = PAD_STRIPS) -> dict:
    """The four buried edges of a pad centered near pixel (cu, cv) with a side near ``side`` [um], in a frame whose
    scan is turned (slopes of lines along the rows and along the columns as ``slant_of`` gives them).

    Each edge is read on ``strips`` stretches of its length separately (pixels binned along the edge's normal in
    quarter pixels, then ``_pad_edge``), and the median of the stretches is kept: a particle, a crack or a probe
    mark on one stretch does not move it. Positions are in um across, from the pad's center line."""
    out = {}
    h_px = 0.5 * side / pix
    for name, im, slope, c_along, c_across in (("z", img, slope_x, cu, cv), ("x", img.T, slope_z, cv, cu)):
        H, W = im.shape
        cosine = 1.0 / math.sqrt(1.0 + slope * slope)
        step = pix * cosine / 4.0
        res = {}
        bounds = np.linspace(c_along - PAD_ALONG * h_px, c_along + PAD_ALONG * h_px, strips + 1)
        for which, inward in (("lo", 1), ("hi", -1)):
            es, ops, wid = [], [], []
            for a0, a1 in zip(bounds[:-1], bounds[1:]):
                cols = np.arange(max(int(round(a0)), 0), min(int(round(a1)), W))
                if name == "z" and which == "hi":                # the strap leaves this side at its middle
                    cols = cols[np.abs(cols - c_along) > STRAP_HALF_UM / pix]
                if len(cols) < 24:
                    continue
                prof, v0 = across(im, slope, cols=cols)
                # coordinate across [um] from the pad's center line (the strip is binned about the frame's center column)
                x = ((v0 + np.arange(len(prof)) / 4.0) - (c_across - slope * (c_along - (W / 2.0 - 0.5)))) * pix * cosine
                fit = _pad_edge(x * inward, prof, -0.5 * side, step)
                if fit is None:
                    continue
                es.append(fit["e"] * inward)
                wid.append(fit["width"])
                if fit["opening"] is not None:
                    ops.append(fit["opening"] * inward)
            if es:
                res[which] = {"e": float(np.median(es)), "each": [round(float(q), 4) for q in es], "width": float(np.nanmedian(wid)) if np.isfinite(wid).any() else float("nan"),
                              "opening": float(np.median(ops)) if ops else None}
        out[name] = res
    return out


def pad_size(sc: Scope, ch: dict) -> dict:
    """Full side of a bond pad, with the metal under the passivation (see the module's text)."""
    key, tr = "asic-pad", sc.t.trace
    dwell = _quiet_dwell(sc, PAD_SURVEY_MAG)
    sc.prepare(0.0, PAD_ROW_Z, PAD_SURVEY_MAG, y=8.0, detector="bse", spot=SPOT, dwell=dwell, wd=WD_SLENDER, hv=PAD_HV)
    f0 = sc.grab("survey of the pad row, 30 kV")
    pads = find_pads(f0)
    if not pads:
        f1 = f0
        sc.goto(0.0, PAD_ROW_Z, mag=300.0, dwell=_quiet_dwell(sc, 300.0), why="wider survey of the pad row")
        f0 = sc.grab("wider survey of the pad row")
        # then squares of any size from 25 to 200 um, in both surveys: a pad of 41 um (the generator draws 60 to
        # 90) was not found (seed 85025, drawn from a wider range)
        # (pads of 29 to 106 um: 80 of 80 read within 0.25 %). A pad fills its square, 0.93 or more of it in 104
        # surveys; the other squares the wide search met on layouts with merged pads filled 0.66 to 0.82 of theirs.
        pads = find_pads(f0) or [q for f_ in (f1, f0) for q in find_pads(f_, PAD_UM_WIDE) if q["fill"] >= 0.9]
    tr.decision(key, "pads in the survey", pads=[{k: round(v, 2) for k, v in p.items()} for p in pads[:4]], dwell=dwell)
    if not pads:
        return {"ok": False, "reason": "no pad found in the survey"}
    t = math.tan(math.radians(SROT_DEG))
    tried = []
    for p in pads[:2]:
        mag = float(np.clip(0.75 * 127000.0 / (p["side"] + 2 * PAD_MARGIN_UM), 500.0, 2000.0))
        dwell = _quiet_dwell(sc, mag)
        sc.goto(p["x"], p["z"], mag=mag, dwell=dwell, srot=math.radians(SROT_DEG), why=f"one pad, scan turned {SROT_DEG:g} deg")
        frames = [sc.grab(f"pad, frame {i + 1} of {PAD_FRAMES}") for i in range(PAD_FRAMES)]
        f = frames[0]
        img = np.mean([q.img for q in frames], axis=0)
        if DEBUG:
            LAST["pad"] = dict(img=img, pix=f.pix, sx=f.sx, sy=f.sy, survey=p, mag=mag)
        # which way the scan's turn slants the edges: the way in which the stretches of an edge line up
        best = None
        for sgn in (1.0, -1.0):
            E = pad_edges(img, f.pix, sgn * t, -sgn * t, f.cu, f.cv, p["side"])
            rng = [float(np.ptp(E[a][b]["each"])) for a in ("x", "z") for b in ("lo", "hi") if b in E.get(a, {}) and len(E[a][b]["each"]) > 1]
            # Edges whose stretches line up count first. Counting the edges that were read at all let the wrong
            # slant win when it read four edges, each 2 um out of line, and the right one read three within
            # 0.1 um (local specimen 134022: 62 um sent for a 61 um pad, as "not confirmed").
            score = (sum(r < PAD_SCATTER_UM for r in rng), len(rng), -float(np.mean(rng)) if rng else 0.0)
            if best is None or score > best[0]:
                best = (score, sgn, E)
        _, sgn, E = best
        sides, openings, scatter = {}, {}, {}
        for a in ("x", "z"):
            if "lo" in E[a] and "hi" in E[a]:
                sides[a] = E[a]["hi"]["e"] - E[a]["lo"]["e"] - PAD_BIAS_UM
                scatter[a] = max(float(np.ptp(E[a][b]["each"])) for b in ("lo", "hi"))
                if E[a]["lo"]["opening"] is not None and E[a]["hi"]["opening"] is not None:
                    openings[a] = E[a]["hi"]["opening"] - E[a]["lo"]["opening"]
        tr.decision(key, "buried edges", mag=round(mag, 1), dwell=dwell, pix=round(f.pix, 5), slant_sign=sgn, sides_um={k: round(v, 4) for k, v in sides.items()},
                    openings_um={k: round(v, 3) for k, v in openings.items()},
                    edges={a: {b: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in q.items()} for b, q in E[a].items()} for a in E})
        # A side is believed when its stretches line up, it lies where the survey saw the pad (the survey's outline
        # is the buried edge's, or else the opening's) and, where the opening was read too, the opening lies inside
        # it by what it should.
        good = {a: v for a, v in sides.items() if scatter[a] < PAD_SCATTER_UM and -1.0 < v - p["side"] < 11.0
                and (a not in openings or abs(v - openings[a] - PAD_OPENING_IN_UM) < 1.5)}
        tried.append((p, sides, openings))
        if not good:
            continue
        # The edges along the image's columns (the pad's x side) are the better read: the frame's noise runs along
        # its rows and averages out along a column. The z side confirms it.
        if "x" in good and "z" in good and abs(good["x"] - good["z"]) > PAD_AGREE_UM:
            tr.decision(key, "the two sides disagree", **{k: round(v, 4) for k, v in good.items()})
            continue
        side, how = (good["x"], "x side" + (", z agrees" if "z" in good else "")) if "x" in good else (good["z"], "z side")
        tr.decision(key, "side", side_um=round(side, 4), how=how, survey_um=round(p["side"], 2))
        side = _on_step(tr, "asic-pad", side, SNAP_UM["pad"])
        v = sc.submit_value(side * 1e-6, why="pad side")
        return {"ok": True, "verdict": v, "value": side, "how": how, "sides": sides, "openings": openings, "scatter": scatter, "frame": f}
    # no pad gave a side that could be believed: the best there is, said to be so
    for p, sides, openings in tried:
        if sides:
            side = float(sides.get("x", sides.get("z")))
            tr.decision(key, "side (not confirmed)", side_um=round(side, 4), survey_um=round(p["side"], 2))
            side = _on_step(tr, "asic-pad", side, SNAP_UM["pad"])
            v = sc.submit_value(side * 1e-6, why="pad side (edges not confirmed)")
            return {"ok": True, "verdict": v, "value": side, "how": "not confirmed", "sides": sides, "openings": openings, "frame": f}
    return {"ok": False, "reason": "no pad edge read"}


# The generator's steps (step, window; um), as metrology.SNAP_UM: the server's truths sit on them (HANDOFF 9.42).
SNAP_UM = {"m1": (0.01, 0.003), "m2": (0.01, 0.003), "m3": (0.01, 0.003), "m4": (0.02, 0.006), "pad": (1.0, 0.3)}


def _on_step(tr, key: str, um: float, step: tuple[float, float]) -> float:
    from .metrology import SNAP
    from .. import vision as vi
    if not SNAP:
        return um
    out = vi.snap(um, *step)
    tr.decision(key, "value on the generator's step", fitted=round(um, 5), sent=round(out, 5), snapped=bool(out != um))
    return out


SOLVE = {"asic-pad": pad_size,
         "asic-m1-width": lambda sc, ch: track_width(sc, ch, "m1"), "asic-m2-width": lambda sc, ch: track_width(sc, ch, "m2"),
         "asic-m3-width": lambda sc, ch: track_width(sc, ch, "m3"), "asic-m4-width": lambda sc, ch: track_width(sc, ch, "m4")}
