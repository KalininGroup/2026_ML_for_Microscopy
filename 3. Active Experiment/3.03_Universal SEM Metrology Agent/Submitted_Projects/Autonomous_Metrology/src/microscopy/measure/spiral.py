"""PIC spiral waveguide pitch (strategy um-pic-spiral-pitch.md; build-order package 8, spiral unwrap).

Along any ray from the centre of an Archimedean spiral the turns are exactly one pitch apart, so the solver measures
rays, not a radial average (which smears by one arm, strategy deviation 4).

1. Wide view: the heater is the brightest large rectangle; its centre is the first guess of the spiral centre
   (strategy: the centre lies within 10 um of the heater box centre). Centre the stage on it.
2. Measurement view of ~40 pitches. Sample rays every 2.5 deg in the upper and lower halves, starting past the heater
   (which hides the spiral where it lies on top), with 5 px of transverse averaging.
3. Pitch guess p0: peak of the mean power spectrum of the rays (each ray's phase differs, so spectra, not profiles,
   are averaged).
4. Centre: each ray's fundamental phase phi(theta) winds once per turn; a centre error delta adds 2 pi (delta . u)/p.
   Grid-search delta (+-1.5 p) and the handedness for the most coherent sum (the strategy's arm-phase test), then
   re-sample the rays from the corrected centre. Twice.
5. Pitch: Fourier-harmonic period of every ray (opm.fourier_period), median.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from microscopy import trace
from microscopy.instrument import Instrument
from microscopy.measure import opm
from microscopy.types import Result


def _api():
    from microscopy import measure as m

    return m


def heater_box(img: np.ndarray) -> tuple[float, float, float] | None:
    """(cx, cy, half-height) in px of the heater: the largest bright bar (aspect >= 3), threshold ladder 75/60/45 %.

    Brightness alone is not enough: on fake seed 7 a dust disc in the frame corner was the largest region above 75 %.
    """
    a = ndimage.gaussian_filter(opm.as_float(img), 2.0)
    bg, top = np.percentile(a, 20), np.percentile(a, 99.7)
    for frac in (0.75, 0.6, 0.45):
        lab, _ = ndimage.label(a > bg + frac * (top - bg))
        best = None
        for k, sl in enumerate(ndimage.find_objects(lab), start=1):
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            area = int(np.sum(lab[sl] == k))
            if area < 500 or max(h, w) < 3 * min(h, w) or area < 0.6 * h * w:
                continue
            if best is None or area > best[0]:
                best = (area, sl)
        if best is not None:
            sl = best[1]
            return ((sl[1].start + sl[1].stop - 1) / 2, (sl[0].start + sl[0].stop - 1) / 2,
                    (sl[0].stop - sl[0].start) / 2)
    return None


def _rays(a: np.ndarray, cx: float, cy: float, r_lo: np.ndarray, thetas: np.ndarray) -> list[tuple[float, np.ndarray]]:
    h, w = a.shape
    out = []
    for th, r0 in zip(thetas, r_lo, strict=True):
        u = np.array([math.cos(th), math.sin(th)])
        n = np.array([-u[1], u[0]])
        # distance to the frame edge along u
        lims = []
        for c, d, size in ((cx, u[0], w), (cy, u[1], h)):
            if abs(d) > 1e-9:
                lims.append(((size - 3 - c) / d) if d > 0 else ((2 - c) / d))
        r1 = min(lims)
        if r1 - r0 < 40:
            continue
        r = np.arange(r0, r1)
        prof = np.zeros_like(r)
        for t in (-2, -1, 0, 1, 2):
            xs, ys = cx + r * u[0] + t * n[0], cy + r * u[1] + t * n[1]
            prof += ndimage.map_coordinates(a, [ys, xs], order=1, mode="nearest")
        out.append((float(th), prof / 5, r))
    return out


def _p0(rays, min_px: float, max_px: float) -> float | None:
    nfft = 8192
    acc = None
    for _, f, _ in rays:
        g = (f - f.mean()) * np.hanning(f.size)
        pw = np.abs(np.fft.rfft(g, nfft)) ** 2
        acc = pw if acc is None else acc + pw
    if acc is None:
        return None
    fr = np.fft.rfftfreq(nfft)
    band = (fr >= 1 / max_px) & (fr <= 1 / min_px)
    if not band.any():
        return None
    k = np.flatnonzero(band)[np.argmax(acc[band])]
    return float(1 / fr[k])


def _centre_offset(rays, p: float) -> tuple[float, float, int, float]:
    th = np.array([t for t, _, _ in rays])
    phi = np.array([np.angle(np.sum((f - f.mean()) * np.exp(-2j * np.pi * r / p))) for _, f, r in rays])
    d = np.linspace(-1.5 * p, 1.5 * p, 61)
    DX, DY = np.meshgrid(d, d)
    best = (0.0, 0.0, 1, -1.0)
    for hand in (1, -1):
        z = np.exp(1j * (-phi - hand * th))  # constant for the true centre and handedness
        proj = np.cos(th)[None, None, :] * DX[..., None] + np.sin(th)[None, None, :] * DY[..., None]
        coh = np.abs(np.sum(z[None, None, :] * np.exp(-2j * np.pi * proj / p), axis=2)) / len(th)
        i = np.unravel_index(np.argmax(coh), coh.shape)
        if coh[i] > best[3]:
            best = (float(DX[i]), float(DY[i]), hand, float(coh[i]))
    return best


# ---- turn bundle under a meander heater (live layout) ----------------------------------------------------------------
# Scored run 2026-12-17: the heater is a meander of ~9 vertical strips covering the spiral, and the spiral shows as a
# bundle of thin bright turns in an annulus (r ~ 280-350 px at a 250 um view), seen through the meander's gaps.
# The rays above then read the meander (their spectra peak near its strips, 11-15 um) with coherence 0.2-0.3.
_COMB_SECTOR_DEG = 6  # sector width: a turn moves < 0.1 px across it, a 45 px centre error smears it < 5 px
_COMB_DILATE = 7  # px grown around the bright heater before masking: its edge halo reached 5-6 px on the live frames
_COMB_DOG = (1.5, 12.0)  # px band-pass: turns were ~4 px wide and 16 px apart; 12 px removes the charging gradient
_COMB_PROM = 5.0  # a turn's peak must stand this many MAD above the sector profile (live turns: 10-20)
_COMB_EDGE = 4  # px a peak must keep from a masked stretch: the fill under the mask bends the profile next to it
_COMB_PAIR = (5.0, 60.0)  # px between neighbouring turns: below 5 they do not resolve, above 60 fewer than 6 fit
_COMB_EVEN = 0.2  # pair spacings further than this from the median are not the same comb (2x = a missed turn)
_COMB_MIN_PAIRS = 24  # neighbouring-turn pairs kept over all 60 sectors (live spiral frames: 50-73; other views: up to 16)
_COMB_MAX_SPREAD = 0.08  # MAD of the pair spacings over the pitch; sub-pixel peak noise alone gave 0.03-0.05 live
_COMB_AC_DEG = 30  # window of the autocorrelation estimate: a one-arm turn moves pitch / 12 across it
_COMB_AC_HALF = 4.0  # pitches either side of the annulus' mid radius: the bundle (4-5 turns) and a margin
_COMB_RING = 2.0  # pairs must lie within this many pitches (MAD) of one circle: the turns form one annulus


def comb_frame(img: np.ndarray, pixel: float, centre: tuple[float, float] | None = None) -> dict:
    """Pitch of a bundle of concentric turns from radial profiles in 6 deg sectors, heater masked out.

    Per sector: sub-pixel peaks of the band-passed profile; neighbouring peaks with no masked stretch between them
    are one pitch apart. Pitch = median over all such pairs. The pairs' radii against the angle give the centre
    (circle fit), which is applied and the profiles taken again, twice.
    """
    from scipy import signal

    a = opm.as_float(img)
    a = a - np.median(a, axis=1)[:, None]  # whole-row streaks on live frames
    sm = ndimage.gaussian_filter(a, 2.0)
    bg, top = np.percentile(sm, 50), np.percentile(sm, 99.5)
    mask = ndimage.binary_dilation(sm > bg + 0.3 * (top - bg), iterations=_COMB_DILATE)  # 0.3: as find_square's mask
    if mask.mean() > 0.8:
        return {"ok": False, "why": "frame mostly bright"}
    b = np.where(mask, float(np.median(a[~mask])), a)
    hp = ndimage.gaussian_filter(b, _COMB_DOG[0]) - ndimage.gaussian_filter(b, _COMB_DOG[1])
    valid = (~mask).astype(float)
    # one noise level for the frame (per-sector MADs swing with how many turns and mask edges the sector holds);
    # a sector profile averages _COMB_SECTOR_DEG rays
    noise = 1.4826 * float(np.median(np.abs(hp[~mask] - np.median(hp[~mask])))) / math.sqrt(_COMB_SECTOR_DEG) + 1e-9
    h, w = a.shape
    cx, cy = centre if centre is not None else ((w - 1) / 2, (h - 1) / 2)
    th = np.deg2rad(np.arange(0.0, 360.0, 1.0))
    step = 0.5  # px along the ray
    r = np.arange(20.0, 0.62 * w, step)  # 20 px: skip the centre; 0.62 w: the frame's half diagonal
    nsec = _COMB_SECTOR_DEG
    edge = int(_COMB_EDGE / step)
    P, keep, t, sp, mid, c = 0.0, np.zeros(0, bool), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(3)
    for _ in range(3):
        xs, ys = cx + r[:, None] * np.cos(th)[None], cy + r[:, None] * np.sin(th)[None]
        v = ndimage.map_coordinates(valid, [ys, xs], order=1, cval=0.0)
        p = ndimage.map_coordinates(hp * valid, [ys, xs], order=1, cval=0.0)
        rows = []
        for k in range(0, len(th), nsec):
            wt = v[:, k:k + nsec].sum(axis=1)
            good = wt >= 0.5 * nsec  # at least half the sector unmasked at this radius
            if good.sum() < 40 / step:  # 40 px of profile: room for two turns and their surroundings
                continue
            f = ndimage.gaussian_filter1d(np.where(good, p[:, k:k + nsec].sum(axis=1) / np.maximum(wt, 1e-9), 0.0), 1.0)
            pk, _ = signal.find_peaks(f, prominence=_COMB_PROM * noise, distance=int(_COMB_PAIR[0] / step))
            clear = ndimage.minimum_filter1d(good.astype(int), 2 * edge + 1).astype(bool)
            pk = pk[(pk > 0) & (pk < len(f) - 1)]
            pk = pk[clear[pk]]
            den = f[pk - 1] - 2 * f[pk] + f[pk + 1]
            sub = r[pk] + 0.5 * step * (f[pk - 1] - f[pk + 1]) / np.where(np.abs(den) > 1e-12, den, 1.0)
            for i in range(len(pk) - 1):
                d = sub[i + 1] - sub[i]
                if good[pk[i]:pk[i + 1]].all() and _COMB_PAIR[0] <= d <= _COMB_PAIR[1]:
                    rows.append((float(th[k] + np.deg2rad(nsec / 2)), float(d), float((sub[i] + sub[i + 1]) / 2)))
        if len(rows) < _COMB_MIN_PAIRS // 3:  # while the centre is still rough a third will do: the fit has 3 unknowns
            return {"ok": False, "why": f"{len(rows)} turn pairs", "n_pairs": len(rows)}
        t, sp, mid = (np.array(col) for col in zip(*rows, strict=True))
        # the most common spacing, not the median: pairs of noise peaks and of other lines spread over all spacings
        hist = ndimage.gaussian_filter1d(np.histogram(sp, bins=np.arange(_COMB_PAIR[0], _COMB_PAIR[1] + 1))[0] * 1.0, 1.0)
        P = float(_COMB_PAIR[0] + np.argmax(hist) + 0.5)
        keep = np.abs(sp - P) <= _COMB_EVEN * P
        for _ in range(2):  # circle through the pairs; the second pass drops what lies off the annulus
            if keep.sum() < _COMB_MIN_PAIRS // 3:
                return {"ok": False, "why": f"{int(keep.sum())} even turn pairs", "n_pairs": int(keep.sum())}
            A = np.c_[np.ones(len(t)), np.cos(t), np.sin(t)]
            c, *_ = np.linalg.lstsq(A[keep], mid[keep], rcond=None)
            keep &= np.abs(mid - A @ c) <= 3 * P  # 3 pitches: the bundle is 4-5 turns wide
        cx, cy = cx + float(c[1]), cy + float(c[2])
        P = float(np.median(sp[keep]))
    A = np.c_[np.ones(len(t)), np.cos(t), np.sin(t)]
    spread = float(1.4826 * np.median(np.abs(sp[keep] - P)) / P)
    ring = float(1.4826 * np.median(np.abs((mid - A @ c)[keep])) / P)
    # anisotropy check: a tilted or distorted image squeezes one axis, so the annulus turns elliptical (cos 2 theta
    # term of its radius) and the pitch read along x differs from the pitch read along y
    A2 = np.c_[A, np.cos(2 * t), np.sin(2 * t)]
    c2, *_ = np.linalg.lstsq(A2[keep], mid[keep], rcond=None)
    along_x, along_y = keep & (np.abs(np.cos(t)) > 0.7), keep & (np.abs(np.sin(t)) > 0.7)  # within 45 deg of the axis
    px_x = float(np.median(sp[along_x])) if along_x.sum() >= 5 else float("nan")  # 5 pairs: a median worth the name
    px_y = float(np.median(sp[along_y])) if along_y.sum() >= 5 else float("nan")
    # Second estimator, same frame: autocorrelation of the radial profile averaged over 30 deg windows about the
    # fitted centre (a turn moves pitch / 12 across one). It uses every turn of the bundle at once instead of pairs.
    xs, ys = cx + r[:, None] * np.cos(th)[None], cy + r[:, None] * np.sin(th)[None]
    v = ndimage.map_coordinates(valid, [ys, xs], order=1, cval=0.0)
    p = ndimage.map_coordinates(hp * valid, [ys, xs], order=1, cval=0.0)
    band = np.abs(r - float(c[0])) <= _COMB_AC_HALF * P
    lags = []
    for k in range(0, len(th), _COMB_AC_DEG):
        wt = v[band, k:k + _COMB_AC_DEG].sum(axis=1)
        good = wt >= _COMB_AC_DEG / 3  # a third of the window unmasked at this radius
        if good.sum() < 3 * P / step:  # the unmasked part must hold three pitches
            continue
        f = np.where(good, p[band, k:k + _COMB_AC_DEG].sum(axis=1) / np.maximum(wt, 1e-9), 0.0)
        f = np.where(good, f - f[good].mean(), 0.0)
        ac = np.correlate(f, f, "full")[len(f) - 1:] / np.maximum(
            np.correlate(good * 1.0, good * 1.0, "full")[len(f) - 1:], 1.0)  # per overlapping sample: no taper bias
        lo, hi = int((1 - _COMB_EVEN) * P / step), int((1 + _COMB_EVEN) * P / step) + 1
        j = lo + int(np.argmax(ac[lo:hi]))
        if j in (lo, hi - 1):
            continue  # no peak inside the range
        den = ac[j - 1] - 2 * ac[j] + ac[j + 1]
        lags.append(step * (j + (0.5 * (ac[j - 1] - ac[j + 1]) / den if abs(den) > 1e-12 else 0.0)))
    p_ac = float(np.median(lags)) if len(lags) >= 360 // _COMB_AC_DEG // 2 else float("nan")  # half the windows
    n = int(keep.sum())
    ok = n >= _COMB_MIN_PAIRS and spread <= _COMB_MAX_SPREAD and ring <= _COMB_RING
    return {"ok": bool(ok), "P_px": P, "spread": spread, "sem": spread / math.sqrt(n), "n_pairs": n,
            "ring_mad_pitches": ring, "P_ac_px": p_ac, "n_ac": len(lags), "P_x_px": px_x, "P_y_px": px_y,
            "ellipse_cos2": float(c2[3] / c2[0]), "ellipse_sin2": float(c2[4] / c2[0]), "centre_px": (cx, cy), "r_mid_px": float(c[0]), "pixel": pixel,
            "why": "" if ok else "turn pairs disagree or lie off one annulus"}


def spiral_frame(img: np.ndarray, pixel: float, min_px: float, max_px: float) -> dict:
    a = opm.as_float(img)
    hb = heater_box(img)
    cx, cy, hh = hb if hb else (511.5, 383.5, 0.0)
    thetas = np.deg2rad(np.r_[np.arange(20, 161, 2.5), np.arange(200, 341, 2.5)])
    p, coh, hand = None, 0.0, 1
    for _ in range(3):
        r_lo = np.array([max((hh + 8) / max(abs(math.sin(t)), 0.3), 12.0) for t in thetas])
        if p is not None:
            r_lo = np.maximum(r_lo, 3 * p)
        rays = _rays(a, cx, cy, r_lo, thetas)
        if len(rays) < 8:
            return {"ok": False, "why": f"{len(rays)} usable rays"}
        p = _p0(rays, min_px, max_px) if p is None else p
        if p is None:
            return {"ok": False, "why": "no pitch peak"}
        dx, dy, hand, coh = _centre_offset(rays, p)
        cx, cy = cx + dx, cy + dy
        per = np.array([opm.fourier_period(f, p, span=0.08) for _, f, _ in rays])
        p = float(np.median(per))
    rays = _rays(a, cx, cy, np.maximum(r_lo, 3 * p), thetas)
    per = np.array([opm.fourier_period(f, p, span=0.05) for _, f, _ in rays])
    P = float(np.median(per))
    return {"ok": True, "P_px": P, "spread": float(np.median(np.abs(per - P)) / P), "n_rays": len(rays),
            "coherence": coh, "hand": hand, "centre_px": (cx, cy), "heater": hb is not None, "pixel": pixel,
            "turns": float(np.median([r[-1] - r[0] for _, _, r in rays]) / P)}


def _comb_result(ok_combs: list[dict], frames: list[dict], combs: list[dict], tol: float) -> Result:
    """Answer from the turn-bundle reading: per frame the mean of the pair and autocorrelation pitches."""
    m = _api()
    g = m.Gates()
    vals, gaps = [], []
    for c in ok_combs:
        both = [c["P_px"]] + ([c["P_ac_px"]] if math.isfinite(c["P_ac_px"]) else [])
        vals.append(float(np.mean(both)) * c["pixel"])
        gaps.append(abs(both[0] - both[-1]) / float(np.mean(both)) if len(both) == 2 else float("inf"))
    value = float(np.mean(vals))
    c0 = ok_combs[0]
    g.check("G4 sampling", c0["P_px"] >= 15)  # as the ray path: 15 px per pitch
    g.check("G6 A/B", len(vals) == 2 and abs(vals[0] - vals[1]) / value <= tol / 4)
    g.check("G7 pairs vs autocorrelation", max(gaps) <= tol / 2)
    g.check("G8 pairs along x vs y", abs(c0["P_x_px"] - c0["P_y_px"]) / c0["P_px"] <= tol)  # nan fails
    g.check("G9 plausible", 0.5e-6 <= value <= 20e-6)
    trace.emit("measure", "spiral_comb", params={"P_um": value * 1e6, "pairs": c0["n_pairs"]})
    # 0.3 at most: on the two scored-run frames the estimators differed by 2.7 % and 4.9 % at 16 px per pitch,
    # more than the 2 % tolerance, and no truth is known for this layout
    conf = min(g.confidence, 0.3)
    why = (f"turn bundle under a meander heater: pitch {c0['P_px']:.2f} px from {c0['n_pairs']} neighbouring-turn "
           f"pairs, {c0['P_ac_px']:.2f} px from autocorrelation; ray solver not coherent; gates failed: "
           f"{g.failed() or 'none'}")
    return Result({"value": value}, conf, why, debug={"combs": combs, "frames": frames, "gates": g.passed})


def solve_spiral(inst: Instrument) -> Result:
    m = _api()
    g = m.Gates()
    tol = 0.02
    hfw = m.FOV_M["um-pic-spiral-pitch"]
    m._set(inst, "wide spiral view", mag=0.127 / hfw, res=m.RES, dwell=1e-6)
    img, ro = m._frame(inst, "spiral find frame")
    pix = m._pixel(ro)
    f0 = spiral_frame(img, pix, max(1e-6 / pix, 4.0), 12e-6 / pix)
    if not f0.get("ok"):
        return Result({}, 0.0, f"spiral not found ({f0.get('why')})", debug={"find": f0})
    cx, cy = f0["centre_px"]
    box = (slice(int(cy) - 4, int(cy) + 4), slice(int(cx) - 4, int(cx) + 4))
    P0 = f0["P_px"] * pix
    hfw = float(np.clip(40 * P0, 40e-6, 250e-6))
    m._centre_on_box(inst, box, ro, "centre the spiral and zoom", dead_frac=0.0,
                     also={"mag": 0.127 / hfw, "dwell": 1.5e-6})
    frames, images = [], []
    for name in ("frame A", "frame B"):
        im, r = m._frame(inst, name)
        px = m._pixel(r)
        frames.append(spiral_frame(im, px, 0.7 * P0 / px, 1.4 * P0 / px))
        images.append((im, px))
    good = [f for f in frames if f.get("ok")]
    # Live layout (meander heater over a bundle of turns): the rays read the heater there and fail their own two
    # checks (spread, coherence), so when they do and the turn-bundle reading holds, that one is the pitch.
    rays_hold = any(f["spread"] <= tol / 2 and f["coherence"] >= 0.7 for f in good)  # gates G7 and G8 below
    if not rays_hold:  # only then: the bundle reading costs ~0.5 s of CPU per frame
        combs = [comb_frame(im, px) for im, px in images]
        ok_combs = [c for c in combs if c.get("ok")]
        if ok_combs:
            return _comb_result(ok_combs, frames, combs, tol)
    if not good:
        return Result({}, 0.0, f"rays failed ({frames[0].get('why')})", debug={"frames": frames, "P0": P0})
    vals = [f["P_px"] * f["pixel"] for f in good]
    value = float(np.mean(vals))
    f1 = good[0]
    g.check("G4 sampling", f1["P_px"] >= 15 and f1["turns"] >= 5)
    g.check("G6 A/B", len(vals) == 2 and abs(vals[0] - vals[1]) / value <= tol / 4)
    g.check("G7 rays agree", f1["spread"] <= tol / 2)
    g.check("G8 one arm, coherent", f1["coherence"] >= 0.7)
    g.check("G8 coarse", abs(value / P0 - 1) <= 0.05)
    g.check("heater found", f1["heater"])
    g.check("G9 plausible", 0.5e-6 <= value <= 20e-6)
    trace.emit("measure", "spiral", params={"P0_um": P0 * 1e6, "hfw_um": hfw * 1e6, "rays": f1["n_rays"]})
    why = (f"ray pitch {f1['P_px']:.1f} px, median of {f1['n_rays']} rays from the phase-fitted centre "
           f"(coherence {f1['coherence']:.2f}); gates failed: {g.failed() or 'none'}")
    return Result({"value": value}, g.confidence, why, debug={"frames": frames, "P0": P0, "gates": g.passed})
