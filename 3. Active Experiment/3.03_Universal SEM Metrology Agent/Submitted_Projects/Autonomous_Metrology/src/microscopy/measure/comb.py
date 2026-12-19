"""MEMS comb finger width and narrow gap (strategies um-mems-width.md, um-mems-gap.md; build-order package 6).

Find and centre the comb, read its period from the fingers, zoom to about 4 periods, then measure every interior
finger (one with a neighbour on both sides) of the rows where the fingers overlap, two ways:

    rim-box   the shared rim-box model (edges.fit_box: blur fitted, rims end at the edges, so each edge is the
              gap-facing side of its rim: the strategies' E_out*), with its own floor on each side (fit_rim_box)
    jumps     the steepest brightness jump at each finger edge, on the gap side of the bright rim (the old main
              method, "finger edges", which was right on live sandbox frames)

    width = median of all finger widths            (both finger types)
    gap   = min(median of even gaps, median of odd gaps)   (gaps alternate g_a, g_b: the strategy's min(g_a, g_b))

Both methods put the edge at the steep jump into the bright rim (its gap-facing side). The one server-confirmed live
answer (um-mems-gap, 1.5416 um, frame 76 of the scored run) is that distance; the rim's inner end would read ~2.1 um.
Rim-box is the answer when it passes the self-check, jumps is the fallback and the cross-check: on sharp live frames
they agree to 0.1-0.6 %, and they part as blur grows, so solve_comb retunes while they differ by more than tol / 2.

Self-check (a fit that fails it is refused, never answered):
- the fingers are found within CONE_DEG of vertical. Live frames carry strong horizontal structure (the comb's
  backbone bar, scan streaks): opm.line_angle picked it at -86 deg, the profile was then taken along the fingers and
  every length was multiplied by cos(-86 deg) = 0.07 (scored um-mems-gap frame 17: 0.26 px = 16 nm for 1.54 um).
- finger >= MIN_WIDTH_PX and gap >= MIN_GAP_PX: anything smaller is not a finger at this view.
- closure: two fingers plus both gaps must add up to the comb period read from the same profile's autocorrelation.
- each finger's fitted width agrees with its thresholded run (a fit that latched on a rim is a few px wide).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage, optimize, signal

from microscopy import trace
from microscopy.instrument import Instrument
from microscopy.measure import edges, opm, sharpen
from microscopy.types import Result

CONE_DEG = 20.0  # fingers lean at most this far from vertical (left over after _upright live: 0.6-4.8 deg)
MIN_WIDTH_PX, MIN_GAP_PX = 6.0, 3.0
CLOSURE_TOL = 0.05  # |2 W + g_a + g_b - P| / P
RUN_AGREE = 0.3  # |fitted width / thresholded run width - 1|
P_DEFAULT = 15e-6  # comb period if none could be read (live: 14.4-17.5 um)
VIEW_PERIODS = 4.0  # finger view = this many comb periods (see solve_comb)
# Beam spot for the whole solver. The MEMS challenges start at spot 6 (14.4 pA); the fingers charge under it and read
# wider. Sandbox seed 1, challenge start, 70 um view, same fingers and focus (2026-12-17): spot 3 (2.7 pA) read
# W 3.275 / gap 1.71 (rim-box) and 3.328 / 1.665 um (jumps) on 8 frames in a row; spot 6 read the same for 2 frames,
# then 3.41, 3.50, 3.52 / 1.54; back at spot 3 it returned to 3.29 / 1.70 within 3 frames. Truth 3.319 / 1.675 um
# (docs/HARNESS_TRUTH.md). The scripted runs at spot 6 answered 3.543 and 1.552 um after their tuning frames.
SPOT = 3
# A rim-box fit whose blur sits at its lower bound (0.2 px) has not resolved the edge shape, and its edges sit about
# 20 nm inside the steepest jump: at spot 3, sharp, it read W -1.3 % and gap +2.0 % against the seed 1 truth at 70 and
# 50 um views, the jumps +-0.3 % and +-0.6 %. With the blur resolved (1.3-1.4 px, the server-accepted frames of the
# scored um-mems-gap run) the two agree to 0.1 %. So at or below this blur the jumps are the answer.
SIGMA_UNRESOLVED_PX = 0.25


def _api():
    from microscopy import measure as m

    return m


def _tolerance(cid: str) -> float:
    from microscopy import challenges

    return float(challenges.spec_for(challenges.briefing(cid)).tolerance)


# ---- orientation and rows -----------------------------------------------------------------------------------------

def finger_angle(a: np.ndarray, cone_deg: float = CONE_DEG) -> tuple[float, float]:
    """(shear angle in rad for opm.sheared_profile, period px) of the strongest line family within cone_deg of vertical.

    Same spectrum as opm.line_angle, restricted to near-vertical lines: horizontal streaks and bars cannot win.
    Sign: opm.line_angle returns the opposite sign of the angle opm.sheared_profile straightens (a synthetic comb
    sheared by +4 deg reads -4.5 deg), so the angle is negated here. The FFT bin is coarse: refine after.
    """
    b = a - ndimage.gaussian_filter(a, 32)
    h, w = b.shape
    p = np.abs(np.fft.fftshift(np.fft.fft2(b * np.outer(np.hanning(h), np.hanning(w))))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    fr = np.hypot(fx, fy)
    ok = (fr > 1 / 600) & (fr < 1 / 6) & (fx > 0) & (np.abs(np.arctan2(fy, fx)) < math.radians(cone_deg))
    q = np.where(ok, p, 0.0)
    i = np.unravel_index(int(np.argmax(q)), q.shape)
    return -math.atan2(float(fy[i[0], 0]), float(fx[0, i[1]])), float(1 / fr[i])


def comb_rows(a: np.ndarray, phi: float, block: int = 16) -> slice:
    """Rows where the fingers overlap: the longest run of row blocks with the most edges across the fingers.

    Edges are counted against one threshold for the whole frame, so blocks of plain noise (backbone bar, open
    trench) count none."""
    h = a.shape[0]
    ds = [ndimage.gaussian_filter1d(opm.sheared_profile(a[r:r + block], phi), 1.5, order=1)
          for r in range(0, h - block + 1, block)]
    if len(ds) < 3:
        return slice(0, h)
    thr = 0.3 * float(np.percentile(np.abs(np.concatenate(ds)), 99.5))
    counts = np.array([len(signal.find_peaks(np.abs(d), height=thr, distance=3)[0]) for d in ds], float)
    ref = float(ndimage.median_filter(counts, 3, mode="nearest").max())
    if ref <= 0:
        return slice(0, h)
    on = counts >= 0.85 * ref
    best, best_start, cur = 0, 0, 0
    for i, v in enumerate(on):
        cur = cur + 1 if v else 0
        if cur > best:
            best, best_start = cur, i - cur + 1
    lo, hi = best_start * block, (best_start + best) * block
    if hi - lo < 3 * block:
        return slice(0, h)
    trim = min(8, (hi - lo) // 8)  # finger tips
    return slice(lo + trim, hi - trim)


# ---- edges --------------------------------------------------------------------------------------------------------

def _steepest(slope: np.ndarray, near: float, reach: int, rising: bool) -> float:
    """Sub-pixel position of the steepest change of the wanted direction within reach of near."""
    s = slope if rising else -slope
    c = round(near)
    lo, hi = max(c - reach, 1), min(c + reach + 1, len(s) - 1)
    if hi <= lo:
        return math.nan
    i = lo + int(np.argmax(s[lo:hi]))
    y0, y1, y2 = s[i - 1], s[i], s[i + 1]
    den = y0 - 2 * y1 + y2
    return float(i + (np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5) if den < 0 else 0.0))


def rim_box2(s, B1, B2, T, e1, e2, sig, a1, a2, w):
    """edges.box_model with its own floor on each side: B1 left of e1, B2 right of e2.

    Live, the two gaps beside a finger have different floors (scored um-mems-gap frame 76: narrow gap ~16k counts,
    wide gap ~20k; sandbox seed 1: 15k and 22k). One shared floor puts the step on the darker side too far into the
    finger: sandbox seed 1 frame 16 read the gap +5.4 % with one floor, +2.0 % with two."""
    sig = max(sig, 1e-3)
    up, down = edges._phi((s - e1) / sig), edges._phi((s - e2) / sig)
    return (B1 + (T - B1) * (up + a1 * edges._half_rim(s - e1, w, sig))
            - (T - B2) * (down - a2 * edges._half_rim(e2 - s, w, sig)))


def fit_rim_box(s: np.ndarray, v: np.ndarray, e1: float, e2: float) -> edges.BoxFit:
    """edges.fit_box (same start, bounds and rim) with a separate floor on each side (rim_box2)."""
    s = np.asarray(s, np.float64)
    v = np.asarray(v, np.float64)
    ins = (s > e1 + 0.25 * (e2 - e1)) & (s < e2 - 0.25 * (e2 - e1))
    left, right = s < e1 - 3, s > e2 + 3
    B1 = float(np.median(v[left])) if left.any() else float(v.min())
    B2 = float(np.median(v[right])) if right.any() else float(v.min())
    T0 = float(np.median(v[ins])) if ins.any() else float(v.max())
    w = max(e2 - e1, 2.0)
    p0 = [B1, B2, T0, e1, e2, 1.5, 0.2, 0.2, 2.0]
    lo = [-np.inf, -np.inf, -np.inf, e1 - 0.3 * w - 3, e2 - 0.3 * w - 3, 0.2, 0.0, 0.0, 1.0]
    hi = [np.inf, np.inf, np.inf, e1 + 0.3 * w + 3, e2 + 0.3 * w + 3, 0.6 * w + 2, 5.0, 5.0, 0.25 * w + 2]
    try:
        r = optimize.least_squares(lambda q: rim_box2(s, *q) - v, p0, bounds=(lo, hi), x_scale="jac")
    except ValueError:
        return edges.BoxFit(e1, e2, math.nan, B1, T0, math.inf, False)
    b1, b2, T, a, b, sig = r.x[:6]
    rms = float(np.sqrt(np.mean(r.fun ** 2)))
    return edges.BoxFit(float(a), float(b), float(sig), float(min(b1, b2)), float(T), rms,
                        bool(r.status > 0 and b > a and T > max(b1, b2)))


def finger_runs(f: np.ndarray) -> list[tuple[int, int]]:
    """Bright runs of the 2-px-smoothed profile above the 10/90 % midpoint, about one finger wide.

    Runs cut by the border and runs far from the median width (bars, frame areas) are dropped; their place stays
    in the list as None so that only true neighbours count as neighbours."""
    g = ndimage.gaussian_filter1d(f, 2.0)
    lo, hi = np.percentile(g, 10), np.percentile(g, 90)
    on = np.r_[False, g > (lo + hi) / 2, False]
    d = np.diff(on.astype(int))
    starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    runs = [(int(s0), int(s1)) for s0, s1 in zip(starts, stops, strict=True) if s1 - s0 >= 4]
    inner = [r for r in runs if r[0] > 0 and r[1] < len(f)]
    if not inner:
        return []
    wm = float(np.median([s1 - s0 for s0, s1 in inner]))
    return [r if (r in inner and 0.6 <= (r[1] - r[0]) / wm <= 1.5) else None for r in runs]


def _summarise(e: list[tuple[float, float] | None], cos: float) -> dict | None:
    """Width, narrow and wide gap (px, across the fingers) from per-finger edges of consecutive fingers."""
    good = [q for q in e if q is not None and math.isfinite(q[0]) and math.isfinite(q[1]) and q[1] > q[0]]
    if len(good) < 3:
        return None
    widths = np.array([q[1] - q[0] for q in good]) * cos
    gaps = [(e[i + 1][0] - e[i][1]) * cos if e[i] is not None and e[i + 1] is not None else math.nan
            for i in range(len(e) - 1)]
    even = [x for x in gaps[0::2] if math.isfinite(x)]
    odd = [x for x in gaps[1::2] if math.isfinite(x)]
    if not even or not odd:
        return None
    g_even, g_odd = float(np.median(even)), float(np.median(odd))
    W, gap = float(np.median(widths)), min(g_even, g_odd)
    narrow = even if g_even <= g_odd else odd
    return {"width_px": W, "gap_px": gap, "gap_wide_px": max(g_even, g_odd), "n_fingers": len(good),
            "width_spread": float(np.std(widths) / W),
            "gap_spread": float(np.std(narrow) / gap) if gap > 0 else math.inf,
            "width_a_px": float(np.median(widths[0::2])), "width_b_px": float(np.median(widths[1::2]))}


def _check(s: dict | None, period_px: float, run_ratio: float) -> list[str]:
    """Reasons to refuse this reading (empty = accepted)."""
    if s is None:
        return ["fewer than 3 fingers or 2 gap kinds"]
    bad = []
    if s["width_px"] < MIN_WIDTH_PX:
        bad.append(f"finger {s['width_px']:.1f} px")
    if s["gap_px"] < MIN_GAP_PX:
        bad.append(f"gap {s['gap_px']:.1f} px")
    closure = 2 * s["width_px"] + s["gap_px"] + s["gap_wide_px"]
    if not (math.isfinite(period_px) and abs(closure / period_px - 1) <= CLOSURE_TOL):
        bad.append(f"2W+g_a+g_b {closure:.1f} px vs period {period_px:.1f} px")
    if not abs(run_ratio - 1) <= RUN_AGREE:
        bad.append(f"fit / run width {run_ratio:.2f}")
    return bad


def _upright_frame(a: np.ndarray) -> dict:
    """comb_frame for fingers within CONE_DEG of vertical."""
    phi0, period0 = finger_angle(a)
    band = comb_rows(a, phi0)
    # The FFT bin is atan(period / rows) wide (6.3 deg for 85 px fingers in 768 rows; live frames 16/17 of the scored
    # gap run read 6.3 deg for a -4.2 deg lean): search the whole bin, then refine.
    phi = phi0
    if 6 * period0 < a.shape[1]:  # refine_angle high-passes at 3 periods and drops that much at each end
        bin_deg = math.degrees(math.atan(period0 / (band.stop - band.start)))
        phi = opm.refine_angle(a[band], phi0, period0, span_deg=max(bin_deg, 1.0), step_deg=0.25)
        phi = opm.refine_angle(a[band], phi, period0, span_deg=0.3, step_deg=0.05)
    f = opm.sheared_profile(a, phi, band, reducer=np.median)
    runs = finger_runs(f)
    base = {"ok": False, "phi_deg": math.degrees(phi), "band": [band.start, band.stop]}
    n_runs = sum(r is not None for r in runs)
    if n_runs < 5:  # finger, gap, finger, gap, finger: the shortest stretch with 3 interior fingers' worth of edges
        return {**base, "why": f"{n_runs} fingers"}
    slope = ndimage.gaussian_filter1d(f, 1.0, order=1)
    wm = float(np.median([r[1] - r[0] for r in runs if r is not None]))
    reach = max(3, int(0.25 * wm))
    fits, jumps, box_ratio, jump_ratio, sigmas = [], [], [], [], []
    for i in range(1, len(runs) - 1):  # interior fingers: window from mid-gap to mid-gap
        r, left, right = runs[i], runs[i - 1], runs[i + 1]
        if r is None or left is None or right is None:
            fits.append(None)
            jumps.append(None)
            continue
        w0 = (left[1] + r[0]) // 2
        w1 = (r[1] + right[0]) // 2 + 1
        fit = fit_rim_box(np.arange(w0, w1, dtype=float), f[w0:w1], float(r[0]), float(r[1]))
        fits.append((fit.e1, fit.e2) if fit.ok else None)
        if fit.ok:
            box_ratio.append(fit.width / (r[1] - r[0]))
            sigmas.append(fit.sigma)
        j = (_steepest(slope, r[0], reach, True), _steepest(slope, r[1], reach, False))
        jumps.append(j)
        jump_ratio.append((j[1] - j[0]) / (r[1] - r[0]))
    cos = math.cos(phi)
    rb, jp = _summarise(fits, cos), _summarise(jumps, cos)
    guess = next((2 * q["width_px"] + q["gap_px"] + q["gap_wide_px"] for q in (rb, jp) if q), math.nan) / cos
    period = math.nan
    if math.isfinite(guess) and 2 <= guess < len(f) / 2:  # comb period from the profile's autocorrelation
        period = opm._acf_peak(opm._acf(f), guess, 0.15) * cos
    rb_bad = _check(rb, period, float(np.median(box_ratio)) if box_ratio else math.nan)
    jp_bad = _check(jp, period, float(np.nanmedian(jump_ratio)) if jump_ratio else math.nan)
    base.update({"period_px": period, "rim_box_failed": rb_bad, "jumps_failed": jp_bad})
    if rb_bad and jp_bad:
        return {**base, "why": f"self-check failed: rim-box {rb_bad}; jumps {jp_bad}"}
    sigma = float(np.median(sigmas)) if sigmas else 3.0
    unresolved = not rb_bad and not jp_bad and sigma <= SIGMA_UNRESOLVED_PX
    use_rb = not rb_bad and not unresolved
    main, alt, pairs, method = (rb, jp, fits, "rim-box") if use_rb else (jp, rb, jumps, "jumps")
    alt_ok = not (jp_bad if method == "rim-box" else rb_bad)
    return {**base, **main, "ok": True, "method": method,
            "closure": (2 * main["width_px"] + main["gap_px"] + main["gap_wide_px"]) / period,
            "alt_width_px": alt["width_px"] if alt_ok else math.nan,
            "alt_gap_px": alt["gap_px"] if alt_ok else math.nan,
            # blur from the box fits (sharpen's input); 3 px (the sharpen bar) if no box fit converged
            "sigma_px": sigma, "unresolved": unresolved,
            "centres_px": [(q[0] + q[1]) / 2 * cos if q is not None else math.nan for q in pairs]}


def comb_frame(img: np.ndarray, pixel: float, quantity: str) -> dict:
    """Finger width and narrow gap (px) on one frame; fingers upright, or lying (then the frame is turned).

    Keys: ok, width_px, gap_px, gap_wide_px, n_fingers, width_spread, gap_spread, sigma_px, centres_px, W_px, pixel,
    method ("rim-box" or "jumps"), alt_width_px / alt_gap_px (the other method, NaN if it was refused), period_px,
    closure, phi_deg, band, transposed; why when not ok."""
    a = opm.as_float(img)
    out = _upright_frame(a)
    if not out["ok"]:
        lying = _upright_frame(np.ascontiguousarray(a.T))
        if lying["ok"]:
            out = {**lying, "transposed": True}
        else:
            out["why"] = f"upright: {out['why']}; lying: {lying['why']}"
    out["pixel"] = pixel
    if out["ok"]:
        out["W_px"] = out["width_px"] if quantity == "width" else out["gap_px"]  # the size the blur bar is set against
    return out


def methods_diff(fr: dict, quantity: str) -> float:
    """Relative difference between the rim-box and the jump reading of one frame (NaN if one was refused)."""
    key = "width_px" if quantity == "width" else "gap_px"
    return abs(fr["alt_" + key] / fr[key] - 1) if fr.get("ok") else math.nan


def solve_comb(inst: Instrument, quantity: str) -> Result:
    m = _api()
    g = m.Gates()
    cid = f"um-mems-{quantity}"
    tol = _tolerance(cid)
    hfw = m.FOV_M[cid]
    # SPOT goes in with the first view: no extra action, and the three wide frames give charge left by locate's
    # frames time to drain (3 frames in the sandbox) before the finger view.
    m._set(inst, "full-comb view", mag=0.127 / hfw, res=m.RES, dwell=2e-6, spot=SPOT)
    img, ro = m._frame(inst, "comb check frame")
    box = m._texture_box(img)
    if box is not None and m._centre_on_box(inst, box, ro, "centre the comb"):
        img, ro = m._frame(inst, "centred comb frame")
    img, ro = m._upright(inst, img, ro, 6, 400)
    # Period from this solver's own finger reading. Live it matched the accepted um-mems-pitch answer to 0.1 % at
    # 0.25-0.39 um/px, where _mems_pitch_frame read 4.4 um on the scored gap run (P 15.5 um) and zoomed to 20 um.
    full = comb_frame(img, m._pixel(ro), quantity)
    P, p_from = (full["period_px"] * full["pixel"], "fingers") if full.get("ok") else (math.nan, "")
    if not 4e-6 <= P <= 60e-6:
        pm = m._mems_pitch_frame(img, m._pixel(ro))
        P, p_from = (pm["P_px"] * m._pixel(ro), "pitch frame") if pm.get("ok") else (P_DEFAULT, "default")
        if not 4e-6 <= P <= 60e-6:
            P, p_from = P_DEFAULT, "default"
    # ~4 periods: 2-3 finger pairs either side of centre. Pixel size is not what limits the edge reading: the
    # accepted live frame resampled from 50 to 66 nm/px reads the same width and gap to 0.5 %; blur does (below).
    hfw = float(np.clip(VIEW_PERIODS * P, 20e-6, 100e-6))
    m._set(inst, "finger view", mag=0.127 / hfw, dwell=1.5e-6)

    def frame_fn(im, px):
        return comb_frame(im, px, quantity)

    img, ro = m._frame(inst, "frame A")
    fa = frame_fn(img, m._pixel(ro))
    tuned, fa = sharpen.sharpen(inst, fa, frame_fn, tol)
    # Blur moves the edges before the fitted sigma passes sharpen's 3 px bar: the accepted live frame blurred by
    # 100 nm (sigma 1.8-2.4 px) reads the gap -2 % by rim-box and -7 % by jumps. The two readings part as blur
    # grows (0.3 % sharp, 5-7 % at +100 nm), so while they differ by more than tol / 2, tune as sharpen does.
    # An unresolved blur (SIGMA_UNRESOLVED_PX) is as sharp as this view can show: nothing left to tune, and the two
    # methods then differ by the rim-box's own offset, not by blur.
    for control, step in (("focus", 40e-6), ("stigY", 0.2), ("stigX", 0.2)):
        if sharpen.spent(tuned) or not fa.get("ok") or fa.get("unresolved") or not methods_diff(fa, quantity) > tol / 2:
            break
        try:
            tuned.append(sharpen.tune(inst, control, step, float(fa["sigma_px"]) ** 2, frame_fn))
            img, ro = m._frame(inst, f"frame after {control}")
            fa = frame_fn(img, m._pixel(ro))
        except RuntimeError as e:  # out of writes or time: keep the reading we have
            if not sharpen.budget_spent(e):
                raise
            tuned.append({"control": sharpen.BUDGET, "why": str(e)})
            m.note_budget(inst, str(e))
    frames = [fa]
    if not sharpen.spent(tuned):  # else the controls may sit at a probe value: answer from fa alone
        img, ro = m._frame(inst, "frame B")
        frames.append(frame_fn(img, m._pixel(ro)))
    good = [f for f in frames if f.get("ok")]
    key = "width_px" if quantity == "width" else "gap_px"
    trace.emit("measure", "comb", params={"P_um": P * 1e6, "P_from": p_from, "hfw_um": hfw * 1e6, "tuned": tuned,
                                          "diff": [methods_diff(f, quantity) for f in good]})
    if not good:
        return Result({}, 0.0, f"no finger reading passed the self-check ({frames[0].get('why')})",
                      debug={"frames": frames, "P": P})
    vals = [f[key] * f["pixel"] for f in good]
    value = float(np.mean(vals))
    f0 = good[0]
    diffs = [methods_diff(f, quantity) for f in good]
    g.check("G4 fingers", f0["n_fingers"] >= 3)
    g.check("G5 blur", f0["sigma_px"] <= max(3.0, 2 * tol * f0["W_px"]))
    g.check("G6 A/B", len(vals) == 2 and abs(vals[0] - vals[1]) / value <= tol / 4)
    # NaN (one refused) fails. A frame with unresolved blur passes: there the gate's purpose, catching blur, is met
    # by the blur itself.
    g.check("G10 rim-box and jumps agree, or blur unresolved",
            all(d <= tol / 2 or f.get("unresolved") for d, f in zip(diffs, good, strict=True)))
    if quantity == "width":
        g.check("G7 finger spread", f0["width_spread"] <= tol / 2)
        g.check("G9 plausible", 0.9e-6 <= value <= 13e-6)
    else:
        g.check("G3 two gap kinds", f0["gap_wide_px"] >= 1.2 * f0["gap_px"])
        g.check("G7 gap spread", f0["gap_spread"] <= tol / 2)
        g.check("G9 plausible", 0.5e-6 <= value <= 7.7e-6)
    why = (f"{quantity}: {f0['method']} on {f0['n_fingers']} fingers at {hfw * 1e6:.0f} um (P {P * 1e6:.2f} um from "
           f"{p_from}), blur {f0['sigma_px']:.1f} px, rim-box vs jumps {', '.join(f'{d:.1%}' for d in diffs)}; "
           f"gates failed: {g.failed() or 'none'}")
    return Result({"value": value}, g.confidence, why, debug={"frames": frames, "P": P, "tuned": tuned,
                                                              "gates": g.passed})
