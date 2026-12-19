"""PIC grating duty cycle d = w / p (strategy um-pic-grating-duty.md; build-order package 7).

1. Focus and read the period P0 at 15 um exactly as um-pic-grating-pitch does.
2. Zoom so about 11 periods fill the field (strategy step 7: a 0.5-duty tooth is then ~45 px).
3. Fit every interior tooth with the shared rim-box model (comb.comb_frame -> edges.fit_box).
4. w = median tooth width; p = median centre-to-centre spacing of the same fitted teeth, same frame.

Polarity: the raised tooth is taken to be the bright interval. That holds on the fake by construction; live it is the
strategy's main risk (a swap reports 1 - d) and needs the taper-side polarity frame P, which is not built. Every
answer therefore carries the gate "polarity assumed" as failed, so confidence never reads as proven.

Live teeth (2026-12-17): the rim-box fit takes one bright edge rim for a tooth; fold_duty_frame reads the tooth wall to
wall and duty_frame returns it when the two disagree. On the seed-1 sandbox (truth 0.549) the high side of the two
steepest flanks is the raised tooth; that rule is what fold_duty_frame applies.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from microscopy import trace
from microscopy.instrument import Instrument
from microscopy.measure import comb, opm, sharpen
from microscopy.types import Result


def _api():
    from microscopy import measure as m

    return m


# --- folded-period tooth edges (live frames: every tooth shows two bright edge rims) -------------------------------
AC_FIRST = 0.5  # the period is the first autocorrelation peak at least this share of the best one: on the saved frames
#                 the peaks at P, 2P, 3P.. read 0.45-0.95 of the best and nothing else passes 0.3 (seed-1 sandbox, live)
P_REFINE = 0.04  # the integer autocorrelation lag is within 1/(2*22) = 2.3 % of the period at 22 px; search twice that
FOLD_BINS = 64  # phase bins per period, at least: 0.35 px at the 22 px sandbox period, a few samples per bin on 12 teeth
FOLD_SMOOTH = 0.015  # smoothing of the folded profile, in periods: half the 3 % tolerance, so it cannot move an edge by it
MIN_PERIODS = 4  # fewer repeats and a bin median is one or two pixels
MIN_FLANK = 0.25  # both edges must be at least this share of the steepest one, else one of them is noise


def _fold_profile(p: np.ndarray) -> dict:
    n = p.size
    q = p - ndimage.uniform_filter1d(p, n // 4, mode="nearest")  # drop the slow illumination ramp, keep the teeth
    ac = np.correlate(q, q, "full")[n - 1:] / np.arange(n, 0, -1)
    if ac[0] <= 0:
        return {"ok": False, "why": "flat profile"}
    ac = ac / ac[0]
    s = ndimage.gaussian_filter1d(ac, 1.0)
    pk = [i for i in range(4, n // MIN_PERIODS) if s[i] > s[i - 1] and s[i] >= s[i + 1] and ac[i] > 0]
    if not pk:
        return {"ok": False, "why": "no repeat in the profile"}
    top = max(ac[i] for i in pk)
    lag = next(i for i in pk if ac[i] >= AC_FIRST * top)
    x = np.arange(n)
    Ps = np.linspace(lag * (1 - P_REFINE), lag * (1 + P_REFINE), 321)
    P = float(Ps[int(np.argmax([abs(np.sum(q * np.exp(-2j * np.pi * x / P_))) for P_ in Ps]))])
    nb = int(max(FOLD_BINS, round(P)))
    b = ((x % P) / P * nb).astype(int) % nb
    fo = np.full(nb, np.nan)
    for i in np.unique(b):
        fo[i] = np.median(p[b == i])
    bad = np.isnan(fo)
    if bad.any():
        fo[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), fo[~bad], period=nb)
    sm = ndimage.gaussian_filter1d(fo, FOLD_SMOOTH * nb, mode="wrap")
    g = (np.roll(sm, -1) - np.roll(sm, 1)) / 2

    def peak(a):
        i = int(np.argmax(a))
        y0, y1, y2 = a[i - 1], a[i], a[(i + 1) % nb]
        d = y0 - 2 * y1 + y2
        return i + (0.5 * (y0 - y2) / d if d else 0.0), float(y1)

    u, gu = peak(g)  # steepest rise: trench shadow -> rim, the left wall of a tooth
    d, gd = peak(-g)  # steepest fall: rim -> trench shadow, the right wall
    duty = ((d - u) % nb) / nb
    inside = ((np.arange(nb) - u) % nb) < duty * nb
    rng = float(sm.max() - sm.min())
    return {"ok": True, "duty": float(duty), "P_px": P, "ac": float(top), "flank": min(gu, gd) / max(gu, gd),
            "tooth_level": float(fo[inside].mean()), "trench_level": float(fo[~inside].mean()),
            "sigma_px": rng / max(gu, gd) * (P / nb) / 2.507, "n": n}  # Gaussian-blurred step: slope = H / (sigma sqrt(2 pi))


def fold_duty_frame(img: np.ndarray, pixel: float) -> dict:
    """Duty from the tooth walls of the period-folded profile.

    Live teeth are not the fake's plain bright box: each raised tooth is a plateau with a bright rim at both walls, and
    the trench is darker with a shadow dip at the foot of each wall (seed-1 sandbox frames 58-60, live frames 41, 42,
    60). The two steepest flanks of one period are therefore the two walls, and the tooth is the span from the
    steepest rise to the next steepest fall: the high side of a wall is the raised side (edge brightening on top,
    shadow at the foot). Checked against the seed-1 sandbox truth 0.549: this reads 0.556-0.563 on the 512-px
    previews; the other span (1 - d = 0.44) and one rim alone (0.14-0.28, what the rim-box fit took) do not."""
    a = opm.as_float(img)
    # Orientation by which profile repeats better, not by which varies more: live frames carry line-to-line gain
    # streaks that make the along-tooth profile the rougher one (scored-run frames 41, 60), but they do not repeat.
    fc, fr = _fold_profile(np.median(a, axis=0)), _fold_profile(np.median(a, axis=1))
    lying = fr.get("ac", 0.0) > fc.get("ac", 0.0)
    f = fr if lying else fc
    if not f.get("ok"):
        return f
    halves = np.array_split(a.T if lying else a, 2, axis=0)  # two independent strips along the teeth
    hd = [h.get("duty") for h in (_fold_profile(np.median(h, axis=0)) for h in halves) if h.get("ok")]
    f["width_spread"] = float(abs(hd[0] - hd[1]) / f["duty"]) if len(hd) == 2 else float("nan")
    f.update({"pixel": pixel, "width_px": f["duty"] * f["P_px"], "n_fingers": int(f["n"] / f["P_px"]),
              "method": "folded walls", "lying": bool(lying)})
    bad = []
    if f["n_fingers"] < MIN_PERIODS:
        bad.append(f"{f['n_fingers']} periods")
    if f["flank"] < MIN_FLANK:
        bad.append(f"flank ratio {f['flank']:.2f}")
    if f["tooth_level"] <= f["trench_level"]:
        bad.append("span between the walls is not the brighter one")  # then rise/fall are not a tooth's two walls
    if not 0.05 < f["duty"] < 0.95:
        bad.append(f"duty {f['duty']:.2f}")
    if bad:
        return {"ok": False, "why": "folded walls: " + ", ".join(bad), "fold": f}
    return f


def duty_frame(img: np.ndarray, pixel: float) -> dict:
    """Rim-box fit per tooth when it agrees with the folded-wall reading, else the folded-wall reading.

    The rim-box fit is the finer one where teeth are plain boxes (fake, 0.1 % mean error). On live teeth it locks onto
    one bright rim (sandbox: "finger 3.9 px" of a 22.4 px period; scored run: 0.32 where the walls read 0.57), which
    shows as a disagreement beyond the challenge tolerance; the walls were checked against the sandbox truth."""
    out = comb.comb_frame(img, pixel, "width")
    if out.get("ok"):
        steps = np.diff(np.array(out["centres_px"]))
        steps = steps[np.isfinite(steps)]
        if steps.size < 3:
            out = {"ok": False, "why": "fewer than 3 tooth spacings"}
        else:
            P = float(np.median(steps))
            out.update({"P_px": P, "duty": out["width_px"] / P, "P_spread": float(np.std(steps) / P),
                        "method": "rim-box"})
    fold = fold_duty_frame(img, pixel)
    if not fold.get("ok"):
        return out if out.get("ok") else {**out, "why": f"{out.get('why')}; {fold.get('why')}"}
    if out.get("ok") and abs(out["duty"] / fold["duty"] - 1) <= AGREE:
        out["fold_duty"] = fold["duty"]
        return out
    fold["rim_box"] = out.get("duty") if out.get("ok") else out.get("why")
    # The keys solve_duty and sharpen read from a tooth fit. Scored run 2026-12-17 (SEMTWIN_KEY2): without them the
    # solver died on KeyError 'W_px'. The fold fits no blur and no per-tooth spread: blur 0 stops the tuning loop,
    # spread 1 fails the uniformity gate, so the confidence says the reading is the coarser kind.
    w = fold["duty"] * fold["P_px"]
    for k, v in (("width_px", w), ("W_px", w), ("sigma_px", 0.0), ("width_spread", 1.0), ("pixel", pixel),
                 ("n_fingers", 0)):
        fold.setdefault(k, v)
    return fold


AGREE = 0.03  # the challenge tolerance: two readings further apart than this cannot both score


def harmonic_cost(img: np.ndarray, pixel: float, period_m: float) -> float:
    """-ln |fundamental| of the column profile. A Gaussian blur sigma scales harmonic k by exp(-2 pi^2 k^2 sigma^2/P^2),
    so this is affine in sigma^2 (a parabola in focus and in stigY) and, unlike a box fit's sigma, keeps tracking
    blur up to ~P/2 (strategy component B)."""
    f = opm.as_float(img).mean(axis=0)
    x = np.arange(f.size)
    amp = abs(np.sum((f - f.mean()) * np.exp(-2j * np.pi * x * pixel / period_m))) / f.size
    return float(-np.log(max(amp, 1e-9)))


def solve_duty(inst: Instrument) -> Result:
    m = _api()
    g = m.Gates()
    tol = 0.03
    hfw = m.FOV_M["um-pic-grating-duty"]
    m._set(inst, "15 um view", mag=0.127 / hfw, res=m.RES, dwell=m.FOCUS_DWELL)
    pix = hfw / 1024
    min_px, max_px = max(0.26e-6 / pix, 6.0), 3.1e-6 / pix
    foc, last = m.focus_ladder_frame(inst, min_px, max_px)
    img, ro = last or m._frame(inst, "upright check")  # the ladder's last frame, if taken at the focus it left
    img, ro = m._upright(inst, img, ro, min_px, max_px)
    gp = m._grating_frame(img, m._pixel(ro), min_px, max_px)
    P0 = gp["P1_px"] * gp["pixel"] if gp.get("ok") else 0.65e-6
    # Tune focus and stigY here, at 15 um (~15 nm/px), not at the 7 nm/px measurement view: end to end on fake seed 1
    # the leftover errors (26 um focus, stigY 0.32) gave 10-13 px of blur at 7 nm/px, where the tooth fit's sigma
    # saturates (probes read 13.44 / 13.44 / 13.33 px) and the parabola is flat. Here they are half as many pixels,
    # and the parabola is fitted to harmonic_cost, not to the fit's sigma (which also read flat: 6.04 / 6.13 / 6.18).
    def tune_fn(im, px):
        return {**duty_frame(im, px), "cost": harmonic_cost(im, px, P0)}

    tuned15, _ = sharpen.sharpen(inst, tune_fn(img, m._pixel(ro)), tune_fn, tol)
    hfw = float(np.clip(11 * P0, 4e-6, 15e-6))
    m._set(inst, "11-period view", mag=0.127 / hfw, dwell=m.MEASURE_DWELL)
    img, ro = m._frame(inst, "frame A")
    fa = duty_frame(img, m._pixel(ro))
    tuned, fa = sharpen.sharpen(inst, {**fa, "cost": harmonic_cost(img, m._pixel(ro), P0)}, tune_fn, tol)
    frames = [fa]
    if not sharpen.spent(tuned):  # budget spent while tuning: answer from fa alone
        img, ro = m._frame(inst, "frame B")
        frames.append(duty_frame(img, m._pixel(ro)))
    good = [f for f in frames if f.get("ok")]
    if not good:
        return Result({}, 0.0, f"no tooth fits ({frames[0].get('why')})", debug={"frames": frames, "P0": P0})
    vals = [f["duty"] for f in good]
    value = float(np.mean(vals))
    f0 = good[0]
    g.check("G4 teeth", f0["n_fingers"] >= 5)
    g.check("G5 blur", f0["sigma_px"] <= max(3.0, 2 * tol * f0["width_px"]))
    g.check("G6 A/B", len(vals) == 2 and abs(vals[0] - vals[1]) / value <= tol / 4)
    g.check("G3b uniform", f0["width_spread"] <= tol / 2)
    g.check("G8 pitch vs 15 um", abs(f0["P_px"] * f0["pixel"] / P0 - 1) <= 0.01)
    g.check("G9 plausible", 0.2 <= value <= 0.8)
    g.check("polarity assumed", False)  # bright = raised, not proven in-run (see module docstring)
    tuned = tuned15 + tuned
    trace.emit("measure", "duty", params={"P0_um": P0 * 1e6, "hfw_um": hfw * 1e6, "tuned": tuned})
    why = (f"duty {value:.4f}: {f0.get('method', 'rim-box')} on {f0['n_fingers']} teeth at {hfw * 1e6:.1f} um, blur "
           f"{f0['sigma_px']:.1f} px, bright taken as raised; gates failed: {g.failed()}")
    return Result({"value": value}, g.confidence, why, debug={"frames": frames, "P0": P0, "focus": foc,
                                                              "tuned": tuned, "gates": g.passed})
