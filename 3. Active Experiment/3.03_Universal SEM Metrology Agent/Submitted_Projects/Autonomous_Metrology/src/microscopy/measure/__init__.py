"""Measure: one value in SI units, built from strategy/PLAYBOOK.md and strategy/challenges/*.md.

Implemented (all build-order packages, 1-11, in strategy/README.md):
    um-mems-pitch         4-edge comb fit over the whole comb in view         (strategy um-mems-pitch.md)
    um-pic-grating-pitch  anti-harmonic period + comb fit + Fourier check     (strategy um-pic-grating-pitch.md)
    um-lens-period        2-D lattice basis, ML frequency + projection comb   (strategy um-lens-period.md)
    um-lens-diameter      720 rim rays, erf fit with inside slope, circle fit (strategy um-lens-diameter.md)
    um-asic-pad           strip edge fits on 4 sides, line per side           (asic.py, strategy um-asic-pad.md)
    um-asic-m1..m4-width  k-th band from the window's left edge, stripe width  (asic.py; step count on the fake)
    um-mems-width, -gap   rim-box fit on every interior finger                (comb.py, strategies um-mems-*.md)
    um-pic-grating-duty   rim-box fit per tooth at ~11 periods, w / p         (duty.py, strategy um-pic-grating-duty.md)
    um-pic-spiral-pitch   rays from a phase-fitted centre, median period      (spiral.py)
    um-lens-pillar-diameter  lattice fold into one cell, half-rim radial edge (pillar.py)
    um-tilt-height        sidewall band at the start tilt, h = band / sin t   (bands.py)
    um-pic-cladding       two rim-box bands, oxide / nitride                  (bands.py)
All 16 challenges have a solver. A solver that finds nothing returns no answer; the orchestrator then submits its
placeholder (FALLBACK_VALUE), which scores 0 like no answer.

Once its measurement has run, a solver always returns a value (PLAYBOOK section 9); gates only set confidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from microscopy import trace
from microscopy.challenges import spec_for
from microscopy.instrument import Instrument
from microscopy.measure import disc as discmod
from microscopy.measure import opm
from microscopy.measure.lattice import measure_lattice
from microscopy.outage import keep_trying
from microscopy.types import Briefing, Result

__all__ = ["FALLBACK_VALUE", "Measurement", "measure_feature", "refocus", "solve"]

# The first view each solver acquires (hfw, m). Locate must leave the target inside it: tests/test_locate_recognise.py
# checks the miss against FOV_M / 2. Every solver reads its first view from here.
FOV_M = {
    "um-mems-pitch": 200e-6, "um-mems-width": 200e-6, "um-mems-gap": 200e-6, "um-tilt-height": 50e-6,
    "um-pic-grating-pitch": 15e-6, "um-pic-grating-duty": 15e-6, "um-pic-spiral-pitch": 500e-6,
    "um-pic-cladding": 20e-6, "um-asic-pad": 200e-6, "um-asic-m1-width": 60e-6, "um-asic-m2-width": 60e-6,
    "um-asic-m3-width": 60e-6, "um-asic-m4-width": 60e-6, "um-lens-diameter": 1.0e-3, "um-lens-period": 15e-6,
    "um-lens-pillar-diameter": 15e-6,
}
FALLBACK_VALUE = 1e-6  # placeholder the orchestrator submits when there is no answer: almost surely wrong
RES = "1024x768"
FOCUS_DWELL = 6e-7
MEASURE_DWELL = 1.5e-6


# One frame, not an A/B pair, for the stable measurements (um-mems-pitch, um-lens-period, um-lens-diameter); a second
# frame is taken only if the first one fails. Full pipeline on the fake, 8 dev seeds: the first frame alone passes
# the same cases with the same mean q (+-0.002) as the A/B mean. Recorded live stage frames, A vs B where both were
# accepted: lens diameter 0.00-0.01 % (5 pairs, one scored correct), mems pitch 0.00 %, lens period 0.09 % (tolerances
# 1-1.5 %). The repeat frame costs one round trip (~2.7 s live). The other solvers keep frame B: on real frames A and B
# disagreed by 3-74 % where those solvers were wrong (spiral, cladding, duty, ASIC, pillar), the only in-run warning.

# ---- instrument helpers -------------------------------------------------------------------------------------------

class _Known:
    """Control values known during one solve(): one GET /controls, then what every set reported as applied.

    WHY: the solvers read the controls before each stage move, focus step and tune (0-9 reads per run on the fake,
    full pipeline; ~0.3 s each live), although every value they read was set by this solve or unchanged since the
    first read. Nothing else writes to the instrument while solve() runs.
    """

    def __init__(self) -> None:
        self.values: dict = {}
        self.full = False  # values holds a complete GET /controls (plus later sets)
        self.budget = ""  # set when the instrument refused a tuning write (RunBudgetSpent): see note_budget


def note_budget(inst: Instrument, why: str) -> None:
    """Record that tuning stopped on a spent run budget; solve() then caps the confidence (see BUDGET_CONFIDENCE)."""
    known = _KNOWN.get(id(inst))
    if known is not None:
        known.budget = why


# A reading kept because the run budget stopped the tuning failed the check that started it (blur above sharpen's bar,
# where box fits drift ~1.5 % at twice the bar; or the MEMS edge methods more than tol / 2 apart): at most this.
BUDGET_CONFIDENCE = 0.5


_KNOWN: dict[int, _Known] = {}  # id(inst) -> known controls, only while solve() runs on that instrument


def _set(inst: Instrument, what: str, **values) -> None:
    out = keep_trying(lambda: inst.set(**values), what)
    known = _KNOWN.get(id(inst))
    if known is None:
        return
    applied = out.get("applied") if isinstance(out, dict) else None
    if isinstance(applied, dict) and all(k in applied for k in values):
        known.values.update(applied)  # the server's values: clamped to each control's range
    else:  # unexpected reply: forget what we knew, so the next read goes to the instrument
        known.values, known.full = {}, False


def _frame(inst: Instrument, what: str = "frame") -> tuple[np.ndarray, dict]:
    return keep_trying(inst.acquire, what)


def _controls(inst: Instrument) -> dict:
    known = _KNOWN.get(id(inst))
    if known is None:
        return keep_trying(inst.controls, "reading controls")
    if not known.full:
        known.values, known.full = dict(keep_trying(inst.controls, "reading controls")), True
    return dict(known.values)


def _control(inst: Instrument, key: str):
    """One control's value: known from this solve's sets or its one read, else read from the instrument."""
    known = _KNOWN.get(id(inst))
    if known is not None and key in known.values:
        return known.values[key]
    return _controls(inst)[key]


def _pixel(ro: dict) -> float:
    """Readout pixel wins; mismatches with hfw/1024 and 0.127/mag/1024 are logged (PLAYBOOK 8.1)."""
    if not ro.get("mag"):
        return float(ro["pixel"])
    p = float(ro.get("pixel") or 0.127 / float(ro["mag"]) / 1024)
    alt = 0.127 / float(ro["mag"]) / 1024
    if abs(p / alt - 1) > 1e-3:
        trace.emit("measure", "pixel_mismatch", params={"pixel": p, "from_mag": alt})
    return p


def _upright(inst: Instrument, img: np.ndarray, ro: dict, min_px: float, max_px: float) -> tuple[np.ndarray, dict]:
    """Make straight lines run up and down with srot, checking the sign on the next frame (strategy G2)."""
    return _upright_with(inst, img, ro, min_px, max_px)[:2]


def _upright_with(inst: Instrument, img: np.ndarray, ro: dict, min_px: float, max_px: float,
                  also: dict | None = None) -> tuple[np.ndarray, dict, bool]:
    """_upright; if it turns the scan, the controls in `also` ride on that write (one write, not two).

    Returns (frame, readouts, applied): applied = `also` is set and the frame was taken with it. Not applied (no turn
    needed): the caller still has to set `also`."""
    phi, snr = opm.line_angle(img, min_px, max_px)
    if snr < 8 or abs(phi) < math.radians(3):
        return img, ro, not also
    s0 = float(_controls(inst).get("srot", 0.0))
    _set(inst, "turning the lines upright", srot=s0 - phi, **(also or {}))
    img2, ro2 = _frame(inst, "orientation check")
    phi2, _ = opm.line_angle(img2, min_px, max_px)
    if abs(phi2) > abs(phi):  # wrong sign: rotate the other way
        _set(inst, "turning the lines upright (other sign)", srot=s0 + phi)
        img2, ro2 = _frame(inst, "orientation check")
    trace.emit("measure", "upright", params={"phi_deg": math.degrees(phi), "after_deg": math.degrees(phi2)})
    return img2, ro2, True


@dataclass
class Gates:
    passed: dict[str, bool] = field(default_factory=dict)

    def check(self, name: str, ok: bool) -> bool:
        self.passed[name] = bool(ok)
        return bool(ok)

    @property
    def confidence(self) -> float:
        return sum(self.passed.values()) / max(len(self.passed), 1)

    def failed(self) -> list[str]:
        return [k for k, v in self.passed.items() if not v]


# ---- focus ladder on spectral peak power (grating 3.0 / lens-period 3.3) -------------------------------------------

def _peak_power(img: np.ndarray, min_px: float, max_px: float) -> tuple[float, float]:
    """(log power, snr) of the strongest periodic component with a period in [min_px, max_px]."""
    a = np.asarray(img, np.float64)
    a = a - a.mean()
    h, w = a.shape
    p = np.abs(np.fft.rfft2(a * np.outer(np.hanning(h), np.hanning(w)))) ** 2
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    fr = np.hypot(fx, fy)
    band = (fr >= 1 / max_px) & (fr <= 1 / min_px)
    if not band.any():
        return -math.inf, 0.0
    pk = float(p[band].max())
    return math.log(max(pk, 1e-300)), pk / max(float(np.median(p[band])), 1e-300)


def focus_ladder(inst: Instrument, min_px: float, max_px: float, step: float = 25e-6, strong_snr: float = 200.0,
                 max_out: int = 5, first: tuple[float, float] | None = None) -> dict:
    """Find the signal window by stepping outward, then bracket and fit a parabola to log peak power.

    Deviation from the strategies (PLAYBOOK section 1 trade rule): if the first frame's peak is already strong
    (snr >= strong_snr), the 4-frame bracket is skipped. A period is the position of a spectral peak, which blur
    does not move, so the bracket's ~12 s (2.4 % of the score) buys nothing once the peak is clearly measurable.
    """
    return focus_ladder_frame(inst, min_px, max_px, step, strong_snr, max_out, first)[0]


def focus_ladder_frame(inst: Instrument, min_px: float, max_px: float, step: float = 25e-6,
                       strong_snr: float = 200.0, max_out: int = 5, first: tuple[float, float] | None = None,
                       then: dict | None = None) -> tuple[dict, tuple[np.ndarray, dict] | None]:
    """focus_ladder, plus (1) the controls in `then` ride on its last write (the focus at the vertex, or a write of
    their own if the focus does not change), and (2) its last frame, if that was taken at the final focus and nothing
    was set after it (else None): the caller's next frame at these settings would be a repeat of it."""
    f_start = float(_control(inst, "focus"))
    seen: dict[float, tuple[float, float]] = {}
    cur = [f_start]
    last: list = [None, None]  # focus of the last frame taken here, (frame, readouts)

    def go(fz: float, what: str, extra: dict | None = None) -> None:
        if fz != cur[0] or extra:
            _set(inst, what, **({"focus": fz} if fz != cur[0] else {}), **(extra or {}))
            cur[0] = fz
            if extra:
                last[0] = None

    def read(fz: float) -> tuple[float, float]:
        if fz not in seen:
            go(fz, "focus step")
            img, ro = _frame(inst, "focus frame")
            seen[fz] = _peak_power(img, min_px, max_px)
            last[0], last[1] = fz, (img, ro)
        return seen[fz]

    def done(fz: float, what: str, out: dict):
        go(fz, what, then)
        return out, (last[1] if last[0] == fz else None)

    if first is not None:  # the caller already read the peak at the current focus
        seen[f_start] = first
    _lp, snr = read(f_start)
    f0 = f_start if snr >= 6 else None
    if f0 is None:
        for i in range(1, max_out + 1):
            for sgn in (1, -1):
                fz = f_start + sgn * i * step
                if read(fz)[1] >= 6:
                    f0 = fz
                    break
            if f0 is not None:
                break
    if f0 is None:
        return done(f_start, "focus back to start", {"focus": f_start, "frames": len(seen), "found": False})
    if seen[f0][1] >= strong_snr:
        return done(f0, "focus", {"focus": f0, "frames": len(seen), "found": True, "bracket": False,
                                  "snr": seen[f0][1]})
    for d in (-step, -step / 2, step / 2, step):
        read(f0 + d)
    best = f0
    for _ in range(2):
        pts = sorted((fz, v[0]) for fz, v in seen.items() if v[1] >= 6)
        if len(pts) < 3:
            break
        z = np.array([q[0] for q in pts])
        y = np.array([q[1] for q in pts])
        c = np.polyfit(z - f0, y, 2)
        if c[0] >= 0:
            best = float(z[int(np.argmax(y))])
            break
        vert = f0 - c[1] / (2 * c[0])
        if z.min() <= vert <= z.max():
            best = float(vert)
            break
        read(z.max() + step if vert > z.max() else z.min() - step)
        best = float(z[int(np.argmax(y))])
    return done(best, "focus at vertex", {"focus": best, "frames": len(seen), "found": True, "bracket": True})


def _edge_strength(img: np.ndarray, smooth_px: float = 6.0) -> float:
    """Mean of the strongest 0.5 % of smoothed gradients, minus the median: the sharpness of whatever edges there are.

    Tenengrad on the raw frame was flat with focus at 60 um (pixel noise over the whole frame outweighs a target
    that fills 4 % of it). Smoothing 6 px keeps the blurred target's outline measurable far from focus: on the fake
    lens field at 60 um this fell steadily from focus out to +-750 um on every seed tried (2 px: flat past 150 um).
    """
    from scipy import ndimage

    g = ndimage.gaussian_gradient_magnitude(opm.as_float(img), smooth_px)
    top = np.partition(g.ravel(), -int(0.005 * g.size))[-int(0.005 * g.size):]
    return float(np.mean(top) - np.median(g))


def _hill_focus(inst: Instrument, step: float, max_steps: int, then: dict | None = None) -> tuple[float, int]:
    """Step focus in the improving direction until the edge strength drops, then a parabola through the top three.

    The first frame is taken at the current focus (no write), then one step up. `then`: controls that ride on the
    last write (the focus at the peak), e.g. the caller's next view."""
    f0 = float(_control(inst, "focus"))
    seen: dict[float, float] = {}
    cur = [f0]

    def score(fz: float) -> float:
        if fz not in seen:
            if fz != cur[0]:
                _set(inst, "coarse focus step", focus=fz)
                cur[0] = fz
            img, _ = _frame(inst, "coarse focus frame")
            seen[fz] = math.log(max(_edge_strength(img), 1e-12))
        return seen[fz]

    s0 = score(f0)  # here first: it needs no write (scored after f0 + step, it cost one to come back)
    d = step if score(f0 + step) > s0 else -step
    f = f0
    for _ in range(max_steps):
        if score(f + d) <= score(f):
            break
        f += d
    best = max(seen, key=seen.get)
    z = [best - step, best, best + step]
    if all(q in seen for q in z):
        y = [seen[q] for q in z]
        den = y[0] - 2 * y[1] + y[2]
        if den < 0:
            best = float(best + 0.5 * step * (y[0] - y[2]) / den)
    if best != cur[0] or then:
        _set(inst, "coarse focus", **({"focus": best} if best != cur[0] else {}), **(then or {}))
    return best, len(seen)


def coarse_focus(inst: Instrument, hfw: float = 60e-6, step: float = 150e-6, then: dict | None = None) -> dict:
    """Focus coarse enough for the 15 um spectral ladder to see the lattice: 60 um view, 150 um steps, parabola.

    After align + locate the fake's focus was 18-538 um off for lens-period (dev seeds), which blurs a 0.5 um
    lattice to nothing at 15 um; the ladder there (+-125 um reach) then locked onto noise at twice the period.
    `then`: controls set together with the final focus (the caller's next view).
    """
    _set(inst, "coarse focus view", mag=0.127 / hfw, res=RES, dwell=FOCUS_DWELL)
    start = float(_control(inst, "focus"))
    f, n = _hill_focus(inst, step, 8, then)
    out = {"start": start, "focus": f, "frames": n}
    trace.emit("measure", "coarse_focus", params=out)
    return out


# ---- um-mems-pitch -------------------------------------------------------------------------------------------------

def _band_rows(img: np.ndarray, phi: float, period_px: float) -> slice:
    """Rows of the overlap band: the longest run of 16-row blocks at the maximum edge density (strategy step 3)."""
    h = img.shape[0]
    counts = []
    for r0 in range(0, h - 15, 16):
        f = opm.sheared_profile(img[r0:r0 + 16], phi)
        e = opm.dog_edges(f, 1.0, rel=0.3, min_sep=3)
        counts.append(len(e.x))
    counts = np.array(counts, float)
    # Reference = 75th percentile, not the maximum: one noisy block with extra edges set the bar on fake seeds 6
    # and 8 and left a 12-24 row band.
    ref = float(np.percentile(counts, 75))
    if ref <= 0:
        return slice(0, h)
    on = counts >= 0.85 * ref
    best, cur, start, best_start = 0, 0, 0, 0
    for i, v in enumerate(on):
        if v:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, best_start = cur, start
        else:
            cur = 0
    lo, hi = best_start * 16, (best_start + best) * 16
    trim = min(8, (hi - lo) // 8)
    if hi - lo - 2 * trim < 100:  # strategy: the band must hold >= 100 rows; else use every row
        return slice(0, h)
    return slice(lo + trim, hi - trim)


def _texture_box(img: np.ndarray) -> tuple[slice, slice] | None:
    """Bounding box of the largest region with dense vertical edges (the comb), from smoothed |d/dx|.

    Locate can leave the comb 100-150 um off centre (fake seeds 1-9, main's locate), so at a 200 um view the comb
    fills a corner. Averaging rows and columns over the empty part buries the comb's edges.
    """
    from scipy import ndimage

    a = ndimage.gaussian_filter(opm.as_float(img), 1.0)
    e = ndimage.gaussian_filter(np.abs(np.diff(a, axis=1, append=a[:, -1:])), 12)
    hi = float(np.percentile(e, 99))
    lo = float(np.median(e))
    if hi <= 2 * lo:
        return None
    m = e > lo + 0.3 * (hi - lo)
    lab, n = ndimage.label(m)
    if n == 0:
        return None
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    sl = ndimage.find_objects(lab)[k - 1]
    return sl[0], sl[1]


def _centre_on_box(inst: Instrument, box: tuple[slice, slice], ro: dict, what: str, dead_frac: float = 0.1,
                   also: dict | None = None) -> bool:
    """Move the stage so the box centre sits at the frame centre (srot = rot = tilt = 0 only); True if it moved.

    also: controls to set as well, moved or not, in the same write as the stage (the zoom that follows a centring:
    one write instead of two)."""
    ctl = _controls(inst)
    moved = all(abs(float(ctl.get(k, 0.0))) < 1e-6 for k in ("srot", "rot", "tilt"))
    p = _pixel(ro)
    u = (box[1].start + box[1].stop) / 2
    v = (box[0].start + box[0].stop) / 2
    moved = moved and not (abs(u - 511.5) <= dead_frac * 1024 and abs(v - 383.5) <= dead_frac * 768)
    stage = {"stageX": float(ctl["stageX"]) - (u - 511.5) * p,
             "stageY": float(ctl["stageY"]) - (v - 383.5) * p} if moved else {}
    if stage or also:
        _set(inst, what, **stage, **(also or {}))
    return moved


def _mems_pitch_frame(img: np.ndarray, pixel: float) -> dict:
    a = opm.as_float(img)
    box = _texture_box(a)
    if box is not None and (box[1].stop - box[1].start) >= 200 and (box[0].stop - box[0].start) >= 100:
        a = a[box]
    phi, snr = opm.line_angle(a, 6, 400)
    pc0 = opm.harmonic_period(np.stack([opm.sheared_profile(a[r:r + 32], phi)
                                        for r in range(0, a.shape[0] - 31, 32)]), 8, 500)
    if pc0 is None:
        return {"ok": False, "why": "no period"}
    phi = opm.refine_angle(a, phi, pc0.period)
    band = _band_rows(a, phi, pc0.period)
    f = opm.sheared_profile(a, phi, band, reducer=np.median)
    stack = np.stack([opm.sheared_profile(a[r:r + 16], phi) for r in range(band.start, band.stop - 15, 16)])
    pc = opm.harmonic_period(stack, 8, 500) or pc0
    edges = opm.dog_edges(f, 1.5, rel=0.25, min_sep=3)
    # drop edges within 2 % of the frame border
    keep = (edges.x > 0.02 * len(f)) & (edges.x < 0.98 * len(f))
    x, s = edges.x[keep], edges.sign[keep]
    if len(x) < 8:
        return {"ok": False, "why": f"{len(x)} edges"}
    interval = float(np.median(np.diff(x)))
    per_p = pc.period / interval
    # P = edge to 4th edge. If the strongest repeat holds only 2 edges (symmetric comb), the motif is 2 of them.
    P0 = pc.period if per_p > 3 else 2 * pc.period
    fit = opm.comb_fit(x, s, P0, max_types=4)
    if fit is None:
        return {"ok": False, "why": "comb fit failed"}
    acf = opm._acf(f)
    p_acf = opm._acf_peak(acf, fit.period, 0.2)
    cos = math.cos(phi)
    diffs = np.diff(x)
    motif = {m: float(np.median(np.abs(diffs[:-m] - diffs[m:]))) if len(diffs) > m else math.inf for m in range(2, 7)}
    return {"ok": True, "P_px": fit.period * cos, "P_acf_px": p_acf * cos, "se_px": fit.se, "rms_px": fit.rms,
            "per_type_px": [p * cos for p in fit.per_type], "n_edges": fit.n_edges, "n_types": fit.n_types,
            "phi_deg": math.degrees(phi), "angle_snr": snr, "band_rows": band.stop - band.start,
            "interval_px": interval, "min_interval_px": float(np.min(diffs)), "motif": motif,
            "periods_in_view": len(f) / fit.period, "edges_per_period": fit.period / interval,
            "doubt": pc.doubt, "pixel": pixel}


def _finger_pitch_frame(img: np.ndarray, pixel: float) -> dict:
    """Moving-finger pitch from comb.comb_frame: the comb period its fingers and gaps add up to.

    Sandbox seed 1 (2026-12-17): on three frames where _mems_pitch_frame read 4.99, 2.02 and 2.01 um (it fitted the
    texture of the backbone bar, which filled the middle of the view), this read 17.443, 17.447 and 17.448 um; the
    old main's finger-edge method read 17.444 um. comb_frame refuses a reading unless two fingers plus both gaps
    add up to the period (closure), so a period that is not the moving-finger pitch does not pass.
    P_centres_px is the same pitch from finger centres two apart (independent of the autocorrelation).
    """
    from microscopy.measure import comb

    f = comb.comb_frame(img, pixel, "width")
    if not f.get("ok") or not math.isfinite(f.get("period_px", math.nan)):
        return {"ok": False, "why": f.get("why", "no period")}
    c = np.asarray(f["centres_px"], float)
    two = c[2:] - c[:-2]
    two = two[np.isfinite(two)]
    return {"ok": True, "P_px": float(f["period_px"]), "pixel": pixel, "n_fingers": int(f["n_fingers"]),
            "P_centres_px": float(np.median(two)) if len(two) else math.nan, "closure": float(f["closure"]),
            "phi_deg": f["phi_deg"], "transposed": bool(f.get("transposed", False))}


def _solve_mems_pitch_fingers(inst: Instrument, first: dict, hfw: float) -> Result:
    """um-mems-pitch from the finger reading of the frame in view (first) and of a second frame."""
    g = Gates()
    tol = 0.01
    img_b, ro_b = _frame(inst, "frame B")
    frames = [first, _finger_pitch_frame(img_b, _pixel(ro_b))]
    good = [f for f in frames if f.get("ok")]
    vals = [f["P_px"] * f["pixel"] for f in good]
    value = float(np.mean(vals))
    g.check("G4 fingers", first["n_fingers"] >= 6)  # three periods of fingers at least
    g.check("G5 closure", abs(first["closure"] - 1) <= tol)
    g.check("G6 A/B", len(vals) == 2 and abs(vals[0] - vals[1]) / value <= tol / 4)
    g.check("G8 centres", abs(first["P_centres_px"] / first["P_px"] - 1) <= tol / 2)  # NaN fails
    g.check("G9 plausible", 4e-6 < value < 6e-5)
    why = (f"comb period from {first['n_fingers']} fingers (width + gaps close to {first['closure']:.4f}, "
           f"hfw {hfw * 1e6:.0f} um); gates failed: {g.failed() or 'none'}")
    return Result({"value": value}, g.confidence, why, debug={"frames": frames, "gates": g.passed, "method": "fingers"})


def _edge_pitch_frame(img: np.ndarray, pixel: float) -> dict:
    """_mems_pitch_frame, with its ValueError (an empty sheared profile, seen on real sandbox frames) as not ok."""
    try:
        return _mems_pitch_frame(img, pixel)
    except ValueError as e:
        return {"ok": False, "why": f"edge fit raised {e}"}


def solve_mems_pitch(inst: Instrument) -> Result:
    g = Gates()
    hfw = FOV_M["um-mems-pitch"]
    _set(inst, "full-comb view", mag=0.127 / hfw, res=RES, dwell=2e-6)
    img, ro = _frame(inst, "comb check frame")
    box = _texture_box(img)
    if box is not None and _centre_on_box(inst, box, ro, "centre the comb"):
        img, ro = _frame(inst, "centred comb frame")
    img, ro = _upright(inst, img, ro, 6, 400)
    # The finger reading first: it checks itself (closure) and was right on real frames where the edge fit below, the
    # strategy's method, locked onto other periodic texture. On the fake both pass every dev seed (finger reading
    # within 0.11 %, edge fit within 0.05 %); the edge fit stays as the fallback.
    fingers = _finger_pitch_frame(img, _pixel(ro))
    if fingers.get("ok"):
        return _solve_mems_pitch_fingers(inst, fingers, hfw)
    m = _edge_pitch_frame(img, _pixel(ro))
    if m.get("ok"):
        # hfw: >= 8 periods, narrowest interval >= 8 px (strategy G4); else keep 200 um
        P_m = m["P_px"] * _pixel(ro)
        min_int_m = m["min_interval_px"] * _pixel(ro)
        # largest view (<= 200 um) whose narrowest interval is still >= 8 px, but never fewer than 8 periods
        want = max(min(200e-6, min_int_m * 1024 / 8), 8.8 * P_m)
        if abs(want / hfw - 1) > 0.15:
            hfw = want
            _set(inst, "measurement view", mag=0.127 / hfw)
            img, ro = _frame(inst, "frame A")
            m = _edge_pitch_frame(img, _pixel(ro))
    frames = [m]
    if not m.get("ok"):  # one frame (see the note above _Known); a second only if the first failed
        img_b, ro_b = _frame(inst, "frame B")
        frames.append(_edge_pitch_frame(img_b, _pixel(ro_b)))
    good = [f for f in frames if f.get("ok")]
    if not good:
        return Result({}, 0.0, "no comb edges found", debug={"frames": frames})
    vals = [f["P_px"] * f["pixel"] for f in good]
    value = float(np.mean(vals))
    f0 = good[0]
    tol = 0.01
    g.check("G3 motif", f0["motif"].get(4, math.inf) <= 1.5 and 3.3 <= f0["edges_per_period"] <= 4.7)
    g.check("G4 sampling", f0["periods_in_view"] >= 8 and f0["min_interval_px"] >= 8)
    g.check("G7 precision", f0["se_px"] / f0["P_px"] <= tol / 4 and f0["rms_px"] <= 0.5 * 2)
    g.check("G8 acf", abs(f0["P_acf_px"] - f0["P_px"]) / f0["P_px"] <= tol / 3)
    g.check("G9 plausible", 4e-6 < value < 6e-5)
    why = (f"comb fit over {f0['n_edges']} edges ({f0['periods_in_view']:.1f} periods, hfw {hfw * 1e6:.0f} um); "
           f"gates failed: {g.failed() or 'none'}")
    return Result({"value": value}, g.confidence, why, debug={"frames": frames, "gates": g.passed})


# ---- um-pic-grating-pitch ------------------------------------------------------------------------------------------

def _toothed_span(f: np.ndarray, p: float) -> slice:
    """Largest run of columns whose local periodic energy is >= 30 % of the maximum."""
    from scipy import ndimage

    g = f - ndimage.uniform_filter1d(f, max(round(p), 3))
    env = ndimage.gaussian_filter1d(g * g, 2 * p)
    on = env >= 0.3 * env.max()
    best, cur, start, bs = 0, 0, 0, 0
    for i, v in enumerate(on):
        if v:
            start = i if cur == 0 else start
            cur += 1
            if cur > best:
                best, bs = cur, start
        else:
            cur = 0
    return slice(bs, bs + best)


def _grating_frame(img: np.ndarray, pixel: float, min_px: float, max_px: float) -> dict:
    a = opm.as_float(img)
    phi, snr = opm.line_angle(a, min_px, max_px)
    stack0 = np.stack([opm.sheared_profile(a[r:r + 48], phi) for r in range(0, a.shape[0] - 47, 48)])
    pc0 = opm.harmonic_period(stack0, min_px, max_px)
    if pc0 is None:
        return {"ok": False, "why": "no period"}
    phi = opm.refine_angle(a, phi, pc0.period)
    stack = np.stack([opm.sheared_profile(a[r:r + 48], phi) for r in range(0, a.shape[0] - 47, 48)])
    # keep row bands with energy (toothed region), at least half of them
    e = np.array([np.var(s - np.convolve(s, np.ones(9) / 9, "same")) for s in stack])
    rows_ok = e >= 0.3 * e.max()
    stack = stack[rows_ok]
    f_full = stack.mean(axis=0)
    span = _toothed_span(f_full, pc0.period)
    if span.stop - span.start < 4 * pc0.period:
        span = slice(0, len(f_full))
    pc = opm.harmonic_period(stack[:, span], min_px, max_px) or pc0
    f = f_full[span]
    edges = opm.dog_edges(f, max(1.5, pc.period / 40), rel=0.4, min_sep=max(3.0, pc.period / 10))
    fit = opm.comb_fit(edges.x, edges.sign, pc.period, max_types=4)
    p_four = opm.fourier_period(f, fit.period if fit else pc.period)
    cos = math.cos(phi)
    if fit is None:
        return {"ok": False, "why": "comb fit failed", "P2_px": p_four * cos}
    half = len(f) // 2
    chirp = (opm.fourier_period(f[:half], p_four, span=0.05), opm.fourier_period(f[half:], p_four, span=0.05))
    return {"ok": True, "P1_px": fit.period * cos, "P2_px": p_four * cos, "se_px": fit.se, "rms_px": fit.rms,
            "m": pc.m, "gains": pc.gains, "doubt": pc.doubt, "phi_deg": math.degrees(phi), "snr": snr,
            "n_edges": fit.n_edges, "periods": len(f) / fit.period, "chirp": abs(chirp[0] / chirp[1] - 1),
            "pixel": pixel}


def _edges_off(f: dict, tol: float) -> bool:
    """True when a frame's edge period P1 and its Fourier period P2 differ by more than gate G8 allows (tol / 3).

    The Fourier period is then the one to trust. Sandbox photonic seed 1 (2026-12-17, truth 928 nm, tolerance 1 %),
    two runs whose 15 um views sat on different parts of the grating at the same sharpness (log peak power 38.56 and
    38.57): where the view held the grating's weak end, P1 read 938, 910, 915 nm against P2 926, 927, 923 nm; on the
    other view both read 925-929 nm. An edge fit needs every edge found; the spectral peak does not.
    """
    return abs(f["P2_px"] - f["P1_px"]) / f["P1_px"] > tol / 3


def solve_grating_pitch(inst: Instrument) -> Result:
    g = Gates()
    hfw = FOV_M["um-pic-grating-pitch"]
    _set(inst, "15 um view", mag=0.127 / hfw, res=RES, dwell=FOCUS_DWELL)
    pix = hfw / 1024
    min_px, max_px = 0.26e-6 / pix, 3.1e-6 / pix  # strategy: period 0.26-3.1 um
    min_px = max(min_px, 6.0)
    foc, last = focus_ladder_frame(inst, min_px, max_px)
    img, ro = last or _frame(inst, "upright check")  # the ladder's last frame, if taken at the focus it left
    # The measurement dwell rides on the scan-rotation write if there is one; that frame is then frame A.
    img, ro, at_dwell = _upright_with(inst, img, ro, min_px, max_px, also={"dwell": MEASURE_DWELL})
    if not at_dwell:
        _set(inst, "measurement dwell", dwell=MEASURE_DWELL)
    tol = 0.01
    frames = []
    for name in ("frame A", "frame B"):
        im, r = (img, ro) if at_dwell and name == "frame A" else _frame(inst, name)
        frames.append(_grating_frame(im, _pixel(r), min_px, max_px))
    good = [f for f in frames if f.get("ok")]
    if not good:
        fb = [f["P2_px"] * f.get("pixel", pix) for f in frames if "P2_px" in f]
        if not fb:
            return Result({}, 0.0, "no grating period found", debug={"frames": frames, "focus": foc})
        return Result({"value": float(np.mean(fb))}, 0.1, "Fourier period only (edges failed)",
                      debug={"frames": frames})
    fourier = any(_edges_off(f, tol) for f in good)
    vals = [f["P2_px" if fourier else "P1_px"] * f["pixel"] for f in good]
    value = float(np.mean(vals))
    f0 = good[0]
    g.check("G4 sampling", f0["P1_px"] >= 20 and f0["periods"] >= 8)
    g.check("G6 A/B", len(vals) == 2 and abs(vals[0] - vals[1]) / value <= tol / 4
            and len({f["m"] for f in good}) == 1)
    g.check("G7 precision", f0["se_px"] / f0["P1_px"] <= tol / 4)
    g.check("G8 fourier", not fourier)
    g.check("harmonic doubt", not f0["doubt"])
    g.check("chirp", f0["chirp"] <= 0.003)
    g.check("G9 plausible", 0.26e-6 <= value <= 3.1e-6)
    how = "Fourier period (the edge fit differs from it)" if fourier else "grating comb fit"
    why = (f"{how} on {f0['n_edges']} edges, m={f0['m']} (anti-harmonic), {f0['periods']:.0f} periods; "
           f"gates failed: {g.failed() or 'none'}")
    return Result({"value": value}, g.confidence, why, debug={"frames": frames, "focus": foc, "gates": g.passed})


# ---- um-lens-period ------------------------------------------------------------------------------------------------

def lattice_focus(inst: Instrument, min_px: float, max_px: float) -> dict:
    """Focus on a lattice at the current 15 um view: coarse focus if the lattice is weak, then the ladder."""
    return lattice_focus_frame(inst, min_px, max_px)[0]


def lattice_focus_frame(inst: Instrument, min_px: float, max_px: float,
                        then: dict | None = None) -> tuple[dict, tuple[np.ndarray, dict] | None]:
    """lattice_focus; `then` rides on its last write, and its last frame comes back if it was taken at the final
    settings (focus_ladder_frame), else None."""
    hfw = 0.127 / float(_control(inst, "mag"))
    img, ro = _frame(inst, "lattice check frame")
    first = _peak_power(img, min_px, max_px)
    check = (img, ro)
    cf = None
    # Lattice peak SNR on the fake (dev seeds, 15 um view): 3e5-8e5 in focus, >= 1e5 within ~50 um on every seed,
    # 30-2500 at 131 um. Below 1e5 focus may be past the 15 um ladder's reach, so focus coarsely first; the same
    # bar decides whether the ladder may skip its bracket (at 200, it measured 131 um out of focus: +2.5 %).
    # Calibrated on the fake only: live SNR scale is unknown, and a low bar there costs ~9 s, not the answer.
    strong = 1e5
    if first[1] < strong:
        cf = coarse_focus(inst, then={"mag": 0.127 / hfw, "res": RES, "dwell": FOCUS_DWELL})  # back to 15 um
        first = check = None
    foc, frame = focus_ladder_frame(inst, min_px, max_px, strong_snr=strong, first=first, then=then)
    foc["coarse"] = cf
    if frame is None and check is not None and not foc.get("bracket") and not then:
        frame = check  # strong at once: the ladder took no frame and set nothing, so the check frame is current
    return foc, frame


def solve_lens_period(inst: Instrument) -> Result:
    g = Gates()
    hfw = FOV_M["um-lens-period"]
    pix = hfw / 1024
    min_px, max_px = max(0.135e-6 / pix, 5.0), 1.4e-6 / pix  # plausibility band 0.135-1.4 um
    _set(inst, "15 um view", mag=0.127 / hfw, res=RES, dwell=FOCUS_DWELL)
    foc, _ = lattice_focus_frame(inst, min_px, max_px, then={"dwell": 1e-6})  # measurement dwell on its last write
    frames, lats = [], []
    for name in ("frame A", "frame B"):
        if frames and frames[0] is not None:
            break  # one frame (see the note above _Known); a second only if the first failed
        im, r = _frame(inst, name)
        lat = measure_lattice(im, min_px, max_px)
        p = _pixel(r)
        lats.append((lat, p))
        frames.append(None if lat is None else {"a_x": lat.a_x * p, "a_y": lat.a_y * p, "comb_x": lat.comb_x * p,
                                                "comb_y": lat.comb_y * p, "snr": lat.snr,
                                                "ortho_err_deg": lat.ortho_err_deg, "diag_ok": lat.diag_ok,
                                                "subharmonic": lat.subharmonic, "notes": lat.notes})
    good = [f for f in frames if f]
    if not good:
        return Result({}, 0.0, "no lattice found", debug={"focus": foc})
    ax = float(np.mean([f["a_x"] for f in good]))
    ay = float(np.mean([f["a_y"] for f in good]))
    a = (ax + ay) / 2
    tol = 0.015
    iso = abs(ax - ay) / a <= tol / 3
    value = a if iso else ax
    f0 = good[0]
    g.check("G3 square", abs(f0["ortho_err_deg"]) <= 1.5 and f0["diag_ok"])
    g.check("G3b no sub-harmonic", not f0["subharmonic"])
    g.check("G8 isotropy", iso)
    cb = np.nanmean([f0["comb_x"], f0["comb_y"]])
    g.check("G8 comb", math.isfinite(cb) and abs(cb - a) / a <= tol / 3)
    g.check("G9 plausible", 0.135e-6 <= value <= 1.4e-6)
    why = (f"square lattice a_x={ax * 1e9:.2f} nm a_y={ay * 1e9:.2f} nm (ML frequency); "
           f"gates failed: {g.failed() or 'none'}")
    return Result({"value": value}, g.confidence, why, debug={"frames": frames, "focus": foc, "gates": g.passed})


# ---- um-lens-diameter ----------------------------------------------------------------------------------------------

# Rim rays per circle fit (each ray is one erf fit; 720 rays: 2.6-3.1 s per live frame). On the same frames, 360 rays vs
# 720: recorded live lens frames (3 scored, 3 sandbox) radius within 0.043 px of ~300 px (0.014 %, tolerance 1 %),
# same rim rms (0.35-0.49 px); fake seeds 1-4, 6-9, 11-14 within 0.01 %, mean |error| 5.0e-4 vs 5.2e-4 with 720. Half
# the CPU. The 1 mm view only sizes the next view and the 2 % coarse gate: 180 rays (within 0.043 px live too).
RAYS, RAYS_COARSE = 360, 180


def solve_lens_diameter(inst: Instrument) -> Result:
    g = Gates()
    hfw0 = FOV_M["um-lens-diameter"]
    _set(inst, "wide view", mag=0.127 / hfw0, res=RES, dwell=1e-6)
    img, ro = _frame(inst, "coarse lens frame")
    p0 = _pixel(ro)
    c = discmod.coarse_disc(img)
    if c is None:
        return Result({}, 0.0, "no disc in the 1 mm view")
    cd = discmod.measure_disc(img, c, n_rays=RAYS_COARSE) or c
    D0 = 2 * cd.r * p0
    # whole lens in frame with margin: hfw = 1.7 D, and the frame height (0.75 hfw) must hold D with 5 % margin
    hfw = max(1.7 * D0, D0 / 0.75 * 1.1)
    # recentre on the lens (stage moves at srot = rot = tilt = 0 only; otherwise trust the centre we are at)
    ctl = _controls(inst)
    moved = False
    if all(abs(float(ctl.get(k, 0.0))) < 1e-6 for k in ("srot", "rot", "tilt")):
        dx = -(cd.x - 511.5) * p0
        dy = -(cd.y - 383.5) * p0
        _set(inst, "lens view", stageX=float(ctl["stageX"]) + dx, stageY=float(ctl["stageY"]) + dy,
             mag=0.127 / hfw, dwell=1.5e-6)
        moved = True
    else:
        _set(inst, "lens view", mag=0.127 / hfw, dwell=1.5e-6)
    vals, frames = [], []
    for name in ("frame A", "frame B"):
        if vals:
            break  # one frame (see the note above _Known); a second only if the first failed
        im, r = _frame(inst, name)
        p = _pixel(r)
        d = discmod.measure_disc(im, n_rays=RAYS)
        if d is None or not math.isfinite(d.r):
            frames.append(None)
            continue
        vals.append(2 * d.r * p)
        frames.append({"D": 2 * d.r * p, "D_prof": 2 * d.r_prof * p, "rms_um": d.rms * p * 1e6, "rays": d.rays,
                       "gap_deg": d.gap_deg, "sigma_px": d.sigma_px, "notes": d.notes, "pixel": p})
    if not vals:
        return Result({"value": D0}, 0.1, "fine fit failed: coarse 1 mm-view diameter", debug={"D0": D0})
    value = float(np.mean(vals)) if len(vals) < 2 or abs(vals[0] - vals[1]) / np.mean(vals) <= 0.0025 \
        else float(np.median(vals))
    f0 = next(f for f in frames if f)
    tol = 0.01
    g.check("G4 rays", f0["rays"] >= RAYS * 300 / 720 and f0["gap_deg"] <= 30)  # 300 of 720 before
    g.check("G5 sharp", f0["sigma_px"] <= 2.5)
    g.check("G7 rim rms", f0["rms_um"] <= max(0.45, 0.6 * f0["pixel"] * 1e6))
    g.check("G8 profile", math.isfinite(f0["D_prof"]) and abs(f0["D_prof"] - f0["D"]) / f0["D"] <= tol / 3)
    g.check("G8 coarse", abs(D0 - value) / value <= 0.02)
    why = (f"circle fit to {f0['rays']} rim rays (erf with inside slope), hfw {hfw * 1e6:.0f} um, moved={moved}; "
           f"gates failed: {g.failed() or 'none'}")
    return Result({"value": value}, g.confidence, why, debug={"frames": frames, "D0": D0, "gates": g.passed})


def _asic(name: str):
    from microscopy.measure import asic

    if name == "pad":
        return asic.solve_pad
    return lambda inst: asic.solve_track(inst, int(name))


def _comb(quantity: str):
    def run(inst):
        from microscopy.measure import comb

        return comb.solve_comb(inst, quantity)

    return run


def _duty(inst):
    from microscopy.measure import duty

    return duty.solve_duty(inst)


def _bands(name: str):
    def run(inst):
        from microscopy.measure import bands

        return bands.solve_cladding(inst) if name == "cladding" else bands.solve_tilt_height(inst)

    return run


def _pillar(inst):
    from microscopy.measure import pillar

    return pillar.solve_pillar(inst)


def _spiral(inst):
    from microscopy.measure import spiral

    return spiral.solve_spiral(inst)


SOLVERS = {
    "um-pic-spiral-pitch": _spiral,
    "um-lens-pillar-diameter": _pillar,
    "um-pic-cladding": _bands("cladding"),
    "um-tilt-height": _bands("tilt"),
    "um-pic-grating-duty": _duty,
    "um-mems-width": _comb("width"),
    "um-mems-gap": _comb("gap"),
    "um-asic-pad": _asic("pad"),
    "um-asic-m1-width": _asic("1"),
    "um-asic-m2-width": _asic("2"),
    "um-asic-m3-width": _asic("3"),
    "um-asic-m4-width": _asic("4"),
    "um-mems-pitch": solve_mems_pitch,
    "um-pic-grating-pitch": solve_grating_pitch,
    "um-lens-period": solve_lens_period,
    "um-lens-diameter": solve_lens_diameter,
}


def solve(inst: Instrument, briefing: Briefing) -> Result:
    spec = spec_for(briefing)
    fn = SOLVERS.get(spec.challenge_id)
    if fn is None:
        res = Result({}, 0.0, f"{spec.challenge_id}: not built yet on this branch (strategy written, no code)")
    else:
        known = _KNOWN[id(inst)] = _Known()  # this solve's control values (see _Known)
        try:
            res = fn(inst)
        except Exception as e:  # noqa: BLE001 - one analysis bug must not cost the run; the orchestrator submits
            res = Result({}, 0.0, f"{spec.challenge_id}: measure failed ({type(e).__name__}: {e})")
        finally:
            _KNOWN.pop(id(inst), None)
        if known.budget and res.answer:
            res.confidence = min(res.confidence, BUDGET_CONFIDENCE)
            res.why += f"; run budget spent while tuning ({known.budget}): answer from the last reading before it"
    trace.result("measure", res)
    return res


# Agent tools (orchestrator/agent.py): one-frame measurement at the current view, and focus + stigmate.
from microscopy.measure.feature import Measurement, measure_feature, refocus
