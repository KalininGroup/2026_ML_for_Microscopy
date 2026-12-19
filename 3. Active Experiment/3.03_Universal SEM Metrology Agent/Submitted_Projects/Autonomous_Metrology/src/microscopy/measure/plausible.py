"""When may a one-frame reading (feature.measure_feature, the agent tool) be submitted? Rules for details["good"].

Each rule returns a short reason when it fails; measure_feature sets good = no reasons and joins them into
details["reject_reason"]. Every rule rests on evidence from the scored live runs of 2026-12-17 (recorded frames under
runs/live-traces/live-2026-12-17, replayed offline) or on the solver's own single-frame gates; none is tuned on the fake.

Orientation   line challenges need the lines within MAX_LINE_TILT_DEG of vertical. The frame functions read a profile
              across upright lines; on live frames with the lines near horizontal (agent zeroed srot) they returned
              0.13 um for a 1.54 um gap, 0.12 for the cladding ratio, 425 nm for M3. Rotating the image in software
              (np.rot90) did not rescue them (0.37 / 0.49 um gap, 0.46 ratio, two M3 values 9 % apart): rotated scan
              streaks become vertical lines. So the reading is refused and the agent is told to set srot.
Blur          rim-box fits need sigma <= max(3 px, 2 tol W): the bar sharpen.py tunes to and the solvers' G5 gate.
Edge sampling a fitted edge is good to ~0.5 px (sharpen.py; live A/B frames agreed to 0.1 px, so this is the systematic
              allowance), so a width of W px carries ~0.71 / W relative error; it must not exceed the tolerance.
Rim           MEMS comb edges carry a bright rim of ~150 nm FWHM (measured on live comb frames at 2500x-6350x: 155-198
              nm). The rim-box edge is the rim's outer side; with the rim under 2 px it cannot be told from the edge,
              so the edge is uncertain by about the rim width, which must then be below tol x W.
Structure     comb: equal finger widths to the tolerance (live 0.2 %; 18.7 % when edge rims were taken for
              fingers), two gap kinds (G3), and 2W + g + G = the comb period the scripted
              stage measured; pillar: d < lattice period and period = the scripted P0; spiral: coherent single arm
              (G8), period = the scripted P0 (G8 coarse); duty: 0 < duty < 1, tooth pitch = the
              scripted P0; cladding: the two bands differ in level (solver identity gate, else oxide and nitride may be
              swapped); ASIC tracks: width within 15 % of the scripted stage's N-th-step width (solver G8 coarse), the
              only evidence in one zoomed frame of which band it is.
Second estimator  periods: the ACF (comb pitch) or Fourier (grating) period must agree with the edge fit to tol/3,
              and the comb's edges must repeat every 4th edge (solver G3 / G8).
Range         order-of-magnitude guards, the solvers' own G9 windows, kept only where every live value seen
              lies well inside (see RANGE).
"""

from __future__ import annotations

import math

import numpy as np

from microscopy.measure import opm

MAX_LINE_TILT_DEG = 15.0  # the scripted stage measured at up to 7 deg (live trace "upright" after-angles), once 14.9
LINE_CHALLENGES = frozenset({
    "um-mems-pitch", "um-mems-width", "um-mems-gap", "um-pic-grating-pitch", "um-pic-grating-duty",
    "um-asic-m1-width", "um-asic-m2-width", "um-asic-m3-width", "um-asic-m4-width", "um-pic-cladding",
    "um-tilt-height",
})
EDGE_PX = 0.5  # systematic edge allowance of a rim-box fit, px
RIM_M = 150e-9  # FWHM of the bright edge rim on live MEMS comb frames
STRUCTURE_TOL = 0.05  # structure vs the scripted stage: catches a wrong feature (x2 errors), not precision
TRACK_IDENTITY_TOL = 0.15  # asic.solve_track's G8 coarse bar
HALFRIM_SIGMA_MAX = 8.0  # edges.fit_halfrim_step's upper bound on sigma
COMB_P_PLACEHOLDER = 12e-6  # comb.solve_comb's P when its pitch frame failed (not a measurement)
DUTY_P0_PLACEHOLDER = 0.65e-6  # duty.solve_duty's P0 when its grating frame failed
# Solver G9 windows. Live values seen: comb pitch 14.4 um, finger 2.7-4.8 um, gap 1.5 um, bond pad ~60 um, grating
# pitch 0.93 um, lens lattice 0.31 um, pillar 0.24 um: each at least 2x inside both ends.
RANGE = {
    "um-mems-pitch": (4e-6, 60e-6), "um-mems-width": (0.9e-6, 13e-6), "um-mems-gap": (0.5e-6, 7.7e-6),
    "um-asic-pad": (19e-6, 243e-6), "um-pic-grating-pitch": (0.26e-6, 3.1e-6), "um-lens-period": (0.135e-6, 1.4e-6),
    "um-lens-pillar-diameter": (0.05e-6, 1.0e-6),
}


def line_tilt_deg(img: np.ndarray, cid: str) -> float | None:
    """Angle of the dominant line family from vertical (deg) for line challenges; None if not one or no clear lines."""
    if cid not in LINE_CHALLENGES:
        return None
    phi, snr = opm.line_angle(img, 6, 600)
    return math.degrees(phi) if snr >= 8 else None  # same SNR bar as measure._upright


def not_upright_reason(phi_deg: float) -> str:
    return (f"lines not upright ({phi_deg:.0f} deg from vertical): set srot so they run vertically "
            "(run_stage('measure') does this), then measure again")


def _ctx_debug(context: dict | None) -> dict:
    return (context or {}).get("debug") or {}


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def _structure(name: str, frame_m: float, ref_m, reasons: list[str]) -> None:
    if _finite(ref_m) and ref_m > 0 and abs(frame_m / ref_m - 1) > STRUCTURE_TOL:
        reasons.append(f"{name} {frame_m * 1e6:.3g} um here vs {ref_m * 1e6:.3g} um from the scripted stage: "
                       "not the same structure")


def _widths_px(cid: str, det: dict) -> list[float]:
    """The fitted widths (px) the value is built from, for the edge-sampling rule."""
    if cid == "um-mems-width" or cid == "um-pic-grating-duty":
        return [det["width_px"]]
    if cid == "um-mems-gap":
        return [det["gap_px"]]
    if cid == "um-pic-cladding":
        return [det["oxide_px"], det["nitride_px"]]
    if cid.startswith("um-asic-m"):
        return [det["W_px"]]
    if cid == "um-tilt-height":
        return [det["band_px"]]
    if cid == "um-lens-pillar-diameter":
        return [det["d_px"]]
    return []


def check(cid: str, value: float, spread: float, det: dict, pixel: float, tol: float,
          context: dict | None = None) -> list[str]:
    """Reasons this frame's reading must not be submitted (empty list: good)."""
    reasons: list[str] = []
    cdbg = _ctx_debug(context)
    if _finite(spread) and spread > tol:
        reasons.append(f"samples disagree (spread {spread:.1%} > tolerance {tol:.1%})")
    lo_hi = RANGE.get(cid)
    if lo_hi and not lo_hi[0] <= value <= lo_hi[1]:
        reasons.append(f"value outside the plausible range {lo_hi[0]:.2g}-{lo_hi[1]:.2g}")

    # fitted-edge rules: blur, edge sampling, rim
    widths = [w for w in _widths_px(cid, det) if _finite(w)]
    if widths:
        sig, W = det.get("sigma_px"), det.get("W_px", widths[0])
        if _finite(sig) and _finite(W) and sig > max(3.0, 2 * tol * W):
            reasons.append(f"edges too blurred (sigma {sig:.1f} px > {max(3.0, 2 * tol * W):.1f} px): refocus")
        if min(widths) <= 0:
            reasons.append("non-positive fitted width")
        else:
            err = EDGE_PX * math.sqrt(2.0) * math.sqrt(sum(1 / w ** 2 for w in widths))
            if err > tol:
                reasons.append(f"too few pixels across the feature ({min(widths):.0f} px: ~{err:.1%} from edge "
                               f"placement > {tol:.1%}): zoom in")
    if cid in ("um-tilt-height", "um-lens-pillar-diameter") and _finite(det.get("sigma_px")) \
            and det["sigma_px"] >= 0.99 * HALFRIM_SIGMA_MAX:
        reasons.append("edge fit stuck at its blur bound (no clean edge)")

    if cid in ("um-mems-width", "um-mems-gap"):
        W = det["width_px"] if cid == "um-mems-width" else det["gap_px"]
        if pixel > RIM_M / 2 and RIM_M / (W * pixel) > tol:
            reasons.append(f"edge rim (~{RIM_M * 1e9:.0f} nm) unresolved at {pixel * 1e9:.0f} nm/px: zoom in "
                           f"to <= {RIM_M / 2 * 1e9:.0f} nm/px")
        if cid == "um-mems-gap" and det["width_spread"] > tol:  # for the width, the spread rule above is this one
            reasons.append(f"finger widths disagree ({det['width_spread']:.1%}): these are not comb fingers")
        if cid == "um-mems-gap" and det["gap_wide_px"] < 1.2 * det["gap_px"]:
            reasons.append("no narrow/wide gap alternation")
        P = cdbg.get("P")
        if _finite(P) and P != COMB_P_PLACEHOLDER:
            period = (2 * det["width_px"] + det["gap_px"] + det["gap_wide_px"]) * pixel
            _structure("comb period 2W + g + G", period, P, reasons)
    elif cid == "um-pic-grating-duty":
        if not 0 < value < 1:
            reasons.append("duty outside (0, 1)")
        P0 = cdbg.get("P0")
        if _finite(P0) and P0 != DUTY_P0_PLACEHOLDER:
            _structure("tooth pitch", det["P_px"] * pixel, P0, reasons)
    elif cid == "um-pic-cladding":
        if not value > 0:
            reasons.append("ratio not positive")
        if det["level_ratio"] > 0.85:
            reasons.append(f"the two bands have the same level ({det['level_ratio']:.2f}): cannot tell oxide from "
                           "nitride")
    elif cid == "um-lens-pillar-diameter":
        if det["d_px"] >= det["period_px"]:
            reasons.append("diameter not below the lattice period")
        elif _finite(det.get("sigma_px")) and det["d_px"] + 6 * det["sigma_px"] > det["period_px"]:
            # the fold reaches rho = period / 2; the edge fit needs the background beyond the edge (3 sigma)
            reasons.append("pillar edge too close to the cell boundary (d + 6 sigma > period): background not "
                           "sampled; zoom in")
        _structure("lattice period", det["period_px"] * pixel, cdbg.get("P0"), reasons)
    elif cid == "um-pic-spiral-pitch":
        if det["coherence"] < 0.7:
            reasons.append(f"rays do not follow one coherent arm (coherence {det['coherence']:.2f} < 0.7)")
        if det["P_px"] < 15 or det["turns"] < 5:
            reasons.append(f"too few turns or pixels per turn ({det['turns']:.1f} turns, {det['P_px']:.0f} px)")
        _structure("spiral pitch", value, cdbg.get("P0"), reasons)
    elif cid == "um-mems-pitch":
        # the edge pattern repeats every 4 edges (solver G3) and the ACF peak agrees (G8): on live 8-bit frames the
        # correct 14.45 um readings had a 4-edge motif residual of 0.08 px, the wrong 17.4 / 28.8 um ones 15-24 px
        if det["motif4_px"] > 1.5:
            reasons.append(f"edges do not repeat every 4th edge (residual {det['motif4_px']:.1f} px): not the comb "
                           "period")
        if abs(det["P_acf_px"] / det["P_px"] - 1) > tol / 3:
            reasons.append("autocorrelation period disagrees with the edge fit")
    elif cid == "um-pic-grating-pitch":
        if _finite(det.get("P2_px")) and abs(det["P2_px"] / det["P1_px"] - 1) > tol / 3:  # solver G8
            reasons.append("Fourier period disagrees with the edge fit")
    elif cid.startswith("um-asic-m"):
        W0 = cdbg.get("W0")
        if not (_finite(W0) and W0 > 0 and cdbg.get("identified")):
            reasons.append("track identity unknown: run_stage('measure') first (its N-th band width is the "
                           "reference)")
        elif abs(value / W0 - 1) > TRACK_IDENTITY_TOL:
            reasons.append(f"width {value * 1e9:.0f} nm vs {W0 * 1e9:.0f} nm for the scripted stage's band: "
                           "another track")
    return reasons
