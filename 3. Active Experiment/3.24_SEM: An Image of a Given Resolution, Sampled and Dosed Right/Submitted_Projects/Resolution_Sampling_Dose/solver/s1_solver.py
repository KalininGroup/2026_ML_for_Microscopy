"""
S1 solver (ML in Microscopy Hackathon 3, GeminiSEM; tasks S1-a, S1-b, S1-c): one in-focus, stigmated,
Nyquist-sampled, Rose-dosed frame.

Method (images only; SmartSEM Get / Set / Execute / Grab):
  The twin blurs every pixel with an elliptical Gaussian whose covariance is
      Sigma(df) = s0^2 I + (alpha/2)^2 [(df^2 + A^2) I + 2 df A R(2 theta)]
  (df = AP_WD - true WD, A = astigmatism vector).  Two frames of the same field at AP_WD + d and AP_WD - d differ
  only by their blur, so the specimen cancels in the ratio of their power spectra:
      log(P+ / P-) = c - 4 pi^2 k^T (Sigma+ - Sigma-) k,   Sigma+ - Sigma- = (alpha/2)^2 4 d [df I + A R(2 theta)].
  A weighted linear fit of that ratio gives the defocus df and the astigmatism vector A from ONE pair; the phase
  correlation of the same pair gives the image shift with focus, i.e. the aperture misalignment (aperture wobble).
  WD, stigmators and aperture alignment are corrected from coarse (10 nm pixels, d = 5 um) to fine (1 nm pixels,
  d = 0.3 um), until the residual is small.
  Gain calibrated in the run: the pair reads raw = g * defocus, g = kappa_true / kappa_nominal (convergence angle and
  probe shape; ~0.85-0.97 on the twin, ~1.55-1.75 at 15 kV and ~1.1-1.3 at 5 kV on the harness).  Two consecutive
  pairs of the same stage, with a known WD step s between them, give g = (raw1 - raw2) / s; only pairs inside the
  linear range whose spectral-ratio fit follows the Gaussian model (chi2) count.  Until g is known the focus step is
  damped (0.6 x raw) and the astigmatism correction halved; afterwards 0.85 of the calibrated defocus and 0.8 of the
  calibrated astigmatism are removed per step (monotonic).
  Stigmator centring (stigmator wobble): an off-centre stigmator moves the image by kq * stig * (centring error), which
  shifts the final frame against the specimen and ruins the Au/C contrast.  Two frames at fixed WD with the
  stigmators at stig +- (delta, delta) differ by symmetric blurs only, so their phase-correlation shift is
  G_SA @ (centring error) * 2 delta; AP_STIG_ALIGN_X/Y cancel it (one pair, a second only for very large errors).
  Backend-agnostic: the solver reads every control back first; an optional control whose read-back is None (or whose
  Set is refused) is absent, and the correction that needs it and its frames are skipped (no aperture alignment
  without AP_APERTURE_ALIGN_X/Y, no stigmator wobble without AP_STIG_ALIGN_X/Y, no contrast / brightness / beam shift
  when missing).  A Set to the value already in force is skipped (every control change costs instrument time).
  The solver first sets a defined state (detector, aperture, HC, store, rate, contrast, beam shift, scan rotation)
  and starts from the read-back WD / stigmator / alignment values, so leftover state does not matter.
  Final frame: the task's store, pixel 0.45 x target, InLens, 20 um aperture with high-current mode. Safe scan rate
  per task (S1-a: 1024 x 768, 0.9 nm, rate 3; S1-b: 1024 x 768, 1.8 nm, rate 2; S1-c: 2048 x 1536, 4.5 nm, rate 2):
  CNR >= ~8 on both backends. One rate faster is used only if the image estimate of the CNR at that rate (last focus
  pair: bright / dark contrast over shot noise from the pair difference, scaled with sqrt(dwell); it reads low) is
  >= 7.
  Per-EHT calibrations (EHT_CAL) and per-task settings (TASK_CFG) are tables below.

CLI:  python -X utf8 s1_solver.py --task S1-b --seed 3 [--backend edmore|harness] [--verbose]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "MLM3_Challenges"))

from blurfit import blur_difference, contrast_to_noise, image_shift  # noqa: E402

# ------------------------------------------------------------------------------------------------ calibrations
# fixed responses of the instrument, measured once from image pairs on the twin (see README): no hidden state
ALPHA = 6.36e-3                          # convergence semi-angle (rad), 20 um aperture, 15 kV, WD ~5.8 mm (diag_calib.py)
# astigmatism vector A (um, image frame: p = x^2 - y^2 term, q = xy term) per % of stigmator X, Y (diag_calib.py)
J_STIG = np.array([[-0.257, -0.365],
                   [0.375, -0.234]])
# image shift (nm per um of WD change, image x right / y down) per % of aperture misalignment X, Y (diag_calib.py)
J_AP = np.array([[-0.473, 0.294],
                 [-0.160, -0.284]])
# stigmator wobble: image shift (nm, image x right / y down) between stig + delta and stig - delta, divided by 2 delta,
# per % of stigmator-centring error (AP_STIG_ALIGN X, Y) (diag_stigalign_calib.py)
G_SA = np.array([[1.500, 0.0],
                 [0.0, -1.496]])
FIELD_REF_M = 1003.4e-3                  # field width = 1003.4 mm / mag

# (pixel m, half focus step d m): coarse to fine (S1-a)
STAGES = [(10e-9, 5e-6), (3e-9, 1.5e-6), (1.0e-9, 0.3e-6)]
CENTRE_AFTER = 1                         # stigmator centring after this stage (focus / stigmation roughly right)
CENTRE_PX, CENTRE_DELTA = 3e-9, 3.0      # pixel (m) and stigmator wobble half-step (%) of the centring pair
CENTRE_RECHECK = 40.0                    # % : measure the centring once more if the first correction was larger
                                         # (a 20 % correction leaves < 0.05 % on the twin: linear, diag logs)
FINAL_PIXEL_M = 0.9e-9                   # target 2 nm: Nyquist window 0.667 ... 1 nm
FINAL_RATE = 3                           # scan rate of the final frame (CNR on both backends, see README)
FOCUS_RATE = 1
CNR_AIM = 7.0                            # image-estimated CNR needed to use one rate faster than the safe rate
DWELL_STEP = 1.92                        # dwell ratio per scan-rate step if AP_PIXEL_DWELL has no read-back
CONV_POST = 1.5                          # convergence test on the residual after the applied correction
FINE_REPEATS = 3                         # the finest stage repeats at most this often until converged

# in-run focus-gain calibration (see solve): raw pair estimates are in units of the nominal convergence angle
LIN_RANGE = 0.9                          # |raw| <= LIN_RANGE * d: inside the estimator's linear range
CAL_LIN = 0.6                            # |raw| <= CAL_LIN * d for both calibration pairs (the response saturates
                                         # from ~0.7 d at 5 kV on the harness, diag_gain3.py)
CAL_STEP = 0.3                           # WD step (x d) between the calibration pairs, at least
CAL_MIN_STEP = 0.2                       # a step smaller than this (x d) does not calibrate (noise)
CAL_TRIES = 3                            # extra pairs (same stage) at most while the gain is unknown
CHI2_MAX = 0.45                          # a pair whose fit chi2 is larger does not follow the Gaussian-blur model
G_RANGE = (0.5, 2.5)                     # plausible gain (kappa_true / kappa_nominal); otherwise keep the old one
G_USE_MIN = 0.8                          # a measured gain below this is used as this (over-correction is the risk)
PRE_FRACTION = 0.6                       # focus step / raw estimate while the gain is unknown
DF_FRACTION = 0.85                       # fraction of the calibrated defocus removed per step (monotonic)
DA_FRACTION = 0.8                        # fraction of the calibrated astigmatism removed per step
DA_FRACTION_UNCAL = 0.5                  # ... until the gain is known (gain error up to 2: still no oscillation)
DA_FRACTION_FAR = 0.3                    # ... when the pair is outside the linear range or its fit is poor

# per-EHT calibrations (kV -> constants).  J_STIG, J_AP and G_SA were re-measured at 5 kV from images
# (diag_calib.py, diag_stigalign_calib.py) and agree with 15 kV within the noise; only the convergence angle differs.
EHT_CAL = {
    15.0: dict(alpha=ALPHA, J_STIG=J_STIG, J_AP=J_AP, G_SA=G_SA),
    # 5 kV, 20 um aperture, high current: image-only slope 8.67 ... 8.82 mrad (diag_alpha_calib.py, seeds 1, 3, 7),
    # twin model 9.08 mrad; the model value is used as at 15 kV (a slightly large alpha under-corrects: monotonic)
    5.0: dict(alpha=9.08e-3, J_STIG=J_STIG, J_AP=J_AP, G_SA=G_SA),
}

# per-task settings: stages (pixel m, d m), convergence of the finest stage (|df| m, |A| um, aperture %), final frame
TASK_CFG = {
    "S1-a": dict(stages=STAGES, conv=(0.05e-6, 0.06, 1.0), final_px=FINAL_PIXEL_M, final_rate=FINAL_RATE),
    # 5 kV: blur per um of defocus 1.43 x larger, so 1.5 x coarser pixels at the same d (first stage: start defocus
    # up to ~12 um); target 4 nm, so the finest stage is 1.5 nm pixels (resolution aim <= 2.4 nm)
    "S1-b": dict(stages=[(15e-9, 5e-6), (4.5e-9, 1.5e-6), (1.5e-9, 0.4e-6)], conv=(0.06e-6, 0.08, 1.0),
                 final_px=1.8e-9, final_rate=2, stig_clip=12.0),
    # 15 kV, target 10 nm: the 1 nm stage is not needed (3 nm stage -> resolution ~1 nm)
    # (target 10 nm: a residual defocus / astigmatism of 0.3 um blurs by ~4 nm; convergence 0.2 um / 0.2 um / 2 %)
    "S1-c": dict(stages=[(10e-9, 5e-6), (3e-9, 1.5e-6)], conv=(0.2e-6, 0.2, 2.0), final_px=4.5e-9, final_rate=2),
}
STORE_NAMES = {0: "1024 * 768", 1: "512 * 384", 2: "2048 * 1536"}


def _grab(twin, path):
    from PIL import Image
    code = twin.Grab(0, 0, 1024, 768, 0, path)
    if code != 0:
        raise RuntimeError("Grab failed (%s)" % code)
    return np.array(Image.open(path))


def _read(twin, name):
    """Read-back of a parameter, or None if the instrument does not have it (error code or no value)."""
    try:
        code, v = twin.Get(name, 0)
    except Exception:
        return None
    return v if code == 0 and v is not None else None


def _get(twin, name):
    v = _read(twin, name)
    if v is None:
        raise RuntimeError("required parameter %s has no read-back" % name)
    return float(v)


class _Controls:
    """SmartSEM Set with a cache of the values in force: a Set to the value already set is skipped (every control
    change costs instrument time), and a parameter whose read-back is None or whose Set is refused counts as absent."""

    def __init__(self, twin):
        self.twin, self.cur, self.absent = twin, {}, set()

    def read(self, name):
        v = _read(self.twin, name)
        if v is None:
            self.absent.add(name)
        else:
            self.cur[name] = v
        return v

    def has(self, *names):
        return all(n not in self.absent for n in names)

    def set(self, name, value):
        if name in self.absent:
            return False
        if name in self.cur and _same(self.cur[name], value):
            return True
        code = self.twin.Set(name, value)
        if isinstance(code, (tuple, list)):               # some front ends answer (code, value)
            code = code[0] if code else None
        if code not in (0, None):
            self.absent.add(name)
            self.cur.pop(name, None)
            return False
        self.cur[name] = value
        return True


def _same(a, b):
    if isinstance(b, str) or isinstance(a, str):
        return str(a).replace(" ", "").lower() == str(b).replace(" ", "").lower()
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


# required controls (the measurement and the calibrations rely on them) and optional ones (set when present)
REQUIRED_STATE = (("DP_DETECTOR_TYPE", "InLens"), ("DP_APERTURE", 0),            # 20 um
                  ("DP_HIGH_CURRENT", "On"),          # dose at short dwell, same convergence angle
                  ("DP_SCAN_ROT", "Off"), ("AP_SCANROTATION", 0.0),           # calibrations are in this frame
                  ("DP_IMAGE_STORE", "512 * 384"))
OPTIONAL_STATE = (("AP_CONTRAST", 47.0), ("AP_BRIGHTNESS", 50.0),             # no clipping of the bright gold
                  ("AP_BEAMSHIFT_X", 0.0), ("AP_BEAMSHIFT_Y", 0.0))


def _setup(ctl):
    """Defined starting state: everything the measurement and the calibrations rely on (nothing left to chance).
    Each control is read back first and set only if it differs (a needless Set costs instrument time); optional
    controls the instrument does not have (read-back None) are skipped."""
    for name, value in REQUIRED_STATE:
        if ctl.read(name) is None:
            ctl.absent.discard(name)                          # no read-back: set it anyway
        ctl.set(name, value)
    for name, value in OPTIONAL_STATE:
        if ctl.read(name) is not None:
            ctl.set(name, value)
    ctl.twin.Execute("CMD_SCANRATE%d" % FOCUS_RATE)


def _final_rate(twin, cfg, pair, dwell_focus):
    """Scan rate of the final frame. The safe rate (cfg final_rate) gives CNR >= ~8 on both backends; one rate faster
    is used only if the image estimate says it still reaches CNR_AIM. Estimate: contrast-to-noise of the last
    finest-stage focus pair (blurfit.contrast_to_noise; the pair is defocused by +-d, so it reads low, and saturated
    gold reads low: both conservative), scaled with sqrt(dwell) from the focus dwell to the candidate's dwell (shot
    noise; the grey scale is normalised to the dose). Returns (rate, dict of the estimate)."""
    safe = cfg["final_rate"]
    fast = safe - 1
    if pair is None or fast < 0:
        return safe, None
    e = contrast_to_noise(*pair)
    if e is None:
        return safe, None
    twin.Execute("CMD_SCANRATE%d" % fast)
    dw = _read(twin, "AP_PIXEL_DWELL")
    if dw is not None and dwell_focus:
        ratio = float(dw) / float(dwell_focus)
    else:                                                     # no dwell read-back: ~1.92 x per rate step
        ratio = DWELL_STEP ** (fast - FOCUS_RATE)
    pred = e["cnr"] * np.sqrt(max(ratio, 0.0))
    out = dict(cnr_focus=round(e["cnr"], 3), frac_sat=round(e["frac_sat"], 4), fast_rate=fast,
               dwell_ratio=round(ratio, 3), cnr_pred_fast=round(float(pred), 3))
    return (fast if pred >= CNR_AIM else safe), out


def task_config(task):
    """Task definition (S1_TASKS: target, EHT, store) merged with the per-task and per-EHT settings above."""
    from mlm3.sem.score import S1_TASKS
    T = S1_TASKS[task]
    cfg = dict(TASK_CFG[task])
    cfg.update(EHT_CAL[float(T["eht_kv"])])
    cfg.update(target_nm=T["target_nm"], eht_kv=T["eht_kv"], store=STORE_NAMES[int(T["store"])])
    W = int(cfg["store"].split("*")[0])
    assert T["target_nm"] / 3 < cfg["final_px"] * 1e9 < T["target_nm"] / 2
    cfg["store_w"] = W
    return cfg


def solve(session, task=None, verbose=False, log=None):
    """Focus, stigmate, centre the stigmators and align the aperture from image pairs, then grab the final frame.
    Backend-agnostic: what the instrument offers is decided from its SmartSEM read-backs, the focus gain is measured
    from the images in the run."""
    twin = session.twin
    task = task or getattr(session, "task", None) or "S1-a"
    cfg = task_config(task)
    ALPHA, stages = cfg["alpha"], cfg["stages"]
    tmp = os.path.join(tempfile.gettempdir(), "s1_solver_%d.tif" % os.getpid())
    say = (lambda *a: print(*a, file=sys.stderr)) if verbose else (lambda *a: None)

    ctl = _Controls(twin)
    _setup(ctl)
    dwell_focus = _read(twin, "AP_PIXEL_DWELL")              # pixel dwell of the focus frames (dose estimate)
    # start from whatever the column holds now (read back, never assumed zero); optional controls are absent when
    # their read-back is None: then the correction that needs them and the frames that serve only it are skipped
    wd = _get(twin, "AP_WD")
    stig = np.array([_get(twin, "AP_STIG_X"), _get(twin, "AP_STIG_Y")])
    ctl.cur.update(AP_WD=wd, AP_STIG_X=float(stig[0]), AP_STIG_Y=float(stig[1]))
    has_ap = all(ctl.read(n) is not None for n in ("AP_APERTURE_ALIGN_X", "AP_APERTURE_ALIGN_Y"))
    has_sa = all(ctl.read(n) is not None for n in ("AP_STIG_ALIGN_X", "AP_STIG_ALIGN_Y"))
    ap = np.array([float(ctl.cur["AP_APERTURE_ALIGN_X"]), float(ctl.cur["AP_APERTURE_ALIGN_Y"])]) if has_ap else None
    sa = np.array([float(ctl.cur["AP_STIG_ALIGN_X"]), float(ctl.cur["AP_STIG_ALIGN_Y"])]) if has_sa else None
    say("controls: aperture alignment %s, stigmator centring %s, absent: %s" % (
        "yes" if has_ap else "no", "yes" if has_sa else "no", ", ".join(sorted(ctl.absent)) or "-"))
    J_STIG_INV = np.linalg.inv(cfg["J_STIG"])
    J_AP_INV = np.linalg.inv(cfg["J_AP"])
    G_SA_INV = np.linalg.inv(cfg["G_SA"])
    history = []

    def set_stig(v):
        ctl.set("AP_STIG_X", float(v[0]))
        ctl.set("AP_STIG_Y", float(v[1]))

    def measure(px, d):
        """Focus pair at wd +- d. Returns the raw defocus and astigmatism (nominal alpha, i.e. gain 1), the image
        shift with focus (only if the aperture can be aligned), n. AP_WD is left at wd - d: the caller sets the new wd."""
        ctl.set("AP_WD", wd + d)
        ia = _grab(twin, tmp)
        ctl.set("AP_WD", wd - d)
        ib = _grab(twin, tmp)
        r = blur_difference(ia, ib)
        if r is None:
            return None
        kappa = (ALPHA / 2) ** 2 * 4 * d / px ** 2          # px^2 of blur-variance difference per m (nominal)
        raw = r["D"] / kappa                                 # m (AP_WD - true WD) x gain
        A = np.array([r["p"], r["q"]]) / kappa * 1e6         # um x gain
        sh = np.array(image_shift(ia, ib)) * px * 1e9 / (2 * d * 1e6) if has_ap else np.zeros(2)  # nm per um of WD
        return raw, A, sh, r["n"], r["chi2"], ia, ib

    def centring(px, delta):
        """Stigmator wobble at fixed WD: stig +- (delta, delta). Symmetric blurs do not move the phase-correlation
        peak, so the shift of the pair is G_SA @ (centring error) * 2 delta (x from stigmator X, y from Y)."""
        ctl.set("AP_MAG", FIELD_REF_M / (512 * px))
        set_stig(stig + delta)
        ia = _grab(twin, tmp)
        set_stig(stig - delta)
        ib = _grab(twin, tmp)
        set_stig(stig)
        w = np.array(image_shift(ia, ib)) * px * 1e9 / (2 * delta)       # nm per % stigmator
        return G_SA_INV @ w                                               # % centring error

    def centre():
        nonlocal sa, has_sa
        for k in range(2):
            q = centring(CENTRE_PX, CENTRE_DELTA)
            new = sa - np.clip(q, -40, 40)
            if not (ctl.set("AP_STIG_ALIGN_X", float(new[0])) and ctl.set("AP_STIG_ALIGN_Y", float(new[1]))):
                has_sa = False                               # refused: treat the control as absent from now on
                say("centring: AP_STIG_ALIGN refused, skipped")
                return
            sa = new
            history.append(dict(stage="centring", q_pct=q.tolist()))
            say("centring %d: error %+.3f %+.3f %%  -> AP_STIG_ALIGN %+.2f %+.2f" % (k, q[0], q[1], sa[0], sa[1]))
            if np.hypot(*q) < CENTRE_RECHECK:
                break

    # In-run gain calibration.  raw = g * (AP_WD - true WD) with g = kappa_true / kappa_nominal (convergence angle,
    # probe shape).  Two consecutive pairs at the same (px, d), with the WD moved by a known step s in between, give
    # g = (raw1 - raw2) / s, provided both are in the estimator's linear range and s is well above the noise.  The
    # first stage is repeated (at most CAL_TRIES extra pairs) until g is known; later repeats of a stage re-measure it.
    g, g_known = 1.0, False
    last_pair = None
    prev = None                                             # (stage index, raw, wd at that measurement)
    si, n_extra_cal, n_fine, centred = 0, 0, 0, False
    c_df, c_A, c_ap = cfg["conv"]
    while si < len(stages):
        px, d = stages[si]
        ctl.set("AP_MAG", FIELD_REF_M / (512 * px))
        m = measure(px, d)
        if m is None:
            say("stage %d: no usable frequencies" % si)
            prev = None
            if si == len(stages) - 1 and n_fine < FINE_REPEATS:
                n_fine += 1
                continue
            si += 1
            continue
        raw, A_raw, sh, n, chi2, ia, ib = m
        lin = abs(raw) <= LIN_RANGE * d                      # inside the estimator's linear range
        good = lin and chi2 <= CHI2_MAX                      # ... and the Gaussian-blur model fits this pair
        cal_ok = good and abs(raw) <= CAL_LIN * d            # usable for the gain calibration
        gm = None
        if cal_ok and prev is not None and prev[0] == si and prev[3]:
            step = prev[2] - wd                               # wd moved by -step between the two pairs
            if abs(step) >= CAL_MIN_STEP * d:
                gm = (prev[1] - raw) / step
                if G_RANGE[0] <= gm <= G_RANGE[1]:
                    g, g_known = max(gm, G_USE_MIN), True
        df = raw / g
        A = A_raw / g
        r_ap = J_AP_INV @ sh if has_ap else np.zeros(2)
        history.append(dict(stage=si, px_nm=px * 1e9, d_um=d * 1e6, raw_um=raw * 1e6, g=g, g_meas=gm,
                            g_known=g_known, df_um=df * 1e6, A_um=A.tolist(), ap_pct=r_ap.tolist(), n=n, chi2=chi2))
        say("stage %d px %.1f nm d %.2f um: raw %+.3f um  g %.3f%s  df %+.3f um  A %+.3f %+.3f um  ap %+.2f %+.2f %%  n %d chi2 %.2f" %
            (si, px * 1e9, d * 1e6, raw * 1e6, g, (" (meas %.3f)" % gm) if gm is not None else (" (nominal)" if not g_known else ""),
             df * 1e6, A[0], A[1], r_ap[0], r_ap[1], n, chi2))
        prev = (si, raw, wd, cal_ok)
        if si == len(stages) - 1 and good:
            last_pair = (ia, ib)                              # for the dose estimate (finest stage, near focus)
        calibrating = not g_known and n_extra_cal < CAL_TRIES
        # focus: until the gain is known, a damped step PRE_FRACTION * raw (loop gain 0.5 ... 1.5 for g in 0.85 ... 2.5),
        # at least CAL_STEP * d so that the next pair calibrates; once known, DF_FRACTION of the calibrated estimate
        lim = 2.5 * d
        if g_known:
            step = DF_FRACTION * df
        else:
            step = PRE_FRACTION * raw
            if calibrating and abs(step) < CAL_STEP * d:
                step = CAL_STEP * d * (1.0 if raw >= 0 else -1.0)
        wd -= float(np.clip(step, -lim, lim))
        # astigmatism: unreliable far from focus or when the model does not fit; damped until the gain is known (a gain
        # error of 2 must not make it oscillate), DA_FRACTION once known (a large astigmatism reads high on a
        # non-Gaussian probe)
        if good:
            frac = DA_FRACTION if g_known else DA_FRACTION_UNCAL
        elif lin:                                             # near focus but the fit is poor (e.g. strong
            frac = DA_FRACTION_FAR                            # astigmatism): a small step, so that it cannot stall
        else:
            frac = DA_FRACTION_FAR if g_known else 0.0
        dstig = -J_STIG_INV @ (frac * A)
        stig = stig + np.clip(dstig, -cfg.get("stig_clip", 8.0), cfg.get("stig_clip", 8.0))
        if has_ap and np.hypot(*r_ap) > (0.5 if si >= min(2, len(stages) - 1) else 2.0):
            new = ap - np.clip(r_ap, -20, 20)
            if ctl.set("AP_APERTURE_ALIGN_X", float(new[0])) and ctl.set("AP_APERTURE_ALIGN_Y", float(new[1])):
                ap = new
            else:
                has_ap = False
        set_stig(stig)                                        # AP_WD is set only when needed: the next pair sets
                                                              # wd +- d itself (each control change costs time)
        # next step
        if calibrating:
            n_extra_cal += 1                                  # repeat this stage: calibration pair
            continue
        if si == CENTRE_AFTER and has_sa and not centred:
            ctl.set("AP_WD", wd)
            centre()
            centred = True
        if si >= len(stages) - 1:
            # the correction of this pair is already applied: once the gain is known it removes at least half of the
            # measured residual (loop gain 0.85 / 0.8 x 0.6 ... 1.25), so a residual up to CONV_POST x the threshold
            # before the correction ends below the threshold after it
            post = CONV_POST if (g_known and good) else 1.0
            if abs(df) < post * c_df and np.hypot(*A) < post * c_A and np.hypot(*r_ap) < c_ap:
                break
            if n_fine >= FINE_REPEATS:
                break
            n_fine += 1                                       # the finest stage repeats until converged
            continue
        si += 1
    ctl.set("AP_WD", wd)

    # final frame
    t_tuned = getattr(session, "clock_s", None)
    ctl.set("DP_IMAGE_STORE", cfg["store"])
    ctl.set("AP_MAG", FIELD_REF_M / (cfg["store_w"] * cfg["final_px"]))
    rate, dose = _final_rate(twin, cfg, last_pair, dwell_focus)
    say("dose: %s -> scan rate %d" % (dose, rate))
    twin.Execute("CMD_SCANRATE%d" % rate)
    final_path = os.path.join(os.path.dirname(HERE), "runs", "s1_final_%s_seed%s.tif" % (task, getattr(session, "seed", "x")))
    os.makedirs(os.path.dirname(final_path), exist_ok=True)
    code = twin.Grab(0, 0, 1024, 768, 0, final_path)       # not read back: the frame is the deliverable
    if code != 0:
        raise RuntimeError("Grab failed (%s)" % code)
    return dict(wd_m=wd, stig_pct=stig.tolist(), aperture_align_pct=None if ap is None else ap.tolist(),
                stig_align_pct=None if sa is None else sa.tolist(), absent_controls=sorted(ctl.absent),
                gain=g, gain_measured=g_known,
                aperture=0, high_current=True, detector="InLens", pixel_m=_get(twin, "AP_PIXEL_SIZE"),
                scan_rate=rate, dose=dose, task=task, store=cfg["store"], frame_time_s=_get(twin, "AP_FRAME_TIME") / 1e3,
                iprobe_A=_read(twin, "AP_IPROBE"), final_image=final_path, tuning_clock_s=t_tuned, history=history)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="S1-a")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--backend", choices=("edmore", "harness"), default="edmore",
                    help="edmore: the SEM twin on port 8300 (option A); harness: the in-process harness (option B)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    from mlm3.sem import open_session
    from mlm3.sem.score import score_s1
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):          # stdout: one line of JSON
        s = open_session(a.task, a.seed, prefer=a.backend)
    if s.backend != a.backend:                           # only to report a missing twin; solve() never looks at it
        raise SystemExit("the SEM twin (option A) is not running")
    out = solve(s, task=a.task, verbose=a.verbose)
    r = score_s1(s)
    r["seed"] = a.seed
    r["backend"] = s.backend
    r["settings"] = {k: v for k, v in out.items() if k != "history"}
    print(json.dumps(r))


if __name__ == "__main__":
    main()
