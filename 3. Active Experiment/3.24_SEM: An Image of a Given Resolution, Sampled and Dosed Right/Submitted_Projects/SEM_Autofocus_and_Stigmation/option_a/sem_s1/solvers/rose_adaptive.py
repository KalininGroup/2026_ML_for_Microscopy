"""The submitted S1 controller: model-based focus, then a Rose-criterion exposure planned from the current readback.

Pipeline (each step is one function below):

  1. coarse_focus     two frames at WD +-6 um, fit defocus only; widen if the fit hits its range edge
     (align_aperture, profile option: centre the aperture from the image shift of the coarse pair)
  2. fine_focus       two frames at +-0.6 um, fit defocus and astigmatism together
                      guard: two more frames if the fit looks unreliable (jump, large astigmatism,
                      or a large standard error from the fit covariance)
  3. stigmate         cancel the fitted astigmatism with the stigmator; with an image-calibrated
                      stigmator matrix, one verification pair measures and cancels the residual
     (align_stig_centre, profile option: one frame at the last fine-pair WD measures the image shift
      from the stigmator move and centres the stigmator; sem_s1/align.py)
  4. plan_exposure    electrons per pixel for CNR >= cnr_min * cnr_margin, then the fastest scan
                      rate whose required probe current the instrument can deliver
  5. set_current      request that current (AP_IPROBE), read it back, correct the focus shift
  6. final frame      pixel = target / pitch_factor, at the planned scan rate

Settings: sem_s1/config/tasks_s1.yaml (per task) and an instrument profile
(sem_s1/config/gemini500_twin.yaml by default).
"""
from __future__ import annotations

import math

import numpy as np

from sem_s1 import align
from sem_s1.analytical.model import Frames, fit
from sem_s1.common import E
from sem_s1.profile import Instrument, load_instrument, load_tasks
from sem_s1.scope import Scope

UM, NM = 1e-6, 1e-9


def focus_frames(scope: Scope, pixel_m: float, alpha: float, wds, frames: Frames | None = None) -> Frames:
    """Acquire focus frames at the given working distances and add their spectra to `frames`."""
    scope.set_pixel(pixel_m, scope.tool["focus_width_px"])
    frames = frames or Frames(pixel_m, alpha)
    for wd in wds:
        wd = scope.set_wd(wd)                         # move first, then grab
        frames.add(scope.grab(), wd)
    return frames


def coarse_focus(scope: Scope, task: dict, alpha: float) -> tuple[float, int, bool]:
    """Defocus-only fit on a coarse pair. Returns (best WD, re-centred pairs, still at the edge)."""
    span = task["coarse_span_um"] * UM
    px = task["coarse_pixel_nm"] * NM
    centre = scope.get("AP_WD")
    if scope.tool.get("gaussian_focus") is not None:          # EDMORE twin profile: sem_s1/focus_a.py
        from sem_s1.focus_a import measure

        lo, hi = task["coarse_offsets_um"]
        # The aperture alignment reuses the two outer frames.
        wd, _, _ = measure(scope, centre, (0, lo, hi), px / NM, alpha)
        return wd, 0, bool(abs(wd - centre) >= 0.85 * span)
    for widen in range(3):
        fr = focus_frames(scope, px, alpha, [centre + o * UM for o in task["coarse_offsets_um"]])
        (wd, _, _), _, _ = fit(fr, centre, span, fit_astig=False, n_grid=161)
        if abs(wd - centre) < 0.85 * span:
            return wd, widen, False
        centre = wd                                   # focus near the edge of the search: re-centre and repeat
    return wd, widen, True                            # still at the edge after the last pair: flagged


def _sigmas(cov) -> tuple[float, float]:
    """Standard errors (m) of the focus and of the worse astigmatism component."""
    if cov is None:
        return 0.0, 0.0
    d = np.sqrt(np.maximum(np.diag(np.asarray(cov, float)), 0.0))
    s_astig = float(max(d[1], d[2])) if len(d) > 2 else 0.0
    return float(d[0]), s_astig


def guard_reasons(task: dict, wd_coarse: float, wd: float, astig, cov) -> list[str]:
    """Why the fine fit should be repeated with one more pair; empty if it looks reliable."""
    g = task["guard"]
    s_focus, s_astig = _sigmas(cov)
    checks = {
        "focus_jump": abs(wd - wd_coarse) > g["max_focus_jump_um"] * UM,
        "astigmatism": math.hypot(*astig) > g["max_astig_um"] * UM,
        "sigma_focus": not s_focus <= g["max_sigma_focus_um"] * UM,      # also catches inf / nan
        "sigma_astig": not s_astig <= g["max_sigma_astig_um"] * UM,
    }
    return [k for k, v in checks.items() if v]


def fine_focus(scope: Scope, task: dict, alpha: float, wd_coarse: float):
    """Joint defocus and astigmatism fit on a fine pair, plus the guard pair when needed."""
    gf = scope.tool.get("gaussian_focus")
    if gf is not None:
        from sem_s1.focus_a import measure

        wd, residual, cov = measure(scope, wd_coarse, gf["fine_offsets_um"], gf["fine_pitch_nm"], alpha)
        return wd, tuple(-residual), cov, guard_reasons(task, wd_coarse, wd, residual, cov)
    px = task["fine_pixel_nm"] * NM
    fr = focus_frames(scope, px, alpha, [wd_coarse + o * UM for o in task["fine_offsets_um"]])
    (wd, ax, ay), cov, _ = fit(fr, wd_coarse, task["fine_span_um"] * UM, n_grid=49)
    reasons = guard_reasons(task, wd_coarse, wd, (ax, ay), cov)
    if reasons:
        g = task["guard"]
        focus_frames(scope, px, alpha, [wd + o * UM for o in g["offsets_um"]], fr)
        (wd, ax, ay), cov, _ = fit(fr, wd, g["span_um"] * UM, n_grid=33)
    return wd, (ax, ay), cov, reasons


def stigmate(scope: Scope, task: dict, alpha: float, wd: float, astig) -> tuple[list[float], float, int]:
    """Cancel the fitted astigmatism; iterate once when it was large and the profile asks for it.

    The verification pair is taken after the stigmator move, so its fit measures the residual
    astigmatism directly (an error of the stigmator matrix shows up here). Returns (stigmator
    setting, refined WD, number of verification pairs).
    """
    stig = scope.add_stigmation(astig)
    gf = scope.tool.get("gaussian_focus")
    if gf is not None:
        from sem_s1.focus_a import measure

        scans = [r for r in gf["stig_rounds"] if task["target_nm"] <= r.get("max_target_nm", float("inf"))]
        for r in scans:
            wd, residual, _ = measure(scope, wd, r["offsets_um"], r["pitch_nm"], alpha)
            stig = scope.add_stigmation(-residual)
        return stig, wd, len(scans)
    limit = scope.tool.get("stig_verify_above_um")
    if limit is None or math.hypot(*astig) <= limit * UM:
        return stig, wd, 0
    px = task["fine_pixel_nm"] * NM
    g = task["guard"]
    fr = focus_frames(scope, px, alpha, [wd + o * UM for o in g["offsets_um"]])
    (wd, rx, ry), _, _ = fit(fr, wd, g["span_um"] * UM, n_grid=33, a_max=0.4 * UM)
    return scope.add_stigmation((rx, ry)), wd, 1


def plan_exposure(tool: Instrument, task: dict) -> dict:
    """Fastest scan rate whose Rose-criterion dose fits within the instrument's current range.

    CNR = cnr_per_sqrt_e * sqrt(n), so n = (cnr_min * cnr_margin / cnr_per_sqrt_e)^2 electrons
    per pixel, and the probe current for a dwell t is n * e / t.
    """
    n_req = (task["cnr_min"] * task["cnr_margin"] / task["cnr_per_sqrt_e"]) ** 2
    lo, hi = tool.current_limits(task["eht_kv"])
    rates = range(int(task.get("min_final_scan_rate", 0)), len(tool.dwell))
    for rate in rates:
        current = n_req * E / tool.dwell[rate]
        if current <= hi:
            return dict(rate=rate, current_A=max(current, lo), electrons=n_req)
    return dict(rate=rates[-1], current_A=hi, electrons=n_req)       # dose not reachable: flagged by set_current


def set_current(scope: Scope, task: dict, plan: dict, kv: float) -> tuple[dict, float]:
    """Request the planned current, back off if the probe grows too large, and keep the dose.

    Returns the final plan and the WD shift (m) that keeps best focus after the change.
    """
    tool = scope.tool
    readback = tool["optics_source"] == "readback"
    before = scope.cs_alpha2() if readback else scope.get("AP_IPROBE")
    dwell = tool.dwell
    target = task["target_nm"] * NM
    plan = dict(plan)
    for _ in range(len(dwell)):
        scope.set("AP_IPROBE", plan["current_A"])
        plan["current_A"] = scope.get("AP_IPROBE")
        too_big = tool.get("check_probe_size") and \
            scope.get("AP_PROBE_SIZE") > float(tool.get("max_probe_fraction", 0.5)) * target
        if not too_big or plan["rate"] >= len(dwell) - 1:
            break
        plan["rate"] += 1                                       # slower scan, lower current, smaller probe
        plan["current_A"] = plan["electrons"] * E / dwell[plan["rate"]]
    while plan["current_A"] * dwell[plan["rate"]] / E < 0.98 * plan["electrons"] and plan["rate"] < len(dwell) - 1:
        plan["rate"] += 1                                       # current read back lower than asked: dwell longer
    plan["cnr_planned"] = task["cnr_per_sqrt_e"] * math.sqrt(plan["current_A"] * dwell[plan["rate"]] / E)
    plan["underdosed"] = plan["current_A"] * dwell[plan["rate"]] / E < 0.98 * plan["electrons"]
    if readback:
        shift = task["cs_focus_fraction"] * (before - scope.cs_alpha2())
    else:
        shift = tool.focus_shift_table(kv, plan["current_A"]) - tool.focus_shift_table(kv, before)
    return plan, shift


def solve(twin, task_name: str, instrument=None, tasks=None) -> dict:
    tool = instrument if isinstance(instrument, Instrument) else \
        (load_instrument(instrument) if instrument else load_instrument())
    task = (tasks or load_tasks())[task_name]
    scope = Scope(twin, tool)
    kv = task["eht_kv"]

    for name in tool.get("reset_on_start", ()):     # start from nominal stigmator/alignments, not the
        scope.set(name, 0.0)                          # previous session's leftovers (option A profile)
    if int(float(scope.get_text("DP_APERTURE"))) != tool["aperture_index"]:
        scope.set("DP_APERTURE", tool["aperture_index"])
    scope.set("DP_IMAGE_STORE", tool["focus_store"])
    scope.scan_rate(tool["focus_scan_rate"])
    alpha = scope.alpha(kv)

    if tool.get("align_aperture") or tool.get("align_stig_centre"):
        scope.record = []                             # keep the focus frames for the alignments
    wd_coarse, widened, coarse_at_edge = coarse_focus(scope, task, alpha)
    ap_removed = align.align_aperture(scope, scope.record[-2:]) if tool.get("align_aperture") else None
    wd, astig, cov, reasons = fine_focus(scope, task, alpha, wd_coarse)
    if tool.get("align_stig_centre"):
        ref, stig_ref = scope.record[-1], [scope.get("AP_STIG_X"), scope.get("AP_STIG_Y")]
    scope.record = None
    stig, wd, verified = stigmate(scope, task, alpha, wd, astig)
    sc_removed = align.align_stig_centre(scope, ref, stig_ref, stig) if tool.get("align_stig_centre") else None

    plan, shift = set_current(scope, task, plan_exposure(tool, task), kv)
    wd_final = scope.set_wd(wd + shift)
    scope.set("DP_IMAGE_STORE", task["store"])
    scope.set_pixel(task["target_nm"] / task["pitch_factor"] * NM, task["width"])
    scope.scan_rate(plan["rate"])
    scope.grab()

    s_focus, s_astig = _sigmas(cov)
    pixel_m = task["target_nm"] / task["pitch_factor"] * NM
    dose_e_nm2 = plan["current_A"] * tool.dwell[plan["rate"]] / E / (pixel_m / NM) ** 2
    warnings = [w for w, on in (("coarse_at_edge", coarse_at_edge), ("underdosed", plan["underdosed"]),
                                ("wd_clamped", scope.wd_clamped), ("stig_clamped", scope.stig_clamped)) if on]
    extra = {}
    if ap_removed is not None:
        extra["aperture_removed_pct"] = [float(v) for v in ap_removed]
    if sc_removed is not None:
        extra["stig_centre_removed_pct"] = [float(v) for v in sc_removed]
    return dict(**extra, guard=int(bool(reasons)), guard_reasons=",".join(reasons), widened=widened, stig_verified=verified,
                warnings=",".join(warnings), dose_e_per_nm2=dose_e_nm2,
                w_coarse=wd_coarse, w0=wd, wd=wd_final, focus_shift_nm=shift / NM,
                A_est_um=[astig[0] / UM, astig[1] / UM], sigma_focus_um=s_focus / UM,
                sigma_astig_um=s_astig / UM, stig=stig, rate=plan["rate"],
                current_nA=plan["current_A"] / NM, cnr_planned=plan["cnr_planned"],
                electrons_per_px=plan["current_A"] * tool.dwell[plan["rate"]] / E,
                instrument=tool.get("name", ""))
