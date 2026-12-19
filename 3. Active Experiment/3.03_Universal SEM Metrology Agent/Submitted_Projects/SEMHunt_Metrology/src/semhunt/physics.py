"""Instrument relations that the pipeline relies on.

Two kinds of facts live here, and they are kept apart on purpose.

DOCUMENTED: stated in the organizers' guide or API reference (``/guide``, ``/docs``).
PUBLIC-SIM: read from the source of the standalone simulator that the organizers serve at the
site root for practice (Virtual SEM 1.15.0, by Diogo Aguiam and Joana Santos, INL). The guide
says that the challenge server runs "engine pages", so the same relations are expected to hold
on the server, but nothing here is guaranteed by the API contract. Every routine that uses a
PUBLIC-SIM relation verifies the outcome with a read-out and has a model-free fallback.
"""
from __future__ import annotations

import math

IMG_W, IMG_H = 1024, 768
CX, CY = 512.0, 384.0                 # DOCUMENTED: "The pixel at the center is (512, 384)"
DISPLAY_W_M = 0.127                    # DOCUMENTED: hfw = 0.127 m / mag
FULL_SCALE = 65535.0
STAGE_LIMIT_M = 600e-6                 # DOCUMENTED: stageX, stageY within +-0.6 mm
MAG_MIN, MAG_MAX = 100.0, 500000.0     # DOCUMENTED
WAIT_MAX_S = 60.0                      # DOCUMENTED: limits.wait_max_s
MAX_KEYS_PER_SET = 64                  # DOCUMENTED: a control update has 1 to 64 keys
ENGINE_TICK_S = 0.05                   # PUBLIC-SIM: the engine advances in 50 ms steps

# PUBLIC-SIM: transmitted current = exp(-tilt^2 / 0.06) * exp(-shift^2 / 0.1) of the residuals
GUN_K_TILT = 0.06
GUN_K_SHIFT = 0.10
# PUBLIC-SIM: focal-line separation = |A0 + stig| * 150 um; the x/y best-focus split is twice that
ASTIG_UM_PER_UNIT = 150.0
# PUBLIC-SIM: nominal height of the specimen surface above the stage reference plane; the
# starter randomizer centers its focus offsets on wd - 85 um
NOMINAL_SURFACE_H_M = 85e-6
# PUBLIC-SIM: scan pivot ~40 mm above the focal plane: field scale = 1 + (wd - focus) / 40 mm
SCAN_PIVOT_M = 0.040


def hfw_m(mag: float) -> float:
    """Horizontal field width [m] (DOCUMENTED)."""
    return DISPLAY_W_M / mag


def pixel_m(mag: float) -> float:
    """Pixel size [m] at full resolution (DOCUMENTED)."""
    return DISPLAY_W_M / mag / IMG_W


def mag_for_pixel(pixel: float) -> float:
    return DISPLAY_W_M / (pixel * IMG_W)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def full_frame_time_s(dwell_s: float) -> float:
    """PUBLIC-SIM: seconds per full 1024 x 768 frame; 0.2 s at 0.1 us, 1.3 s at 1 us, 2.4 s at 10 us."""
    return 0.2 + (math.log10(dwell_s * 1e6) + 1.0) * 1.1


RES_DIVISOR = {"1024x768": 1, "512x384": 2, "256x192": 4, "128x96": 8, "64x48": 16, "32x24": 32, "16x12": 64}


def frame_time_s(dwell_s: float, res: str = "1024x768", reduced: bool = False, rsize: float = 25.0) -> float:
    """PUBLIC-SIM estimate of ``readouts.frameTime``. The read-out is always preferred when at hand."""
    k = RES_DIVISOR.get(res, 1)
    full = full_frame_time_s(dwell_s)
    if reduced:
        rf = rsize / 100.0
        return max(0.04, full * rf * rf / (k * k))
    return max(1.0 / 60.0, full / (k * k))


def alpha_rad(spot: float, wd_m: float) -> float:
    """PUBLIC-SIM: beam convergence semi-angle; blur radius = alpha * defocus."""
    return 0.05 * (0.6 + 0.08 * spot) / (wd_m * 1e3)


def probe_m(spot: float, wd_m: float, hv_v: float) -> float:
    """PUBLIC-SIM: probe diameter of an aligned column [m]."""
    return 1e-6 * 0.0012 * 1.45 ** (spot - 1) * (0.7 + 0.03 * wd_m * 1e3) * (15000.0 / hv_v) ** 0.6


def field_scale(wd_m: float, focus_m: float) -> float:
    """PUBLIC-SIM: the scanned field is ``hfw * field_scale``; 1 when focus equals wd."""
    return clamp(1.0 + (wd_m - focus_m) / SCAN_PIVOT_M, 0.8, 1.2)


def level_gain(contrast_pct: float) -> float:
    """PUBLIC-SIM: detector output = (signal - 0.45) * gain + 0.5 + brightness / 100."""
    return 0.25 * 16.0 ** (contrast_pct / 100.0)


def contrast_for_gain(gain: float) -> float:
    return 100.0 * math.log(max(gain, 1e-9) / 0.25, 16.0)


def blur_allowed_px(size_px: float) -> float:
    """PUBLIC-SIM: a target counts as sharp when the blur is at most max(3 px, 0.15 * its size in px)."""
    return max(3.0, 0.15 * size_px)


def blur_px(defocus_m: float, astig_m: float, spot: float, wd_m: float, hv_v: float, pixel: float,
            probe_factor: float = 2.0) -> float:
    """PUBLIC-SIM: blur that the acceptance rule compares with ``blur_allowed_px``.

    ``probe_factor`` covers an unaligned objective aperture (1 + 6 * residual^2, up to about 2).
    """
    geo = (abs(defocus_m) + abs(astig_m)) * alpha_rad(spot, wd_m)
    return math.hypot(geo, probe_m(spot, wd_m, hv_v) * probe_factor) / pixel


# ---- charging (PUBLIC-SIM) ------------------------------------------------------------------------------------------

INSULATION = {"metalens": 1.0, "photonic": 0.8, "asic": 0.5, "soimems": 0.25}
CHARGE_FREE_DOSE = 0.5       # below about 0.52 the equilibrium charge stays under the threshold: no glow, no drift


def current_pa(spot: float, hv_v: float, gun_t: float = 1.0) -> float:
    """PUBLIC-SIM: probe current [pA]."""
    return 1.5 * 1.75 ** (spot - 1) * (hv_v / 15000.0) ** 0.3 * max(0.01, gun_t)


def charge_dose(insulation: float, spot: float, hv_v: float, dwell_s: float, mag: float) -> float:
    """PUBLIC-SIM: the dose-rate number whose equilibrium charge is dose / (dose + 6); under CHARGE_FREE_DOSE nothing charges."""
    kv = hv_v / 1000.0
    kv_charge = clamp((kv - 1.0) / 4.0, 0.03, 1.8)
    return insulation * current_pa(spot, hv_v) * math.sqrt(dwell_s * 1e6) * math.sqrt(mag / 1000.0) * kv_charge * 0.35


def charge_free_hv(insulation: float, spot: float, dwell_s: float, mag: float, hv_max: float = 5000.0) -> float:
    """Highest accelerating voltage [V] (in 100 V steps, at least 1 kV) that keeps the specimen from charging."""
    hv = hv_max
    while hv > 1000.0 and charge_dose(insulation, spot, hv, dwell_s, mag) > CHARGE_FREE_DOSE:
        hv -= 100.0
    return max(hv, 1000.0)
