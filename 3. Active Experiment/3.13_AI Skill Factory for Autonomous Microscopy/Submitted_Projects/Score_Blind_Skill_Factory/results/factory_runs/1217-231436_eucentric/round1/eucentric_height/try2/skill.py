"""eucentric_height: set the stage Z to the eucentric height from the image shift produced by a stage tilt.

Physics
  A feature at height e above (below) the tilt axis moves sideways by e*sin(alpha) when the stage is tilted by alpha.
  The shift between the -alpha and +alpha images is  S = -e * (sin(a+) - sin(a-)) / pixel  (pure geometry: the pixel
  size comes from the image metadata, the tilt from the stage read-back).  S is proportional to the height error e and
  vanishes only at the eucentric height, so  dz = -e = S * pixel / (sin(a+) - sin(a-))  needs no Z calibration.
  (Measured on the twin: S/(sd*e) = -238 px/um for e = -64 ... +45 um and alpha = 0.3 / 1 deg; 1/pixel = 239.)
  The image shift lies along a fixed direction (~6 deg from the camera x axis); it is estimated from the first big
  shift and the shift is projected on it.

  Contrast: at objective focus (total defocus 0) the images are pure noise (no phase contrast), and the contrast of
  the Au particles grows with the defocus (which equals the height error e in um).  So near e = 0 the shift cannot be
  measured at standard focus.  The tilt-induced shift does not depend on the lens, so for the fine steps the
  objective lens is given a fixed offset (+10 um) that keeps the particles visible whatever the small residual e is;
  it is restored at the end.

Procedure
  0. Spread the beam (C2 intensity 0.25; near the crossover the camera sees only a tiny spot, recognised by median <<
     mean; then other intensities are tried), 28.5 kx (4.2 nm/px, 2.1 um field), tilt 0.
  1. Coarse: standard focus, alpha = 0.15 deg (shift 1.2 px/um, so even |e| = 150 um stays inside the 512 px field),
     shift of the +alpha image w.r.t. the -alpha image by FFT cross-correlation (Hanning window, parabolic sub-pixel);
     accepted only if the correlation peak stands out of the noise (peak-to-sidelobe ratio).  Z -= e.
  2. Fine: lens offset on; alpha chosen from the uncertainty of e so that the expected shift is ~50 px (max 3 deg,
     25 px/um): measure, accept if the peak is significant and e agrees with what was expected, move Z by -e.
     Stop when the verifying measurement gives |e| < 0.2 um.  If a measurement is rejected, alpha / lens offset are
     varied.  Tilt and lens are restored at the end.
"""
import math

import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "Eucentric height from the image shift between -alpha and +alpha stage tilts: e = -S*pixel/"
                        "(sin a+ - sin a-); coarse shot at small alpha, then fine shots at larger alpha with a lens "
                        "defocus offset for contrast.",
         "parameters": {"mag": 28500, "alpha0_deg": 0.15, "defocus_um": 10.0, "tol_um": 0.2, "max_meas": 7}}

_N = 512


# ----------------------------------------------------------------------------------------------- images
def _grab(m, n, expo):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, expo)
    return np.asarray(im.data, dtype=float), float(im.metadata.binary_result.pixel_size.x) * 1e6   # um / px


def _xcorr(a, b):
    """(dy, dx) in px such that b(r) ~ a(r - d), and the peak-to-sidelobe ratio of the correlation map."""
    def prep(x):
        x = x - x.mean()
        return x * (np.hanning(x.shape[0])[:, None] * np.hanning(x.shape[1])[None, :])
    c = np.fft.ifft2(np.conj(np.fft.fft2(prep(a))) * np.fft.fft2(prep(b))).real
    c = np.fft.fftshift(c)
    n0, n1 = c.shape
    k = np.unravel_index(int(np.argmax(c)), c.shape)
    d = []
    for ax in (0, 1):
        i = k[ax]
        lo = list(k); hi = list(k)
        lo[ax] = max(i - 1, 0)
        hi[ax] = min(i + 1, c.shape[ax] - 1)
        y0, y1, y2 = c[tuple(lo)], c[k], c[tuple(hi)]
        den = y0 - 2.0 * y1 + y2
        d.append(i + (0.5 * (y0 - y2) / den if den < 0 else 0.0) - c.shape[ax] // 2)
    mask = np.ones(c.shape, bool)
    mask[max(k[0] - 6, 0):k[0] + 7, max(k[1] - 6, 0):k[1] + 7] = False
    rest = c[mask]
    psr = float((c[k] - rest.mean()) / (rest.std() + 1e-12))
    return np.array(d), psr


# ----------------------------------------------------------------------------------------------- hardware
def _tilt(m, deg):
    m.specimen.stage.absolute_move(StagePosition(a=math.radians(deg)))
    return math.degrees(float(m.specimen.stage.position.a))


def _z_um(m):
    return float(m.specimen.stage.position.z) * 1e6


def _goto_z(m, z_um):
    _tilt(m, 0.0)
    m.specimen.stage.absolute_move(StagePosition(z=float(z_um) * 1e-6))
    return _z_um(m)


def _set_df(m, um):
    m.optics.focusing.tem.defocus = float(um) * 1e-6


def _beam_score(im):
    """~1 for a spread beam (median ~ mean, bright everywhere); << 1 near the crossover (tiny bright spot, dark rest).
    Bright Au particles raise the maximum, so the maximum is not used."""
    med = float(np.median(im))
    return med / (float(im.mean()) + 1e-9) if med > 100.0 else 0.0


def _beam_ok(im):
    return _beam_score(im) > 0.7


def _measure(m, st, alpha):
    """One -alpha / +alpha pair at the present Z.  Returns dict(S, psr, sd, px, beam)."""
    order = (-alpha, alpha) if st["next_neg"] else (alpha, -alpha)
    ims, angs = {}, {}
    for a in order:
        key = a > 0
        angs[key] = _tilt(m, a)
        ims[key], px = _grab(m, _N, st["expo"])
    st["next_neg"] = order[-1] > 0                       # next pair starts where this one ended
    sd = math.sin(math.radians(angs[True])) - math.sin(math.radians(angs[False]))
    S, psr = _xcorr(ims[False], ims[True])
    return {"S": S, "psr": psr, "sd": sd, "px": px, "beam": _beam_ok(ims[False]), "bscore": _beam_score(ims[False])}


def _e_of(r, st):
    """Height error (um) from a measurement: e = -(S . u) * px / sd,  u = shift direction (x-positive)."""
    S = r["S"]
    if st["u"] is None and float(np.hypot(*S)) >= 15.0:
        u = S / float(np.hypot(*S))
        st["u"] = u if u[1] >= 0 else -u               # (dy, dx) unit vector with dx >= 0
    proj = float(S @ st["u"]) if st["u"] is not None else float(S[1])
    if abs(r["sd"]) < 1e-9:
        return None
    return -proj * r["px"] / r["sd"]


# ----------------------------------------------------------------------------------------------- the skill
def run(microscope, mag=28500, alpha0_deg=0.15, defocus_um=10.0, tol_um=0.2, max_meas=7, expo=0.2, **params):
    m = microscope
    log = {"meas": []}
    df0 = None
    try:
        z0 = _z_um(m)
        log["z_start_um"] = z0
        try:
            df0 = float(m.optics.focusing.tem.defocus)
        except Exception:
            df0 = 0.0
        _tilt(m, 0.0)
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
        m.optics.intensity = 0.25
        st = {"next_neg": True, "u": None, "expo": expo}
        dfc = {"v": None}

        def df(v):                                       # lens offset (um), set only when it changes
            if dfc["v"] != v:
                _set_df(m, v)
                dfc["v"] = v

        # ---- 1. coarse shot at standard focus, small alpha
        df(0.0)
        r = _measure(m, st, alpha0_deg)
        log["intensity"] = 0.25
        if not r["beam"]:                                # near the crossover: spread the beam differently
            tried = [(r["bscore"], 0.25, r)]
            for val in (0.75, 0.1, 0.9, 0.35):
                m.optics.intensity = float(val)
                r = _measure(m, st, alpha0_deg)
                tried.append((r["bscore"], val, r))
                log["intensity"] = val
                if r["beam"]:
                    break
            if not r["beam"]:                            # none is good: keep the best one
                _, val, r = max(tried, key=lambda t: t[0])
                m.optics.intensity = float(val)
                log["intensity"] = val
        e1 = None
        if r["psr"] >= 25.0 and float(np.hypot(*r["S"])) < 0.45 * _N:
            e1 = _e_of(r, st)
        log["meas"].append({"stage": "coarse", "alpha": alpha0_deg, "S": r["S"].tolist(), "psr": round(r["psr"], 1),
                            "e": e1})
        z = _z_um(m)
        if e1 is not None:
            z = _goto_z(m, z - max(-200.0, min(200.0, e1)))
            sigma = 0.01 * abs(e1) + 0.8
        else:
            sigma = 8.0                                  # no usable peak: e is probably small (no contrast at focus)

        # ---- 2. fine shots with a lens offset for contrast
        plans = [(1.0, defocus_um), (0.3, -defocus_um), (0.1, 0.0), (1.0, 2.5 * defocus_um)]
        nfail = 0
        done = False
        for it in range(max_meas):
            scale, dfv = plans[min(nfail, len(plans) - 1)]
            df(dfv)
            if r is not None:
                pxu = r["px"]
            sd_t = 50.0 * pxu / max(sigma, 0.05)
            alpha = min(3.0, max(0.15, math.degrees(math.asin(min(sd_t / 2.0, 0.99))))) * scale
            alpha = max(0.05, alpha)
            r = _measure(m, st, alpha)
            e = _e_of(r, st)
            tight = nfail < 2
            ok = (e is not None and r["psr"] >= 10.0 and float(np.hypot(*r["S"])) < 0.45 * _N
                  and (not tight or abs(e) <= 4.0 * sigma + 1.0))
            log["meas"].append({"stage": "fine", "alpha": round(alpha, 3), "df": dfv, "S": r["S"].tolist(),
                                "psr": round(r["psr"], 1), "e": e, "ok": bool(ok), "sigma": round(sigma, 3)})
            if not ok:
                nfail += 1
                sigma = max(sigma, 3.0) * 2.0
                continue
            nfail = 0
            if abs(e) < tol_um:
                done = True
                break
            z = _goto_z(m, _z_um(m) - max(-200.0, min(200.0, e)))
            sigma = 0.01 * abs(e) + 0.15
        log["ok"] = done
    except Exception as ex:                              # never raise: leave the best state we have
        log["error"] = repr(ex)
    try:
        _tilt(m, 0.0)
    except Exception:
        pass
    try:
        if df0 is not None:
            _set_df(m, df0)
    except Exception:
        pass
    try:
        log["z_end_um"] = _z_um(m)
    except Exception:
        pass
    return log
