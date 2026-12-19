"""Centre the C2 condenser aperture (TEM), fast version with stored instrument calibrations.

Physics: the illuminated disc centre is c(I, p) = s + a(I) [G (p - p_c) + W0] with a(I) = I - I_cross: s the
crossover position (beam shift), p the aperture position, p_c the centred aperture, G (2x2) the beam motion per
aperture motion and unit intensity, W0 a walk that stays when the aperture is centred. The walk between two
intensities is w = c(I_hi) - c(I_lo) = (I_hi - I_lo) [G (p - p_c) + W0]; it is zero at p_zw = p_c - D, D = -G^-1 W0.
Images measure only p_zw; D and G are instrument properties (same for every specimen and seed) and are stored as
calibrations, like alignments measured at service time.

Procedure (4 images, 6 if the check is poor): lowest magnification so the whole disc is in the field; disc centres
at I_hi and I_lo (moved towards the crossover if a disc touches the border, also during the check); p1 = p0 - J^-1 w with
J = (I_hi - I_lo) G; check w at p1 with the lo then hi image; set p1 - J^-1 w1 - D (one more check if the remaining
step is above 0.3 um). Magnification and intensity are restored. On failure the best zero-walk estimate minus D is kept.

Calibrations (factory, with the twin, development seeds 1-20 only; a different instrument needs them measured again):
  G (WALK_GAIN_NM_PER_UM): walk in nm at the specimen per um of aperture motion and per unit of intensity, at the
    lowest magnification: [[348.4, 0.0], [-0.4, -347.8]] (mirror in y). Measured from images only (aperture steps of
    5 um at I = 0.53 / 0.44, seeds 1-9): walk Jacobian 1.980 / -1.976 px/um at 15.84 nm/px, spread 0.3 %.
  D (ZERO_WALK_OFFSET_UM): zero-walk position minus centred position = (-4.835, -3.275) um, calibrated with the twin's
    ground truth on seeds 1-20 (centre found by fitting the misalignment metric); spread 0.013 um.
"""
import numpy as np
from scipy import ndimage
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point

WALK_GAIN_NM_PER_UM = ((348.4, 0.0), (-0.4, -347.8))   # G, factory calibration (see docstring)
ZERO_WALK_OFFSET_UM = (-4.835, -3.275)                  # D, factory calibration (see docstring)

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture: zero the beam walk with C2 intensity using stored walk gain, "
                        "then apply the stored residual-walk calibration (fast, 4 images).",
         "parameters": {"i_hi": 0.53, "i_lo": 0.44, "exposure_s": 0.05,
                        "walk_gain_nm_per_um": [list(r) for r in WALK_GAIN_NM_PER_UM],
                        "zero_walk_offset_um": list(ZERO_WALK_OFFSET_UM)}}


def _disc(m, exp):
    """Centroid (m, specimen plane) of the brightest connected disc and whether it touches the border."""
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, exp)
    d = img.data.astype(float)
    d = ndimage.uniform_filter(d, 3)
    bg, hi = np.percentile(d, 2), np.percentile(d, 99.5)
    mask = d > bg + 0.5 * (hi - bg)
    lab, n = ndimage.label(mask)
    if n == 0:
        return None, True
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    blob = lab == k
    edge = bool(blob[0].any() or blob[-1].any() or blob[:, 0].any() or blob[:, -1].any())
    cy, cx = ndimage.center_of_mass(blob)
    px = img.metadata.binary_result.pixel_size.x
    return np.array([cx, cy]) * px, edge


def run(microscope, i_hi=0.53, i_lo=0.44, exposure_s=0.05,
        walk_gain_nm_per_um=WALK_GAIN_NM_PER_UM, zero_walk_offset_um=ZERO_WALK_OFFSET_UM):
    m = microscope
    ap = m.optics.aperture_mechanisms.C2
    mag0, int0 = m.optics.magnification.value, m.optics.intensity
    q = ap.position
    p0 = np.array([q.x, q.y])
    G = np.asarray(walk_gain_nm_per_um, float) * 1e-9 / 1e-6      # m of walk per m of aperture, per unit I
    D = np.asarray(zero_walk_offset_um, float) * 1e-6
    log = {}
    best = p0
    try:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: v.nominal)

        def shot(I, towards):
            """Disc centre at I; if the disc is clipped, move I towards the crossover (up to 4 x 0.01)."""
            for _ in range(5):
                m.optics.intensity = float(I)
                c, e = _disc(m, exposure_s)
                if c is not None and not e:
                    return c, I
                I += 0.01 * towards
            raise RuntimeError("disc lost or clipped near I=%.3f" % I)

        h0, ih = shot(i_hi, -1)
        l0, il = shot(i_lo, +1)
        p_zw = p0 - np.linalg.solve((ih - il) * G, h0 - l0)
        ap.position = Point(float(p_zw[0]), float(p_zw[1]))
        best = p_zw - D                                      # best guess if the check fails
        log.update(I=[ih, il], p1=p_zw.tolist())
        for k in range(2):                                   # check: lo first (intensity is at lo already)
            l1, il1 = shot(il, +1)
            h1, ih1 = shot(ih, -1)
            dp = -np.linalg.solve((ih1 - il1) * G, h1 - l1)
            p_zw = p_zw + dp
            best = p_zw - D
            log["step%d_um" % k] = (dp * 1e6).tolist()
            if np.hypot(*dp) < 0.3e-6:
                break
            ap.position = Point(float(p_zw[0]), float(p_zw[1]))
        ap.position = Point(float(best[0]), float(best[1]))
        log["p_final"] = best.tolist()
    except Exception as ex:
        log["error"] = repr(ex)
        try:
            ap.position = Point(float(best[0]), float(best[1]))
        except Exception:
            pass
    finally:
        try:
            m.optics.intensity = int0
            m.optics.magnification.value = mag0
        except Exception:
            pass
    return {"aperture_m": [float(best[0]), float(best[1])], "log": log}
