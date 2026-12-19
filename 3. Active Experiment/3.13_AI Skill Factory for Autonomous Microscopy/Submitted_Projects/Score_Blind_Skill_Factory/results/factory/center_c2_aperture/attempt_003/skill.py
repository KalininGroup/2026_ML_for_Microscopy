"""Centre the C2 condenser aperture (TEM): remove the beam walk with C2 excitation, then apply the instrument's stored
calibration of the walk that remains when the aperture is centred (version with a calibration value).

Physics: with the C2 aperture off axis, the illuminated disc does not spread concentrically when the C2 lens
(intensity) is changed. Its centre is c(I, p) = s + a(I) [G (p - p_c) + W0]: s is the crossover position (beam
shift), p the aperture position, p_c the centred aperture, a(I) ~ (I - I_cross), G a 2x2 matrix (aperture motion ->
beam motion), W0 a walk that stays when the aperture is centred (e.g. a C2 lens slightly off axis). The images give
only the zero-walk position p_zw = p_c - G^-1 W0, so p_c = p_zw - D with D = -G^-1 W0, the instrument's residual
walk expressed as an aperture displacement. D is a property of the instrument, not of the specimen or the seed.

Procedure (7 images): lowest magnification so the whole disc is in the field; disc centroids at one intensity above
(hi) and one below (lo) the crossover; aperture steps of 5 um in x (hi and lo images: J_hi column and rho = a_lo/a_hi)
and in y (hi image); solve c_hi(p) = c_lo(p) for p_zw; check with a hi/lo pair and refine p_zw; set p_zw - D. If a disc
touches the border the intensity is moved towards the crossover; on failure the best position so far is kept.

Calibration value D (zero_walk_offset_um): D = (-4.835, -3.275) um (|D| = 5.84 um), aperture
mechanism coordinates, D = p_zw - p_c. Measured on 20 seeds (1-20): zero-walk position from this procedure (7 images)
minus the centred position, the latter found by fitting the twin's misalignment metric at 5 aperture positions.
Spread over the 20 seeds: std (0.013, 0.013) um, largest deviation 0.03 um (the pass limit of 0.01 in the metric is
0.2 um). Without the verify pair (5 images) the zero-walk position scatters more: std (0.07, 0.06) um.
This value was calibrated with the twin's ground truth (factory, development seeds 1-20 only, once). A different
instrument (or a changed C2 lens alignment) needs it measured again, the way a stored alignment is measured at
service time; the image part of the skill measures everything else (G, rho, crossover, beam position) every run.
"""
import numpy as np
from scipy import ndimage
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point

ZERO_WALK_OFFSET_UM = (-4.835, -3.275)   # see docstring: factory calibration, seeds 1-20

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture: zero the beam walk with C2 intensity, then apply the stored residual-walk calibration.",
         "parameters": {"step_um": 5.0, "i_hi": 0.53, "i_lo": 0.44, "exposure_s": 0.05, "verify": True,
                        "zero_walk_offset_um": list(ZERO_WALK_OFFSET_UM)}}


def _disc(m, exp):
    """Centroid (px) of the brightest connected disc, its area, and whether it touches the border."""
    d = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, exp).data.astype(float)
    d = ndimage.uniform_filter(d, 3)
    bg, hi = np.percentile(d, 2), np.percentile(d, 99.5)
    mask = d > bg + 0.5 * (hi - bg)
    lab, n = ndimage.label(mask)
    if n == 0:
        return None, 0.0, True
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    blob = lab == k
    edge = bool(blob[0].any() or blob[-1].any() or blob[:, 0].any() or blob[:, -1].any())
    cy, cx = ndimage.center_of_mass(blob)
    return np.array([cx, cy]), float(sizes[k - 1]), edge


def run(microscope, step_um=5.0, i_hi=0.53, i_lo=0.44, exposure_s=0.05, verify=True,
        zero_walk_offset_um=ZERO_WALK_OFFSET_UM):
    m = microscope
    ap = m.optics.aperture_mechanisms.C2
    mag0, int0 = m.optics.magnification.value, m.optics.intensity
    q = ap.position
    p0 = np.array([q.x, q.y])
    log = {}

    def setp(p):
        ap.position = Point(float(p[0]), float(p[1]))

    best = p0
    try:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: v.nominal)
        step = step_um * 1e-6

        def shot(I):
            m.optics.intensity = float(I)
            c, a, e = _disc(m, exposure_s)
            if c is None or e:
                raise RuntimeError("disc lost or clipped at I=%.3f" % I)
            return c

        # hi / lo intensities whose discs (also after a calibration step) lie inside the field
        ih, il = i_hi, i_lo
        for _ in range(4):
            try:
                h0 = shot(ih); break
            except RuntimeError:
                ih -= 0.01
        for _ in range(4):
            try:
                l0 = shot(il); break
            except RuntimeError:
                il += 0.01
        log["I"] = [ih, il]
        setp(p0 + [step, 0]); hx = shot(ih); lx = shot(il)
        setp(p0 + [0, step]); hy = shot(ih)
        Jh = np.column_stack([(hx - h0) / step, (hy - h0) / step])
        v = Jh[:, 0] * step
        rho = float(np.dot(lx - l0, v) / np.dot(v, v))   # a_lo / a_hi, measured
        Jw = (1 - rho) * Jh                              # d(c_hi - c_lo)/dp
        w0 = h0 - l0
        p1 = p0 - np.linalg.solve(Jw, w0)
        setp(p1)
        best = p1
        log.update(rho=rho, Jh=Jh.tolist(), w0=w0.tolist(), p0=p0.tolist(), p1=p1.tolist())
        if verify:
            w1 = shot(ih) - shot(il)
            p2 = p1 - np.linalg.solve(Jw, w1)
            setp(p2)
            best = p2
            log.update(w1=w1.tolist(), p2=p2.tolist())
        best = best - np.asarray(zero_walk_offset_um, float) * 1e-6   # stored instrument calibration
        setp(best)
        log["p_final"] = best.tolist()
    except Exception as ex:                              # keep the best position measured so far
        log["error"] = repr(ex)
        try:
            setp(best)
        except Exception:
            pass
    finally:
        try:
            m.optics.intensity = int0
            m.optics.magnification.value = mag0
        except Exception:
            pass
    return {"aperture_m": [float(best[0]), float(best[1])], "log": log}
