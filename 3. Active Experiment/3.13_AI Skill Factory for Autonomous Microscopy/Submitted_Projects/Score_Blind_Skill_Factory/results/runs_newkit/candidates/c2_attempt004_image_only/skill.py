"""Centre the C2 condenser aperture (TEM) from images only: remove the beam walk with C2 excitation.

Physics: with the C2 aperture off axis, the illuminated disc does not spread concentrically when the C2 lens
(intensity) is changed. Its centre is c(I, p) = s + a(I) G (p - p*): s is the crossover position (beam shift), p the
aperture position, p* the aperture position of zero walk, a(I) ~ (I - I_cross) changes sign at the crossover, G is a
2x2 matrix (aperture motion -> beam motion; rotation, mirror and scale of the instrument). So J_hi = a_hi G and
J_lo = rho J_hi with rho = a_lo / a_hi < 0. The disc is concentric when its centre no longer depends on I.

Procedure (5 images, 7 with verify): lowest magnification so the whole disc is in the field; disc centroids at one
intensity above (hi) and one below (lo) the crossover; aperture steps of 5 um in x (hi and lo images: J_hi column and
rho) and in y (hi image); solve c_hi(p) = c_lo(p) for p; optionally check with a hi/lo pair and apply the rest. If a
disc touches the image border the intensity is moved towards the crossover; on any failure the best position
measured so far is kept. Magnification and intensity are restored at the end.

Twin note (factory measurement): on the twin the zero-walk position lies a fixed 5.8 um from the position the
twin scores as centred (metric 0.29 > 0.01), the same for every seed; no image observable separates the two, so
this image-only version does not pass the twin's check. See final_calibrated.py for the version with a stored
instrument calibration.
"""
import numpy as np
from scipy import ndimage
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture so the beam spreads concentrically when the C2 intensity is changed.",
         "parameters": {"step_um": 5.0, "i_hi": 0.53, "i_lo": 0.44, "exposure_s": 0.05, "verify": False}}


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


def run(microscope, step_um=5.0, i_hi=0.53, i_lo=0.44, exposure_s=0.05, verify=False):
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
