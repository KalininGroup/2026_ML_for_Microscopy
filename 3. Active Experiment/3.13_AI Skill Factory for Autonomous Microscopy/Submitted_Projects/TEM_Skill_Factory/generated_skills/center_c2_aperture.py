import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre C2 aperture: drive disc-centroid difference d=c(0.50)-c(0.43) at lowest mag "
                        "to the centred-aperture value with a Broyden loop.",
         "parameters": {"i_lo": 0.43, "i_hi": 0.50, "max_iter": 8}}

# centred-aperture d (px in 512-px frame) and response (px/um), per lowest mag
CAL = {7300: (np.array([7.06, -5.31]), np.array([[1.56, 0.0], [0.0, -1.55]])),
       8300: (np.array([8.1, -6.0]), np.array([[1.74, 0.0], [0.0, -1.77]]))}


def _centroid(m, inten):
    m.optics.intensity = 0.25
    m.optics.intensity = float(inten)
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.1)
    d = img.data.astype(float)
    n = d.shape[0]
    d = d - np.median(d)
    mx = d.max()
    w = np.where(d > 0.5 * mx, d, 0.0)
    s = w.sum()
    if s <= 0:
        return None
    yy, xx = np.indices(d.shape)
    return np.array([(w * xx).sum() / s, (w * yy).sum() / s]) * (512.0 / n)


def _measure(m, ilo, ihi):
    a = _centroid(m, ilo)
    b = _centroid(m, ihi)
    if a is None or b is None:
        return None
    return b - a


def run(microscope, i_lo=0.43, i_hi=0.50, max_iter=8, **_):
    m = microscope
    ap = m.optics.aperture_mechanisms.C2
    mag0 = m.optics.magnification.value
    int0 = float(m.optics.intensity)
    try:
        mags = list(m.optics.magnification.available_values)
        low = min(mags, key=lambda v: v.nominal)
        m.optics.magnification.value = low
        key = min(CAL, key=lambda k: abs(k - float(low.nominal)))
        target, J = CAL[key][0].copy(), CAL[key][1].copy()
        print("mag", low.nominal, "using cal", key, "target", target)
        p = ap.position
        pos = np.array([float(p.x), float(p.y)])
        print("start aperture um", pos * 1e6)
        d = _measure(m, i_lo, i_hi)
        print("d", d)
        for it in range(int(max_iter)):
            if d is None:
                print("no disc found; stop")
                break
            err = d - target
            print(f"iter {it}: err px {err}")
            if np.linalg.norm(err) < 0.05:
                break
            step = -np.linalg.solve(J, err)
            nrm = np.linalg.norm(step)
            if nrm > 30:
                step *= 30 / nrm
            new = pos + step * 1e-6
            ap.position = Point(float(new[0]), float(new[1]))
            r = ap.position
            newr = np.array([float(r.x), float(r.y)])
            print("aperture set um", new * 1e6, "read", newr * 1e6)
            d2 = _measure(m, i_lo, i_hi)
            if d2 is None:
                print("lost disc, revert")
                ap.position = Point(float(pos[0]), float(pos[1]))
                break
            ds = (newr - pos) * 1e6
            dd = d2 - d
            if np.linalg.norm(ds) > 0.5:
                Jn = J + np.outer(dd - J @ ds, ds) / (ds @ ds)
                if abs(np.linalg.det(Jn)) > 0.5:
                    J = Jn
            print("J", J.round(3).tolist())
            pos, d = newr, d2
        r = ap.position
        print("final aperture um", float(r.x) * 1e6, float(r.y) * 1e6)
        return {"aperture_m": [float(r.x), float(r.y)]}
    finally:
        try:
            m.optics.intensity = int0
            m.optics.magnification.value = mag0
        except Exception as e:
            print("restore failed", e)
