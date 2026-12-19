# SKILL
"""Centre the C2 aperture by nulling the beam-centroid walk between two intensities around the crossover.

The walk W = c(I_high) - c(I_low) is independent of constant beam shift and proportional to the aperture offset.
Both intensities are always approached from below, because the beam position depends on the sweep direction.
The response starts from a nominal value and is refined from the skill's own moves; a full 2x2 Jacobian is
measured if the first correction does not behave as expected."""
import math
import numpy as np
from autoscript_tem_microscope_client.structures import Point
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture by nulling the intensity-induced walk of the beam centroid on the "
                        "FluCam, with hysteresis-free intensity sweeps and a self-refined response.",
         "parameters": {}}

K_NOMINAL = 0.35      # centroid walk (m) per aperture offset (m) per unit intensity


def _centroid(m, exp):
    """Beam centroid in metres (x right, y up), lit fraction and clipping flag; None if there is no beam."""
    for g in (1.0, 10.0):
        im = m.acquisition.acquire_camera_image(CameraType.FLUCAM, 512, exp * g)
        a = np.asarray(im.data).astype(float)
        if a.ndim == 3:
            a = a.mean(axis=2)
        pk = float(np.percentile(a, 99.95))
        if pk > 50:
            break
    else:
        return None
    px = im.metadata.binary_result.pixel_size.x
    mask = a > 0.3 * pk
    q = np.where(mask, a, 0.0)
    s = q.sum()
    if s <= 0:
        return None
    h, w = a.shape
    cx = float((q.sum(axis=0) * np.arange(w)).sum() / s) - (w - 1) / 2
    cy = (h - 1) / 2 - float((q.sum(axis=1) * np.arange(h)).sum() / s)
    border = int(mask[:2].sum() + mask[-2:].sum() + mask[:, :2].sum() + mask[:, -2:].sum())
    area = float(mask.mean())
    return {"c": np.array([cx * px, cy * px]), "area": area, "pk": pk,
            "clipped": border > 8 or area > 0.6}


def _set_mag(m, nominal):
    vals = list(m.optics.magnification.available_values)
    v = min(vals, key=lambda q: abs(math.log(q.nominal / nominal)))
    m.optics.magnification.value = v
    return v.nominal


def run(m, i_low=0.45, i_high=0.51, exposure=0.02, tol=0.03e-6, max_iter=7):
    o = m.optics
    c2 = o.aperture_mechanisms.C2
    if str(c2.insertion_state) != "Inserted":
        c2.insert()
    if str(m.detectors.screen.position) != "Inserted":
        m.detectors.screen.insert()
    i_start = o.intensity
    mag_start = o.magnification.value
    mags = [20000, 14000, 7300]
    state = {"mag": _set_mag(m, mags.pop(0))}

    def walk():
        """Centroid walk; both intensities reached by raising the intensity. Lowers the mag if clipped."""
        while True:
            o.intensity = i_low - 0.06
            o.intensity = i_low
            a = _centroid(m, exposure)
            o.intensity = i_high
            b = _centroid(m, exposure)
            good = a is not None and b is not None and not a["clipped"] and not b["clipped"]
            if good:
                state["areas"] = (round(a["area"], 3), round(b["area"], 3))
                return b["c"] - a["c"]
            if not mags:
                if a is None or b is None:
                    return None
                state["warning"] = "beam clipped"
                return b["c"] - a["c"]
            state["mag"] = _set_mag(m, mags.pop(0))

    def get():
        p = c2.position
        return np.array([p.x, p.y])

    def put(p):
        c2.position = Point(float(p[0]), float(p[1]))

    def measured_jacobian(p, w0, step=3e-6):
        cols = []
        for d in (np.array([step, 0.0]), np.array([0.0, step])):
            put(p + d)
            w = walk()
            if w is None:
                put(p)
                return None
            cols.append((w - w0) / step)
        put(p)
        return np.column_stack(cols)

    J = np.eye(2) * K_NOMINAL * (i_high - i_low)
    p_first = get()
    p = p_first.copy()
    w = walk()
    if w is None:
        o.intensity = i_start
        o.magnification.value = mag_start
        print("no beam on the FluCam")
        return {"ok": False, "why": "no beam on the FluCam"}

    full = False
    ok = False
    hist = []
    for it in range(max_iter):
        d = -np.linalg.solve(J, w)
        n = float(np.hypot(*d))
        hist.append(round(n * 1e6, 3))
        print("it %d p=(%.3f,%.3f)um walk=(%.2f,%.2f)nm predicted move=(%.3f,%.3f)um mag=%s areas=%s"
              % (it, p[0] * 1e6, p[1] * 1e6, w[0] * 1e9, w[1] * 1e9, d[0] * 1e6, d[1] * 1e6,
                 state["mag"], state.get("areas")))
        if n < tol:
            ok = True
            break
        if n > 25e-6:
            d *= 25e-6 / n
        put(p + d)
        p_new = get()
        w_new = walk()
        if w_new is None:
            put(p)
            print("beam lost after the move, aperture put back")
            break
        dp, dw = p_new - p, w_new - w
        ratio = float(np.hypot(*w_new) / max(np.hypot(*w), 1e-15))
        if ratio > 0.35 and np.hypot(*w_new) > 3e-9 and not full:
            Jm = measured_jacobian(p_new, w_new)
            if Jm is not None and abs(np.linalg.det(Jm)) > 1e-7:
                J = Jm
                full = True
                print("measured J", np.round(J, 5).tolist())
        elif float(np.hypot(*dp)) > 1.5e-6:
            # rank-one (Broyden) update along a move long enough to be well above the noise
            Jn = J + np.outer(dw - J @ dp, dp) / float(dp @ dp)
            if abs(np.linalg.det(Jn)) > 1e-7:
                J = Jn
        p, w = p_new, w_new

    o.intensity = i_start
    o.magnification.value = mag_start
    end = get()
    print("start (%.3f,%.3f) end (%.3f,%.3f)um shift %.3fum J=%s ok=%s"
          % (p_first[0] * 1e6, p_first[1] * 1e6, end[0] * 1e6, end[1] * 1e6,
             float(np.hypot(*(end - p_first))) * 1e6, np.round(J, 5).tolist(), ok))
    return {"ok": ok, "predicted_error_um": hist, "position_um": [round(float(v) * 1e6, 3) for v in end],
            "warning": state.get("warning", "")}
