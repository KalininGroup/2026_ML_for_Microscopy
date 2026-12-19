import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from skimage.registration import phase_cross_correlation

SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "Eucentric height from tilt-induced image shift at ~20 kx, knob +/-30 um defocus, "
                        "signed calibration with a known Z step, verification step capped at 3 um.",
         "parameters": {"tilt_deg": 0.25, "size": 512, "exposure": 0.2}}


def _pos(m):
    p = m.specimen.stage.position
    return [float(p.x or 0.0), float(p.y or 0.0), float(p.z or 0.0), float(p.a or 0.0), float(p.b or 0.0)]


def _move(m, x, y, z, a, b):
    m.specimen.stage.absolute_move(StagePosition(x=x, y=y, z=z, a=a, b=b))
    return _pos(m)


def _img(m, size, exp):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
    d = im.data.astype(float)
    px = float(im.metadata.binary_result.pixel_size.x)
    return d, px


def _prep(d):
    d = d - d.mean()
    w = np.outer(np.hanning(d.shape[0]), np.hanning(d.shape[1]))
    return d * w


def _h(m, tilt, size, exp):
    x, y, z, a0, b = _pos(m)
    p1 = _move(m, x, y, z, tilt, b)
    d1, px = _img(m, size, exp)
    p2 = _move(m, x, y, z, -tilt, b)
    d2, _ = _img(m, size, exp)
    _move(m, x, y, z, 0.0, b)
    sh, _, _ = phase_cross_correlation(_prep(d1), _prep(d2), upsample_factor=20)
    ds = np.sin(p1[3]) - np.sin(p2[3])
    if abs(ds) < 1e-6:
        ds = 2 * np.sin(tilt)
    h = np.array([sh[1], sh[0]]) * px / ds
    print(f"  h: a+={np.degrees(p1[3]):.3f} a-={np.degrees(p2[3]):.3f} mean={d1.mean():.0f} "
          f"shift_px=({sh[1]:.2f},{sh[0]:.2f}) h_um=({h[0]*1e6:.2f},{h[1]*1e6:.2f})")
    return h


def _good_h(m, tilt, size, exp):
    a = _h(m, tilt, size, exp)
    b = _h(m, tilt, size, exp)
    if np.linalg.norm(a - b) < 2e-6:
        return 0.5 * (a + b)
    c = _h(m, tilt, size, exp)
    for u, v in ((a, c), (b, c)):
        if np.linalg.norm(u - v) < 2e-6:
            return 0.5 * (u + v)
    print("  junk (repeats disagree)")
    return None


def run(microscope, tilt_deg=0.25, size=512, exposure=0.2, **_):
    m = microscope
    f = m.optics.focusing.tem
    s0 = _pos(m)
    print("start pos", [f"{v:.3e}" for v in s0])
    mag0 = m.optics.magnification.value
    int0 = float(m.optics.intensity)
    df0 = float(f.defocus)
    tilt = np.radians(tilt_deg)
    x, y, b = s0[0], s0[1], s0[4]
    z = s0[2]
    try:
        mags = list(m.optics.magnification.available_values)
        mg = min(mags, key=lambda v: abs(float(v.nominal) - 20000))
        m.optics.magnification.value = mg
        m.optics.intensity = 0.0
        print("mag", mg.nominal)
        _move(m, x, y, z, 0.0, b)

        h0 = None
        zoff = 0.0
        for zstep in (0.0, 20e-6):
            if zstep:
                zoff = zstep
                p = _move(m, x, y, s0[2] + zoff, 0.0, b)
                print("Z step +20um ->", p[2])
            for knob in (30e-6, -30e-6):
                f.defocus = knob
                print("knob", knob)
                h0 = _good_h(m, tilt, size, exposure)
                if h0 is not None:
                    break
            if h0 is not None:
                break
        if h0 is None:
            print("no good data; restoring Z")
            _move(m, x, y, s0[2], 0.0, b)
            return {"z_m": s0[2], "solved": False}
        zc = _pos(m)[2]
        k = None
        for dz in (10e-6, -10e-6):
            p = _move(m, x, y, zc + dz, 0.0, b)
            print("calib Z", p[2])
            h1 = _good_h(m, tilt, size, exposure)
            if h1 is None:
                continue
            kk = (h1 - h0) / (p[2] - zc)
            print("k", kk, np.linalg.norm(kk))
            if 0.7 <= np.linalg.norm(kk) <= 1.4:
                k = kk
                break
        if k is None:
            print("calibration failed; assume k along h0 is unsafe -> keep Z")
            _move(m, x, y, s0[2], 0.0, b)
            return {"z_m": s0[2], "solved": False}
        err = float(np.dot(h0, k) / np.dot(k, k))
        znew = zc - err
        print(f"error {err*1e6:.2f} um -> Z {znew*1e6:.2f} um")
        p = _move(m, x, y, znew, 0.0, b)
        print("Z readback", p[2])
        f.defocus = 30e-6
        hv = _good_h(m, tilt, size, exposure)
        if hv is None:
            f.defocus = -30e-6
            hv = _good_h(m, tilt, size, exposure)
        if hv is not None:
            e2 = float(np.dot(hv, k) / np.dot(k, k))
            print(f"verify error {e2*1e6:.2f} um")
            if abs(e2) < 3e-6:
                p = _move(m, x, y, p[2] - e2, 0.0, b)
                print("final Z", p[2])
            else:
                print("verify too large, not applied")
        return {"z_m": _pos(m)[2]}
    finally:
        try:
            pe = _pos(m)
            _move(m, pe[0], pe[1], pe[2], 0.0, pe[4])
        except Exception as e:
            print("tilt restore fail", e)
        f.defocus = df0
        m.optics.intensity = int0
        m.optics.magnification.value = mag0
        print("restored; end pos", _pos(m))
