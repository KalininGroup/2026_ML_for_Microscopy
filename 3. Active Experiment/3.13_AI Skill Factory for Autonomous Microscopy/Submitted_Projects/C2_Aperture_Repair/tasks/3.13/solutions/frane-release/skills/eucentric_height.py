# SKILL
import time
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {
    "name": "eucentric_height",
    "task": "eucentric_height", "instrument": "TEM",   # label completed by hand: the scorer files a skill under "task"
    "description": "Set stage Z to the eucentric height from the image walk "
                   "between two small alpha tilts (self-calibrating line fit).",
    "parameters": {},
}


def _prep(d, px):
    # divide out the illumination, mask the dark surround, smooth, window
    bg = ndi.gaussian_filter(d, 150e-9 / px)
    lit = bg > 0.2 * np.percentile(bg, 99)
    g = np.where(lit, d / np.maximum(bg, 1e-9) - 1.0, 0.0)
    g = ndi.gaussian_filter(g, max(0.8, 5e-9 / px))
    s = g[lit].std() + 1e-12
    g = np.clip(g / s, -4, 4) * lit
    w = np.hanning(d.shape[0])[:, None] * np.hanning(d.shape[1])[None, :]
    return (g - g.mean()) * w


def _shift(a, b, px, rmax_um=0.7):
    # shift of b relative to a in um (x, y) and the normalised peak
    ga, gb = _prep(a, px), _prep(b, px)
    c = np.fft.ifft2(np.fft.fft2(gb) * np.conj(np.fft.fft2(ga))).real
    c = np.fft.fftshift(c / (np.sqrt((ga ** 2).sum() * (gb ** 2).sum()) + 1e-12))
    n = c.shape[0]
    h = n // 2
    r = min(h - 2, int(rmax_um * 1e-6 / px))
    sub = c[h - r:h + r + 1, h - r:h + r + 1]
    i, j = np.unravel_index(np.argmax(sub), sub.shape)
    i, j = i + h - r, j + h - r

    def para(l, q, rr):
        den = l - 2 * q + rr
        return 0.0 if den == 0 else float(np.clip(0.5 * (l - rr) / den, -1, 1))

    di = i - h + para(c[i - 1, j], c[i, j], c[i + 1, j])
    dj = j - h + para(c[i, j - 1], c[i, j], c[i, j + 1])
    return np.array([dj, di]) * px * 1e6, float(c[i, j])


def run(microscope, **params):
    m = microscope
    t0 = time.time()
    st = m.specimen.stage
    tem = m.optics.focusing.tem
    p0 = st.position
    a0 = p0.a if p0.a is not None else 0.0
    mag0 = m.optics.magnification.value
    df0 = tem.defocus
    int0 = m.optics.intensity
    half = np.deg2rad(0.5)
    guess = np.array([-0.994, 0.107])  # only used to choose the second Z
    z_final = None
    slope = None

    def grab(size, exp):
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
        return (np.asarray(im.data, dtype=float),
                im.metadata.binary_result.pixel_size.x)

    def measure(dz, size, exp):
        st.absolute_move(StagePosition(z=p0.z + dz * 1e-6, a=-half))
        p1 = st.position
        a, px = grab(size, exp)
        st.absolute_move(StagePosition(a=half))
        p2 = st.position
        b, _ = grab(size, exp)
        s, q = _shift(a, b, px)
        sn = np.sin(p2.a) - np.sin(p1.a)
        if abs(sn) < 0.005:
            print("tilt did not move, sin diff %.5f" % sn)
            return None
        z = (p2.z - p0.z) * 1e6
        u = s / sn
        print("z %.3f u %.3f %.3f ncc %.2f da %.3f deg t %.1f"
              % (z, u[0], u[1], q, np.rad2deg(p2.a - p1.a), time.time() - t0))
        return None if q < 0.2 else (z, u)

    try:
        try:
            if "retract" not in str(m.detectors.screen.position).lower():
                m.detectors.screen.retract()
        except Exception as e:
            print("screen", repr(e)[:80])

        m.optics.magnification.value = min(
            m.optics.magnification.available_values,
            key=lambda v: abs(float(v.nominal) - 21500))
        tem.defocus = -30e-6

        # flat illumination: normally the first value is accepted
        best = None
        for val in (0.40, 0.36, 0.60, 0.32):
            m.optics.intensity = val
            d, px = grab(512, 0.2)
            lo = ndi.gaussian_filter(d, 150e-9 / px)
            lit = float((lo > 0.2 * np.percentile(lo, 99)).mean())
            cv = float(lo.std() / (lo.mean() + 1e-9))
            print("I %.2f mean %.0f lit %.2f cv %.3f" % (val, d.mean(), lit, cv))
            if d.mean() > 300 and (best is None or cv < best[0]):
                best = (cv, val)
            if d.mean() > 300 and lit > 0.95 and cv < 0.3:
                break
        if best is not None:
            m.optics.intensity = best[1]

        hops = [(0, 0), (1.5, 0), (0, 1.5), (-1.5, 0), (0, -1.5),
                (2.5, 2.5), (-2.5, 2.5), (-2.5, -2.5), (2.5, -2.5)]
        for k, (hx, hy) in enumerate(hops):
            size, exp = (512, 0.2) if k < 3 else (1024, 0.5)
            if k:
                print("area", k, hx, hy, size)
                st.absolute_move(StagePosition(x=p0.x + hx * 1e-6,
                                               y=p0.y + hy * 1e-6))
            pts = []
            z = 0.0
            for _ in range(4):
                r = measure(z, size, exp)
                if r is None:
                    break
                pts.append(r)
                if len(pts) == 1:
                    u = r[1]
                    e = float(np.hypot(*u)) * (1.0 if u @ guess >= 0 else -1.0)
                    if abs(e) > 22:
                        break
                    z = r[0] - (e if abs(e) > 3 else 4.0)
                    continue
                zz = np.array([p[0] for p in pts])
                uu = np.array([p[1] for p in pts])
                M = np.c_[zz, np.ones(len(zz))]
                g, o = np.linalg.lstsq(M, uu, rcond=None)[0]
                gn = float(np.hypot(*g))
                ze = float(-(g @ o) / (g @ g + 1e-12))
                off = float(np.hypot(*(o + g * ze)))
                rms = float(np.sqrt(((uu - M @ np.array([g, o])) ** 2).mean()))
                print("fit |g| %.3f ze %.3f off %.3f rms %.3f" % (gn, ze, off, rms))
                if not (0.85 < gn < 1.15 and off < 0.4 and rms < 0.2
                        and abs(ze) < 22):
                    break
                if np.min(np.abs(zz - ze)) < 1.0:
                    z_final, slope = ze, gn
                    break
                z = ze
            if z_final is not None:
                break
    finally:
        zt = p0.z + (z_final if z_final is not None else 0.0) * 1e-6
        target = dict(x=p0.x, y=p0.y, z=zt, a=a0)
        st.absolute_move(StagePosition(**target))
        if abs(st.position.z - zt) > 0.1e-6:
            st.absolute_move(StagePosition(**target))
        m.optics.magnification.value = mag0
        m.optics.intensity = int0
        tem.defocus = df0

    p = st.position
    print("final dz %.3f um a %.4f deg df %s ok %s total %.1f s"
          % ((p.z - p0.z) * 1e6, np.rad2deg(p.a), tem.defocus,
             z_final is not None, time.time() - t0))
    return {"success": z_final is not None, "z_m": float(p.z),
            "dz_um": float((p.z - p0.z) * 1e6), "slope": slope}
