"""Eucentric height from the image walk under a small alpha tilt (vendor AutoScript only).

Tilting by ±da/2 moves the image by (Z - Z_euc)·sin(da) along one image direction u. Two frames at -da/2 and +da/2,
registered by phase correlation, give the walk. The walk at two heights fixes the line walk(Z), whose zero is the
eucentric height; a few refits converge. The objective is defocused by -30 µm while measuring: at Gaussian focus a
thin support shows almost no contrast and the registration fails. Focus is restored at the end."""
import math
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "Set stage Z to the eucentric height: image walk for a ±0.5° alpha tilt measured at two or "
                        "more heights (phase correlation, -30 µm defocus for contrast), linear fit to zero walk.",
         "parameters": {"mag": 21500, "da_deg": 1.0, "tol_um": 0.15}}


def _set_mag(m, nominal):
    vals = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(vals, key=lambda v: abs(math.log(v.nominal / nominal)))


def _shot(m, n=1024, t=0.5):
    scr = m.detectors.screen
    if str(scr.position) == "Inserted":
        scr.retract()
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return img.data.astype(float), img.metadata.binary_result.pixel_size.x


def _shift(a, b):
    """Shift of b relative to a in pixels (dy, dx), sub-pixel, and the correlation peak height."""
    def prep(x):
        # flat-field: divide out the illumination disc (it does not move with the specimen and would otherwise win
        # the correlation), keep only the well-lit area, then band-pass
        sm = ndi.gaussian_filter(x, 40)
        lit = sm > 0.3 * sm.max()
        y = np.where(lit, x / np.maximum(sm, 1e-9) - 1.0, 0.0)
        y = ndi.gaussian_filter(y, 1.0) - ndi.gaussian_filter(y, 15)
        y = np.where(ndi.binary_erosion(lit, iterations=20), y, 0.0)
        w = np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
        return (y - y[lit].mean() if lit.any() else y) * w
    A, B = np.fft.fft2(prep(a)), np.fft.fft2(prep(b))
    R = A * np.conj(B)
    c = np.fft.fftshift(np.fft.ifft2(R / (np.abs(R) + 1e-9)).real)
    c = ndi.gaussian_filter(c, 1.0)
    i, j = np.unravel_index(c.argmax(), c.shape)

    def par(v):
        d = v[0] - 2 * v[1] + v[2]
        return 0.0 if d == 0 else 0.5 * (v[0] - v[2]) / d
    di = par(c[i - 1:i + 2, j]) if 0 < i < c.shape[0] - 1 else 0.0
    dj = par(c[i, j - 1:j + 2]) if 0 < j < c.shape[1] - 1 else 0.0
    return -np.array([i + di - c.shape[0] // 2, j + dj - c.shape[1] // 2]), float(c.max())


def _walk(m, da_deg):
    st = m.specimen.stage
    a0 = st.position.a
    st.absolute_move(StagePosition(a=a0 - math.radians(da_deg / 2)))
    im0, px = _shot(m)
    st.absolute_move(StagePosition(a=a0 + math.radians(da_deg / 2)))
    im1, _ = _shot(m)
    st.absolute_move(StagePosition(a=a0))
    s, q = _shift(im0, im1)
    return s * px, q                                   # metres


def _illuminate(m, n=256):
    """Spread the beam until the whole field is evenly lit (a converged or misaligned beam lights only a patch, and
    the fixed patch edge would dominate the registration). Returns the intensity set, or None if left unchanged."""
    i0 = float(m.optics.intensity)

    def score():
        im, _ = _shot(m, n, 0.1)
        sm = ndi.gaussian_filter(im, n / 32)
        lit = sm > 0.5 * np.percentile(sm, 99)
        flat = float(np.std(sm[lit]) / max(np.mean(sm[lit]), 1e-9)) if lit.any() else 9.0
        return float(lit.mean()), flat, float(im.mean())
    frac, flat, _ = score()
    if frac > 0.97 and flat < 0.25:
        return None
    for d in (0.2, -0.2, 0.25, -0.25, 0.15, -0.15, 0.3, -0.3, 0.4, -0.4):
        i = i0 + d
        if not 0.0 <= i <= 1.0:
            continue
        m.optics.intensity = i
        frac, flat, mean = score()
        if frac > 0.97 and flat < 0.25 and mean > 50:
            return i
    m.optics.intensity = i0
    return None


def run(m, mags=(11500, 21500), da_deg=1.0, tol_um=0.15, max_iter=6, defocus_um=30.0):
    st = m.specimen.stage
    f = m.optics.focusing.tem
    df_keep, i_keep = f.defocus, float(m.optics.intensity)
    sin_da = math.sin(math.radians(da_deg))

    def measure():
        """Walk (m, 2-vector) at -30 and +30 µm objective defocus; keep the sharper correlation. One sign of
        defocus can cancel the height error and leave no contrast, the other cannot."""
        best = None
        for d in (-defocus_um, defocus_um):
            f.defocus = df_keep + d * 1e-6
            w, q = _walk(m, da_deg)
            if best is None or q > best[1]:
                best = (w, q)
        return best

    _set_mag(m, mags[0])
    spread = _illuminate(m)
    zs, ws, qs, mag_used = [], [], [], []
    z = st.position.z
    w, q = measure()
    zs.append(z); ws.append(w); qs.append(q); mag_used.append(mags[0])
    u = w / (np.linalg.norm(w) + 1e-15)
    sign = None                                       # sign of d(walk·u)/dZ, found from the second height
    ze = z
    for it in range(max_iter):
        s_now = float(ws[-1] @ u)
        if sign is None:
            step = abs(s_now) / sin_da
            if step < 0.05e-6:
                break
            z_next = zs[-1] + step                    # try one direction; the response tells the sign
        else:
            pts = [(zz, float(ww @ u)) for zz, ww in zip(zs, ws)][-3:]
            k = sign * sin_da
            if len(pts) >= 2:
                kf = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)[0]
                if 0.6 * sin_da < sign * kf < 1.5 * sin_da:
                    k = kf
            z_next = zs[-1] - s_now / k
        st.absolute_move(StagePosition(z=float(z_next)))
        if it >= 1 and len(mags) > 1 and mag_used[-1] != mags[-1] and abs(s_now) / sin_da < 3e-6:
            _set_mag(m, mags[-1])                     # close in: finer pixels for the last steps
            _illuminate(m)
        w, q = measure()
        zs.append(z_next); ws.append(w); qs.append(q); mag_used.append(mags[-1] if mag_used[-1] == mags[-1] else
                                                                       (mags[-1] if abs(float(w @ u)) / sin_da < 3e-6 and False else mag_used[-1]))
        if sign is None:
            s0, s1 = float(ws[-2] @ u), float(ws[-1] @ u)
            sign = 1.0 if s1 > s0 else -1.0
        ze = z_next
        resid = abs(float(w @ u)) / sin_da
        if resid < tol_um * 1e-6 and mag_used[-1] == mags[-1]:
            break
        if resid < tol_um * 1e-6 and len(mags) > 1 and mag_used[-1] != mags[-1]:
            _set_mag(m, mags[-1]); _illuminate(m)
            w, q = measure()
            zs.append(z_next); ws.append(w); qs.append(q); mag_used.append(mags[-1])
            if abs(float(w @ u)) / sin_da < tol_um * 1e-6:
                break
    # finish at the height whose measured walk is smallest
    best = int(np.argmin([abs(float(w @ u)) for w in ws]))
    ze = zs[best]
    st.absolute_move(StagePosition(z=float(ze)))
    f.defocus = df_keep
    m.optics.intensity = i_keep
    return {"spread_intensity": spread, "z_m": float(ze), "heights_um": [z * 1e6 for z in zs],
            "walks_nm": [float(w @ u) * 1e9 for w in ws], "q": qs, "mags": mag_used}
