import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType


def grab(m, n=512, t=0.2):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return im.data.astype(float), im.metadata.binary_result.pixel_size.x


def xshift(a, b):
    """shift (dy,dx) px with b(r) ~ a(r - d). windowed cross-correlation, parabolic subpixel."""
    def prep(x):
        x = x - x.mean()
        w = np.hanning(x.shape[0])[:, None] * np.hanning(x.shape[1])[None, :]
        return x * w
    pa, pb = prep(a), prep(b)
    c = np.fft.ifft2(np.conj(np.fft.fft2(pa)) * np.fft.fft2(pb)).real
    k = np.unravel_index(np.argmax(c), c.shape)
    out = []
    for ax in (0, 1):
        n = c.shape[ax]
        i = k[ax]
        idx = [k[0], k[1]]
        idx[ax] = (i - 1) % n
        y0 = c[tuple(idx)]
        idx[ax] = (i + 1) % n
        y2 = c[tuple(idx)]
        y1 = c[k]
        den = y0 - 2 * y1 + y2
        d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        v = i + d
        if v > n / 2:
            v -= n
        out.append(v)
    peak = c[k] / (np.sqrt((pa ** 2).sum() * (pb ** 2).sum()) + 1e-12)
    return np.array(out), peak


def set_mag(m, nominal):
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: abs(v.nominal - nominal))
