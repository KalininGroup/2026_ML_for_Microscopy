"""Exp 2: 20 kx centre tile + 11 kx 2048 px image: timing, flooding, link by rotation search, truth check."""
import json
import sys
import time
import importlib.util
import numpy as np
from scipy import ndimage as ndi
from PIL import Image

sys.path.insert(0, "<repo>")
from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk1", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop2/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def save(a, name):
    lo, hi = np.percentile(a, 0.5), np.percentile(a, 99.5)
    b = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    Image.fromarray((255 * b).astype(np.uint8)).save(LAB + name)


def band(x, s_hi, s_lo):
    x = x - ndi.gaussian_filter(x, s_lo)
    return ndi.gaussian_filter(x, s_hi)


sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 283
T0 = time.time()
with twin(slot=31) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print("params", params)
    cfg = m.service.autoscript.server.configuration
    mags = list(m.optics.magnification.available_values)
    mg20 = [v for v in mags if v.nominal == 20000][0]
    mg11 = [v for v in mags if v.nominal == 11000][0]
    print(mg20); print(mg11)
    o = m.optics
    f = o.focusing.tem
    I0 = float(o.intensity)
    d0 = float(f.defocus)
    I20, u = S._flood(m, I0, [])
    f.defocus = d0 - 2500e-9
    t = time.time()
    a20, px20 = S._grab(m, 1024, 1.5)
    print("20kx tile %.1fs px %.3f" % (time.time() - t, px20))
    c20 = json.loads(cfg.get_value("twin.mtruth"))["last"]["centre_nm"]
    save(a20, "e2_20k.png")
    m.optics.magnification.value = mg11
    # lowest intensity that floods at 11 kx
    I11 = None
    for k in range(0, 8):
        I = I20 + 0.025 * k
        o.intensity = float(I)
        u, med = S._uniformity(S._grab(m, 128, 0.05)[0])
        print("11kx I %.3f uniformity %.2f median %.0f" % (I, u, med))
        if u >= 0.85:
            I11 = I
            break
    for texp in (3.0, 8.0):
        t = time.time()
        a11, px11 = S._grab(m, 2048, texp)
        print("11kx 2048 px %.3f t=%.1f s wall %.1f s median %.0f" % (px11, texp, time.time() - t, np.median(a11)))
        save(a11, "e2_11k_%ds.png" % int(texp))
    tr = json.loads(cfg.get_value("twin.mtruth"))["last"]
    c11 = tr["centre_nm"]
    print("truth: c20", c20, "c11", c11, "|diff| nm", float(np.hypot(c11[0] - c20[0], c11[1] - c20[1])), "field11", tr["field_nm"], "lod", tr["lod"])
    # ---- link: where is the 20 kx tile in the 11 kx image, and at which rotation?
    t = time.time()
    z = px20 / px11
    g20 = S._prep(a20)
    g11 = S._prep(a11)
    ds = 4                       # work at 1/4 resolution of the 11 kx image
    A = ndi.zoom(g11, 1.0 / ds, order=1)
    A = band(A, 1.0, 8.0)
    Tz = ndi.zoom(g20, z / ds, order=1)
    print("template", Tz.shape, "image", A.shape)
    n = A.shape[0]
    win = np.hanning(n)[:, None] * np.hanning(n)[None, :]
    FA = np.fft.fft2((A - A.mean()) * win)
    best = []
    for ang in np.arange(-180, 180, 1.5):
        R = ndi.rotate(Tz, ang, reshape=False, order=1, mode="constant", cval=0.0)
        R = band(R, 1.0, 8.0)
        P = np.zeros_like(A)
        h, w = R.shape
        P[:h, :w] = (R - R.mean()) * (np.hanning(h)[:, None] * np.hanning(w)[None, :])
        cps = np.fft.fft2(P) * np.conj(FA)
        cps /= np.abs(cps) + 1e-12
        c = np.real(np.fft.ifft2(cps))
        i = int(np.argmax(c))
        best.append((float(c.flat[i]), float(ang), i))
    best.sort(reverse=True)
    print("rotation search %.1f s" % (time.time() - t))
    for b in best[:5]:
        print("peak %.4f angle %.1f" % (b[0], b[1]))
    print("median peak", np.median([b[0] for b in best]))
    m.optics.magnification.value = mg20
    o.intensity = I0
    f.defocus = d0
    print("total", time.time() - T0)
