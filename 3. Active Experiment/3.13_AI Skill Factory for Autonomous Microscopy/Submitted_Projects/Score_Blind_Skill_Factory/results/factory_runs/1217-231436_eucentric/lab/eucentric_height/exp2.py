import math, time, json
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sk = bench()
OUT = "results/factory_runs/1217-231436_eucentric/lab/eucentric_height/"


def grab(m, n=512, t=0.2):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return im.data.astype(float), im.metadata.binary_result.pixel_size.x


def xshift(a, b):
    """shift (dy,dx) px such that b(r) ~ a(r - d). windowed normalised cross-correlation, parabolic subpixel."""
    def prep(x):
        x = x - x.mean()
        w = np.hanning(x.shape[0])[:, None] * np.hanning(x.shape[1])[None, :]
        return x * w
    A, B = np.fft.fft2(prep(a)), np.fft.fft2(prep(b))
    c = np.fft.ifft2(np.conj(A) * B).real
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
    peak = c[k] / (np.sqrt((prep(a) ** 2).sum() * (prep(b) ** 2).sum()) + 1e-12)
    return np.array(out), peak


def set_mag(m, nominal):
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: abs(v.nominal - nominal))


ALPHA = 3.0
with twin(slot=13) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "eucentric_height", 7)
    err0 = sk.metrics(m)["eucentricZ_um"]
    print("err0", err0)
    for mag in (8300, 14000, 28500, 59000):
        set_mag(m, mag)
        print("MAG", m.optics.magnification.value.nominal, m.optics.magnification.value.objective_lens_mode if hasattr(m.optics.magnification.value, 'objective_lens_mode') else '')
        for z_um in (0.0, 30.0):
            m.specimen.stage.absolute_move(StagePosition(z=z_um * 1e-6))
            err = sk.metrics(m)["eucentricZ_um"]
            ims = {}
            for a in (-ALPHA, ALPHA):
                m.specimen.stage.absolute_move(StagePosition(a=math.radians(a)))
                ims[a], px = grab(m)
            m.specimen.stage.absolute_move(StagePosition(a=0.0))
            sh, pk = xshift(ims[-ALPHA], ims[ALPHA])
            print("  z=%5.1f err=%7.3f px=%.3g nm  shift px %s  um %s  peak %.3f  expected dy(um) %.3f"
                  % (z_um, err, px * 1e9, np.round(sh, 2), np.round(sh * px * 1e6, 4), pk, 2 * err * math.sin(math.radians(ALPHA))))
            if z_um == 0.0:
                fig, ax = plt.subplots(1, 2, figsize=(8, 4))
                ax[0].imshow(ims[-ALPHA], cmap="gray"); ax[1].imshow(ims[ALPHA], cmap="gray")
                fig.savefig(OUT + "e2_mag%d.png" % mag, dpi=70)
                plt.close(fig)
