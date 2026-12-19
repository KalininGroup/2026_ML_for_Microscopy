"""Timing breakdown + residual after linear extrapolation only (4 images) for several seeds."""
import sys, time
import numpy as np
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation
from autoscript_tem_microscope_client.enumerations import CameraType

sk = bench()
TILT = 0.008
T = {"set_tilt": 0.0, "acq": 0.0, "filt": 0.0, "pcc": 0.0, "set_def": 0.0}


def grab(m, sign):
    t = time.time(); m.optics.deflectors.beam_tilt = (sign * TILT, 0.0); T["set_tilt"] += time.time() - t
    t = time.time(); im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1).data.astype(float); T["acq"] += time.time() - t
    t = time.time()
    im = ndi.gaussian_filter(im, 1.0) - ndi.gaussian_filter(im, 8)
    w = np.hanning(im.shape[0]); im = im * np.outer(w, w)
    T["filt"] += time.time() - t
    return im


def pair(m, f, z, first=1):
    t = time.time(); f.defocus = float(z); T["set_def"] += time.time() - t
    a = grab(m, first); b = grab(m, -first)
    plus, minus = (a, b) if first > 0 else (b, a)
    t = time.time()
    s, _, _ = phase_cross_correlation(plus, minus, upsample_factor=20, normalization=None)
    T["pcc"] += time.time() - t
    return np.asarray(s, float)


with twin(slot=11) as port:
    m = sk.connect(port)
    f = m.optics.focusing.tem
    for seed in (5, 41, 77, 123, 200):
        params, truth = sk.prepare(m, "tem_autofocus", seed)
        for kk in T: T[kk] = 0.0
        z_a = float(f.defocus)
        d0 = sk.metrics(m)["defocus_nm"]
        t0 = time.time()
        s_a = pair(m, f, z_a, 1)
        s_b = pair(m, f, z_a + 1e-6, -1)
        k = (s_b - s_a) / 1e-6
        kk_ = float(k @ k)
        z1 = z_a - float(s_a @ k) / kk_
        t1 = time.time() - t0
        m.optics.deflectors.beam_tilt = (0.0, 0.0)
        f.defocus = float(z1)
        d1 = sk.metrics(m)["defocus_nm"]
        # second step from z1 (tilt state starts at 0)
        s_c = pair(m, f, z1, 1)
        k2 = (s_c - s_b) / (z1 - (z_a + 1e-6)) if abs(z1 - z_a - 1e-6) > 30e-9 else k
        # secant using the nearest earlier pair
        zn, sn = min([(z_a, s_a), (z_a + 1e-6, s_b)], key=lambda p: abs(p[0] - z1))
        k2 = (sn - s_c) / (zn - z1)
        z2 = z1 - float(s_c @ k2) / float(k2 @ k2)
        z2_lin = z1 - float(s_c @ k) / kk_
        t2 = time.time() - t0
        m.optics.deflectors.beam_tilt = (0.0, 0.0)
        f.defocus = float(z2)
        d2 = sk.metrics(m)["defocus_nm"]
        f.defocus = float(z2_lin)
        d2l = sk.metrics(m)["defocus_nm"]
        print("seed %d start %.0f | k(px/um)=%s |k|=%.2f | s_a=%s s_b=%s | after 4 img (lin): %.1f nm  t=%.2fs | s_c=%s (%.1f px) | after 6 img (secant) %.1f / (lin slope) %.1f nm t=%.2fs"
              % (seed, d0, np.round(k * 1e-6, 2), np.linalg.norm(k) * 1e-6, np.round(s_a, 1), np.round(s_b, 1), d1, t1,
                 np.round(s_c, 2), np.linalg.norm(s_c), d2, d2l, t2), flush=True)
        print("   timing", {a: round(b, 2) for a, b in T.items()}, flush=True)
        print("   true-vs-set offset after z1: setting nm vs true", (z1 * 1e9), d1, flush=True)
