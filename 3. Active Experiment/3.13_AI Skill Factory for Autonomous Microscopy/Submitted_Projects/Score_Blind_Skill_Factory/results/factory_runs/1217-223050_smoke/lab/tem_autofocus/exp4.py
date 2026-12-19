import sys, time, json, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from skimage.registration import phase_cross_correlation
OUT = "results/factory_runs/1217-223050_smoke/lab/tem_autofocus/"
sk = bench()
TH = float(sys.argv[1])
lo, hi = int(sys.argv[2]), int(sys.argv[3])

def snap(m, n=512, exp=0.2):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exp)
    return im.data.astype(float), im.metadata.binary_result.pixel_size.x

def ncc(a, b, sh):
    # normalised correlation of overlap after integer shift (sh: shift to apply to b to match a)
    r, c = int(round(sh[0])), int(round(sh[1]))
    H, W = a.shape
    a2 = a[max(r, 0):H + min(r, 0), max(c, 0):W + min(c, 0)]
    b2 = b[max(-r, 0):H + min(-r, 0), max(-c, 0):W + min(-c, 0)]
    if a2.size < 400: return 0.0
    a2 = a2 - a2.mean(); b2 = b2 - b2.mean()
    return float((a2 * b2).sum() / (np.sqrt((a2 ** 2).sum() * (b2 ** 2).sum()) + 1e-12))

with twin(slot=11) as port:
    m = sk.connect(port)
    d = m.optics.deflectors
    im0, px = snap(m)
    print("shape small:", m.acquisition.acquire_camera_image(CameraType.BM_CETA, 128, 0.05).data.shape)
    for seed in range(lo, hi):
        params, truth = sk.prepare(m, "tem_autofocus", seed)
        D = sk.metrics(m)["defocus_nm"]
        d.beam_tilt = (-TH, 0.0); a, px = snap(m)
        d.beam_tilt = (TH, 0.0); b, px = snap(m)
        d.beam_tilt = (0.0, 0.0)
        sh, err, _ = phase_cross_correlation(a, b, upsample_factor=20)
        est = sh[0] * px / (2 * TH) * 1e9 * 1.0
        # est is shift(row) -> row component; use vector norm with sign of row
        vec = np.hypot(sh[0], sh[1]) * np.sign(sh[0]) * px / (2 * TH) * 1e9
        print("seed %3d D=%8.1f est=%8.1f vec=%8.1f  ratio=%.4f  ncc=%.2f  cv=%.3f sh=(%.1f,%.1f)" % (seed, D, est, vec, vec / D, ncc(a, b, sh), a.std() / a.mean(), sh[0], sh[1]))
