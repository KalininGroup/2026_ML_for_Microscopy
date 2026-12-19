import sys, time, json, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from skimage.registration import phase_cross_correlation
OUT = "results/factory_runs/1217-223050_smoke/lab/tem_autofocus/"
sk = bench()
TH = 0.02

def snap(m, n, exp):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exp)
    return im.data.astype(float), im.metadata.binary_result.pixel_size.x

def pair(m, n, exp, th=TH):
    d = m.optics.deflectors
    d.beam_tilt = (-th, 0.0); a, px = snap(m, n, exp)
    d.beam_tilt = (th, 0.0); b, px = snap(m, n, exp)
    d.beam_tilt = (0.0, 0.0)
    return a, b, px

def meas(a, b):
    sh, err, _ = phase_cross_correlation(a, b, upsample_factor=20)
    return sh, err

seeds = [int(s) for s in sys.argv[1:]] or list(range(1, 21))
with twin(slot=11) as port:
    m = sk.connect(port)
    f = m.optics.focusing.tem
    for seed in seeds:
        params, truth = sk.prepare(m, "tem_autofocus", seed)
        D = sk.metrics(m)["defocus_nm"]
        res = []
        for n, exp in ((512, 0.2), (256, 0.1), (256, 0.05), (128, 0.05)):
            t0 = time.time()
            a, b, px = pair(m, n, exp)
            t = time.time() - t0
            sh, err = meas(a, b)
            # physics estimate: shift = dz * 2*theta -> dz = shift*px/(2*theta)
            est = sh[0] * px / (2 * TH)
            res.append("n%d e%.2f: sh=(%.1f,%.1f) est=%.0f err=%.2f t=%.2f px=%.3f cv=%.3f" % (n, exp, sh[0], sh[1], est * 1e0 * 1e9 if abs(est) < 1e-3 else est, err, t, px * 1e9, a.std() / a.mean()))
        print("seed %d D=%.0f" % (seed, D))
        for r in res:
            print("    ", r)
        if seed in seeds[:4]:
            import matplotlib; matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            a, b, px = pair(m, 512, 0.2)
            fig, ax = plt.subplots(1, 2, figsize=(9, 4.5))
            ax[0].imshow(a, cmap="gray"); ax[1].imshow(b, cmap="gray")
            fig.savefig(OUT + "exp3_seed%d.png" % seed, dpi=60); plt.close(fig)
