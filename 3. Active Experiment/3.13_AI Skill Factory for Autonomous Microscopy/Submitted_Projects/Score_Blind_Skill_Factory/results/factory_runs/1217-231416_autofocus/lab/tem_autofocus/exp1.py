import sys, time, json
import numpy as np
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from skimage.registration import phase_cross_correlation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "<repo>/results/factory_runs/1217-231416_autofocus/lab/tem_autofocus/"
sk = bench()


def acq(m, size, t):
    t0 = time.time()
    d = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, t).data.astype(float)
    return d, time.time() - t0


out = {}
with twin(slot=11) as port:
    m = sk.connect(port)
    f = m.optics.focusing.tem
    for seed in (7, 20):
        params, truth = sk.prepare(m, "tem_autofocus", seed)
        z0 = f.defocus
        d0 = sk.metrics(m)["defocus_nm"]
        print("seed", seed, "start setting nm", z0 * 1e9, "true", d0, flush=True)
        rows = []
        imgs = {}
        for dz in np.linspace(-3.5e-6, 3.5e-6, 15):
            f.defocus = float(z0 + dz)
            tr = sk.metrics(m)["defocus_nm"]
            im, t1 = acq(m, 512, 0.2)
            im2, t2 = acq(m, 256, 0.05)
            c1 = im[64:-64, 64:-64].std() / im[64:-64, 64:-64].mean()
            c2 = im2[32:-32, 32:-32].std() / im2[32:-32, 32:-32].mean()
            rows.append((tr, c1, c2, t1, t2, im.mean(), im2.mean()))
            imgs[round(dz * 1e6, 2)] = im
            print("true %.0f c512 %.5f c256 %.5f t %.2f %.2f mean %.1f %.1f shape %s" % (tr, c1, c2, t1, t2, im.mean(), im2.mean(), im.shape), flush=True)
        out[seed] = rows
        # save few images
        fig, ax = plt.subplots(2, 4, figsize=(16, 8))
        for a, k in zip(ax.ravel(), sorted(imgs)[::2]):
            a.imshow(imgs[k], cmap="gray"); a.set_title("dz %.2f um" % k); a.axis("off")
        fig.savefig(LAB + "sweep_seed%d.png" % seed, dpi=60)
        plt.close(fig)
        # find the in-focus setting by min of c1 and test beam tilt shifts
        rows_a = np.array(rows)
        zbest = z0 + np.linspace(-3.5e-6, 3.5e-6, 15)[int(np.argmin(rows_a[:, 1]))]
        # beam tilt test at a few defocus values
        for tilt in (0.05, 0.2):
            for dz in (-2e-6, -1e-6, 0.0, 1e-6, 2e-6):
                f.defocus = float(z0 + dz)
                tr = sk.metrics(m)["defocus_nm"]
                m.optics.deflectors.beam_tilt = (tilt, 0.0)
                a, _ = acq(m, 512, 0.2)
                m.optics.deflectors.beam_tilt = (-tilt, 0.0)
                b, _ = acq(m, 512, 0.2)
                m.optics.deflectors.beam_tilt = (0.0, tilt)
                c, _ = acq(m, 512, 0.2)
                m.optics.deflectors.beam_tilt = (0.0, -tilt)
                d, _ = acq(m, 512, 0.2)
                m.optics.deflectors.beam_tilt = (0.0, 0.0)
                sx, _, _ = phase_cross_correlation(b, a, upsample_factor=20, normalization=None)
                sy, _, _ = phase_cross_correlation(d, c, upsample_factor=20, normalization=None)
                print("tilt", tilt, "true %.0f" % tr, "shift(x-tilt) row,col", sx, "shift(y-tilt)", sy, flush=True)
        f.defocus = float(z0)
    json.dump({str(k): v for k, v in out.items()}, open(LAB + "exp1.json", "w"))
