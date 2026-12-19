import sys, time, json, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from skimage.registration import phase_cross_correlation
from scipy import ndimage as ndi
OUT = "results/factory_runs/1217-223050_smoke/lab/tem_autofocus/"
sk = bench()
TH = 0.01

def snap(m, n=512, exp=0.2):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exp)
    return im.data.astype(float), im.metadata.binary_result.pixel_size.x

with twin(slot=11) as port:
    m = sk.connect(port)
    d = m.optics.deflectors
    params, truth = sk.prepare(m, "tem_autofocus", 5)
    D = sk.metrics(m)["defocus_nm"]
    print("D", D, "mtruth keys", list(json.loads(sk._cfg(m).get_value("twin.mtruth")).keys()))
    rows = []
    rng = np.random.default_rng(0)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    snaps = []
    for k in range(40):
        x, y = rng.uniform(-6e-6, 6e-6, 2)
        m.specimen.stage.absolute_move(StagePosition(x=x, y=y, a=0.0, b=0.0))
        d.beam_tilt = (0.0, 0.0)
        a0, px = snap(m)
        d.beam_tilt = (-TH, 0.0); a, px = snap(m)
        d.beam_tilt = (TH, 0.0); b, px = snap(m)
        d.beam_tilt = (0.0, 0.0)
        sh, err, _ = phase_cross_correlation(a, b, upsample_factor=20)
        est = np.hypot(*sh) * np.sign(sh[0]) * px / (2 * TH) * 1e9
        hp = a0 - ndi.gaussian_filter(a0, 8)
        print("k%2d pos(%.1f,%.1f)um  cv=%.3f hpstd/mean=%.4f est=%8.1f (D=%.0f) mean=%.1f" % (k, x * 1e6, y * 1e6, a0.std() / a0.mean(), hp.std() / a0.mean(), est, D, a0.mean()))
        snaps.append((a0, x, y))
    # save a montage for the lowest-contrast and highest-contrast few
    order = np.argsort([s[0].std() / s[0].mean() for s in snaps])
    fig, ax = plt.subplots(2, 4, figsize=(14, 7))
    for j, i in enumerate(list(order[:4]) + list(order[-4:])):
        a0, x, y = snaps[i]
        ax.flat[j].imshow(a0, cmap="gray"); ax.flat[j].set_title("(%.1f,%.1f) cv=%.3f" % (x * 1e6, y * 1e6, a0.std() / a0.mean()))
    fig.savefig(OUT + "exp5_montage.png", dpi=55)
