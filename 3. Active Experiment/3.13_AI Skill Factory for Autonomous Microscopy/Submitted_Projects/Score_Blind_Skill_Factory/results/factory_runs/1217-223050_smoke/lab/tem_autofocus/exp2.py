import time, json, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from skimage.registration import phase_cross_correlation
OUT = "results/factory_runs/1217-223050_smoke/lab/tem_autofocus/"
sk = bench()
N, EXP = 512, 0.2
TH = 0.02

def snap(m, n=N, exp=EXP):
    return m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exp).data.astype(float)

def shift(ref, a, up=20):
    sh, err, _ = phase_cross_correlation(ref, a, upsample_factor=up, normalization=None)
    return sh

with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "tem_autofocus", 11)
    f = m.optics.focusing.tem
    d = m.optics.deflectors
    mt = sk.metrics(m)["defocus_nm"]
    off = f.defocus * 1e9 - mt
    print("offset nm", off)
    rows = []
    for D in (-3000, -2000, -1000, -500, -200, -100, 0, 100, 200, 500, 1000, 2000, 3000):
        f.defocus = (D + off) * 1e-9
        true = sk.metrics(m)["defocus_nm"]
        d.beam_tilt = (0.0, 0.0)
        i0 = snap(m)
        d.beam_tilt = (TH, 0.0)
        ip = snap(m)
        d.beam_tilt = (-TH, 0.0)
        im_ = snap(m)
        d.beam_tilt = (0.0, TH)
        iy = snap(m)
        d.beam_tilt = (0.0, 0.0)
        sp = shift(i0, ip); sm = shift(i0, im_); sy = shift(i0, iy); spm = shift(im_, ip)
        print("D %7.1f true %8.1f  s+ %s  s- %s  sy %s  s+-s- %s  std/mean %.3f" % (D, true, np.round(sp, 2), np.round(sm, 2), np.round(sy, 2), np.round(spm, 2), i0.std() / i0.mean()))
        rows.append((true, *sp, *sm, *sy, *spm))
        if D in (-1000, 0, 1000):
            import matplotlib; matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 3, figsize=(12, 4))
            for a_, im, t in zip(ax, (i0, ip, im_), ("0", "+", "-")):
                a_.imshow(im, cmap="gray"); a_.set_title("D=%d tilt %s" % (D, t))
            fig.savefig(OUT + "exp2_D%d.png" % D, dpi=70)
            plt.close(fig)
    np.save(OUT + "exp2_rows.npy", np.array(rows))
