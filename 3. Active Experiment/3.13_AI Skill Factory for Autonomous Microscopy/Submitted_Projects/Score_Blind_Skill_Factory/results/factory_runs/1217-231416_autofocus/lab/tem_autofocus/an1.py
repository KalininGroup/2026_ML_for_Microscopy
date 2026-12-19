import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

LAB = "<repo>/results/factory_runs/1217-231416_autofocus/lab/tem_autofocus/"


def prep(im, lo=1.0, hi=8.0):
    im = ndi.gaussian_filter(im.astype(float), lo) - ndi.gaussian_filter(im.astype(float), hi)
    w = np.hanning(im.shape[0])
    return im * np.outer(w, w)


for name in ("s3", "s6", "s10", "s4", "hole"):
    d = np.load(LAB + "scan_%s.npz" % name)
    print("==", name)
    S = []
    for i, (p, m, t) in enumerate(zip(d["plus"], d["minus"], d["true"])):
        s, err, _ = phase_cross_correlation(prep(p), prep(m), upsample_factor=20, normalization=None)
        S.append(s)
        print("  true %7.0f  s=(%7.2f,%7.2f) |s|=%6.2f  err=%.3f  std_plus=%.1f" % (t, s[0], s[1], np.linalg.norm(s), err, p.std()))
    S = np.array(S)
    # linear fit of row component vs true
    A = np.vstack([d["true"], np.ones_like(d["true"])]).T
    coef, *_ = np.linalg.lstsq(A, S[:, 0], rcond=None)
    print("  row fit slope %.4f px/nm intercept %.2f px  -> zero at %.1f nm; resid(px) %s" % (coef[0], coef[1], -coef[1] / coef[0], np.round(S[:, 0] - A @ coef, 2)))
    A2 = np.vstack([d["true"] ** 2, d["true"], np.ones_like(d["true"])]).T
    c2, *_ = np.linalg.lstsq(A2, S[:, 0], rcond=None)
    print("  quad fit coefs", c2, " resid", np.round(S[:, 0] - A2 @ c2, 2))
