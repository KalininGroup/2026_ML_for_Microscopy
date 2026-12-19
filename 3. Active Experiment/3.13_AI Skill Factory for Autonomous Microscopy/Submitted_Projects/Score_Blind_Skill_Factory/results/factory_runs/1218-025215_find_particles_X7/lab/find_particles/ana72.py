"""Two-class (void / support) split of the large-scale brightness. usage: ana72.py npyfile pxnm"""
import sys
import numpy as np
from scipy import ndimage as ndi
from skimage import filters
T = np.load(sys.argv[1])
px = float(sys.argv[2])
for t in range(T.shape[0]):
    img = T[t].astype(float)
    s = ndi.gaussian_filter(img, 12.0 / px * 4.0, mode="nearest")      # sigma 48 nm
    s = s / np.median(s)
    sd = s[::4, ::4].ravel()
    th = filters.threshold_otsu(sd)
    a, b = sd[sd <= th], sd[sd > th]
    mad = 1.4826 * np.median(np.abs(sd - np.median(sd)))
    within = math.sqrt(0.5 * (a.var() + b.var())) if False else float(np.sqrt((a.var() * a.size + b.var() * b.size) / sd.size))
    print(t, "otsu %.4f  mean0 %.4f mean1 %.4f frac1 %.3f  sep/within %.2f  mad %.5f  sep/mad %.2f  q1 %.4f q99 %.4f" % (
        th, a.mean(), b.mean(), b.size / sd.size, (b.mean() - a.mean()) / within, mad, (b.mean() - a.mean()) / mad,
        np.percentile(sd, 1), np.percentile(sd, 99)))
