"""In-plane rotation and axis order of 240 training images (pixel 0.05 A): which orientations occur, and how often nothing fits."""
import sys, collections, numpy as np
sys.argv = ["x"]
src = open("look_forward.py").read().split("for k in (0, 1, 2")[0]; exec(src)
from multiprocessing import Pool
def one(k):
    d = D[k]; im = d["img"].astype(float)[::2, ::2]
    R = [(*ncc2(im, render(d, .05, .4, 1.7, s, np.radians(r))[::2, ::2]), r, s) for r in range(0, 180, 5) for s in (False, True)]
    b = max(R, key=lambda q: q[0]); z = max(q[0] for q in R if q[2] == 0)
    return k, d["id"][:18], d["abc"][:2].tolist(), float(d["ang"][2]), round(float(b[0]), 3), b[2], b[3], round(float(z), 3), int(im.max())
def ncc2(im, r):
    F = np.fft.fft2; t = np.zeros((256, 256)); o = np.zeros((256, 256)); t[:128, :128] = im - im.mean(); o[:128, :128] = 1; f = F(r); g = F(r * r); n = 128 * 128
    inv = np.fft.ifft2; m = inv(f * F(o).conj()).real / n; v = inv(g * F(o).conj()).real / n - m * m; c = inv(f * F(t).conj()).real / n / np.sqrt(np.maximum(v, 1e-9)) / im.std()
    c = c[:128, :128]; return c.max(), np.unravel_index(c.argmax(), c.shape)
if __name__ == "__main__":
    with Pool(20) as p: R = p.map(one, range(5, 3155, 13))
    print(len(R), "fit at rot 0 (>.8):", np.mean([r[7] > .8 for r in R]), "best any:", np.mean([r[4] > .8 for r in R]))
    print(collections.Counter((r[3], r[5], r[6]) for r in R if r[4] > .8).most_common(14))
    for r in [r for r in R if r[7] <= .8][:26]: print(r)
