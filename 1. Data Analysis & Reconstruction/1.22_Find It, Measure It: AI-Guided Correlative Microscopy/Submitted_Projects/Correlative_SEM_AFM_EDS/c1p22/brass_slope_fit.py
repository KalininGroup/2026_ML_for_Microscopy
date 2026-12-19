"""Brass Task 2: learn the linear map quadrants -> AFM slope on one half of the overlap, test on the other half,
integrate predicted slopes (Frankot-Chellappa) and compare height with AFM and with the saved SfS height."""
import numpy as np, tifffile as tf
from scipy.ndimage import gaussian_filter
exec(open("c1p22/brass_geom.py").read().split("# ---- slopes")[0])
A = np.load("c1p22/brass_afm_refined.npy"); m = np.isfinite(A)
sm = 6
Q = np.stack([gaussian_filter(np.nan_to_num(q), sm) for q in (NE, NW, SE, SW)], -1)
tot = Q.sum(-1, keepdims=True)
Qn = Q / tot                                  # normalise by the sum: removes composition/gain (to first order)
As = gaussian_filter(np.nan_to_num(A), sm)
gy, gx = np.gradient(As, PX)                  # image axes: x = columns, y = rows
ys, xs = np.nonzero(m); ymid = int(np.median(ys))
train = m.copy(); train[ymid:] = False; test = m.copy(); test[:ymid] = False
print("pixels train %d test %d" % (train.sum(), test.sum()))
X = lambda msk: np.c_[Qn[msk] - Qn[train].mean(0), np.ones(msk.sum())]
res = {}
for nm, g in (("dh/dx", gx), ("dh/dy", gy)):
    lam = 1e-6
    w = np.linalg.solve(X(train).T @ X(train) + lam * np.eye(5), X(train).T @ g[train])
    p = X(test) @ w; r = np.corrcoef(p, g[test])[0, 1]
    res[nm] = w; print("%s: weights NE,NW,SE,SW = %s  held-out r = %.3f  R2 = %.3f" % (nm, np.round(w[:4], 2), r, 1 - ((p - g[test]) ** 2).sum() / ((g[test] - g[test].mean()) ** 2).sum()))
# predicted slope fields over the full frame
full = np.ones(Q.shape[:2], bool)
px_ = (np.c_[Qn.reshape(-1, 4) - Qn[train].mean(0), np.ones(Qn.shape[0] * Qn.shape[1])] @ res["dh/dx"]).reshape(Qn.shape[:2])
py_ = (np.c_[Qn.reshape(-1, 4) - Qn[train].mean(0), np.ones(Qn.shape[0] * Qn.shape[1])] @ res["dh/dy"]).reshape(Qn.shape[:2])
px_ = np.nan_to_num(px_); py_ = np.nan_to_num(py_)
n = px_.shape[0]; fy = np.fft.fftfreq(n, PX)[:, None] * 2 * np.pi; fx = np.fft.fftfreq(n, PX)[None, :] * 2 * np.pi
den = fx ** 2 + fy ** 2; den[0, 0] = 1
H = (-1j * fx * np.fft.fft2(px_) - 1j * fy * np.fft.fft2(py_)) / den; H[0, 0] = 0
h_pred = np.fft.ifft2(H).real
np.save("c1p22/brass_h_pred.npy", h_pred)
tm = test
for s in (30, 60, 120):
    print("height (test half, bg sigma %d px): learned-slope height vs AFM r = %.3f ; saved SfS vs AFM r = %.3f ; learned vs saved r = %.3f" % (
        s, corr(hp(h_pred, s), hp(np.where(m, A, np.nan), s), tm), corr(hp(hsfs, s), hp(np.where(m, A, np.nan), s), tm), corr(hp(h_pred, s), hp(hsfs, s), tm)))
# amplitude: regression of AFM height on predicted height in the test half (um per um)
a_ = hp(np.where(m, A, np.nan), 60)[tm]; b_ = hp(h_pred, 60)[tm]
print("AFM = %.2f * predicted height ; rms AFM %.3f um, rms residual %.3f um" % ((a_ * b_).sum() / (b_ * b_).sum(), a_.std(), (a_ - (a_ * b_).sum() / (b_ * b_).sum() * b_).std()))
