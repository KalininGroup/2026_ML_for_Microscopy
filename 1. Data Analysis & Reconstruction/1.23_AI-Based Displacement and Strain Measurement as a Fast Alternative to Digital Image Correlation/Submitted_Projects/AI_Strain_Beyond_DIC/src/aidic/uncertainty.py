"""Per-pixel uncertainty signals, calibration to a [0,1] confidence and evaluation metrics.

Confidence is defined operationally:  conf(x) = P(|u_hat(x) - u_true(x)| < tau),  tau = 0.1 px,
estimated by a logistic model on uncertainty features and fitted on synthetic calibration pairs.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from .interp import prefilter, sample

TAU = 0.1


def warp_np(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    im = torch.as_tensor(np.asarray(img, np.float32), device=dev)
    fl = torch.as_tensor(np.asarray(flow, np.float32), device=dev)
    H, W = im.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    return sample(prefilter(im), xx + fl[0], yy + fl[1]).cpu().numpy()


def fb_inconsistency(fwd: np.ndarray, bwd: np.ndarray) -> np.ndarray:
    """|u_f(x) + u_b(x + u_f(x))| -- zero for a perfect, invertible estimate."""
    bw = np.stack([warp_np(bwd[k], fwd) for k in range(2)])
    return np.sqrt(((fwd + bw) ** 2).sum(0))


def local_zncc(a: np.ndarray, b: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    """Gaussian-windowed ZNCC between two aligned images (1 = identical up to affine grey change)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    g = lambda x: ndi.gaussian_filter(x, sigma)
    ma, mb = g(a), g(b)
    va = g(a * a) - ma ** 2
    vb = g(b * b) - mb ** 2
    cab = g(a * b) - ma * mb
    return (cab / np.sqrt(np.clip(va * vb, 1e-12, None))).astype(np.float32)


def features(ref, deff, flow, sig_a=None, sig_e=None, bwd=None):
    """Stack of per-pixel features (F,H,W) in log space."""
    warped = warp_np(deff, flow)
    z = local_zncc(ref, warped)
    feats = {"photometric": np.log(np.clip(1 - z, 1e-4, 2))}
    if sig_a is not None:
        feats["sigma_aleatoric"] = np.log(sig_a + 1e-4)
    if sig_e is not None:
        feats["sigma_ensemble"] = np.log(sig_e + 1e-4)
    if bwd is not None:
        fb = fb_inconsistency(flow, bwd)
        feats["fb_inconsistency"] = np.log(ndi.gaussian_filter(fb, 1.5) + 1e-4)
    # local texture strength (low gradient energy -> ill-posed matching)
    gy, gx = np.gradient(ndi.gaussian_filter(ref.astype(np.float32), 1.0))
    feats["texture"] = np.log(ndi.gaussian_filter(gx * gx + gy * gy, 4) + 1e-6)
    return feats


class Calibrator:
    """Logistic regression from features to P(error < tau)."""

    def __init__(self, names):
        self.names = list(names)
        self.model = None

    def _X(self, feats, idx=None):
        X = np.stack([feats[n].ravel() if idx is None else feats[n].ravel()[idx] for n in self.names], 1)
        return np.concatenate([X, X ** 2], 1)

    def fit(self, feat_list, err_list, max_per_img=4000, seed=0):
        from sklearn.linear_model import LogisticRegression
        rng = np.random.default_rng(seed)
        Xs, ys = [], []
        for f, e in zip(feat_list, err_list):
            ok = np.isfinite(e.ravel())
            idx = rng.choice(np.flatnonzero(ok), min(max_per_img, ok.sum()), replace=False)
            Xs.append(self._X(f, idx))
            ys.append(e.ravel()[idx] < TAU)
        X, y = np.concatenate(Xs), np.concatenate(ys)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.model = LogisticRegression(C=1.0, max_iter=2000).fit((X - self.mu) / self.sd, y)
        return self

    def predict(self, feats):
        shape = feats[self.names[0]].shape
        X = (self._X(feats) - self.mu) / self.sd
        return self.model.predict_proba(X)[:, 1].reshape(shape).astype(np.float32)


def sparsification(err: np.ndarray, unc: np.ndarray, n: int = 20):
    """Sparsification curve (mean error of the remaining pixels after removing the most uncertain
    fraction), the oracle curve and AUSE.  err, unc: 1-D arrays."""
    fr = np.linspace(0, 0.95, n)
    o_u = np.argsort(-unc)
    o_e = np.argsort(-err)
    N = len(err)
    cu = np.array([err[o_u[int(f * N):]].mean() for f in fr])
    ce = np.array([err[o_e[int(f * N):]].mean() for f in fr])
    cu, ce = cu / cu[0], ce / ce[0]
    return fr, cu, ce, float(np.trapezoid(cu - ce, fr))
