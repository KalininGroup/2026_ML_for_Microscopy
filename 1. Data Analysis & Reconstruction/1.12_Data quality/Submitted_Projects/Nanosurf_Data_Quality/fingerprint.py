"""Unsupervised map of scan states, from Fourier features. No labels and no training set.

  x = features(fwd, bwd, size_nm) - features(ref_fwd, ref_bwd, size_nm)     8 numbers: the change against a healthy scan of the same sample
  labels = cluster(X)                                                       groups of similar scans. A person looks at each group and names it
"""
import numpy as np
from sklearn.mixture import GaussianMixture
import afmq
NAMES = ["not repeatable", "feedback blur", "sharpness across", "sharpness along", "interference", "damaged lines", "ringing", "double tip"]

def features(fwd, bwd, size_nm=1000., result=None):
    d = result or afmq.score(fwd, bwd, size_nm); lg = lambda v, e: np.log10(v + e); t = lambda v: np.nan_to_num(v, nan=-25.)
    return np.array([lg(1 - d["real"], .01), np.log10(np.clip(d["blur_nm"], 4, 80)), t(d["tip_y"]), t(d["tip_x"]), lg(d["tone"], .003), lg(d["scar"], .01), lg(d["ring"], .003), d["double_tip"]])

def cluster(X, kmax=14, seed=0):
    """Gaussian mixture. The number of groups is the one with the lowest BIC."""
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9); g = [GaussianMixture(k, covariance_type="diag", n_init=10, reg_covar=.02, random_state=seed).fit(Z) for k in range(1, min(kmax, len(Z) // 4) + 1)]
    return g[int(np.argmin([q.bic(Z) for q in g]))].predict(Z)
