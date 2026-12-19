"""1.14 P13: data-driven reconstruction of subsampled force curves vs the t114 interpolation baseline.

Same metrics as t114_reconstruct.py (RMSE/range, |dFmax|/range, |dAdhesion|/range, per curve, median).
Split (never tuned on test): train = image rows 0-49 of the Forward segment, test = rows 50-99.
Rank r and noise variance are chosen on a validation split inside the train rows (rows 40-49).
Methods:
  lin / cub      baseline interpolation, uniform samples (t114)
  gpod-u         gappy POD (PCA basis, least squares on kept samples), uniform samples
  qr-pod         QR-pivoting sensor placement on the POD basis (Manohar et al. 2018, arXiv:1701.07569)
  gauss-u / gauss-qr  conditional-Gaussian (Wiener/kriging) estimate from the train covariance
Usage: .venv/bin/python p13_t114_pod.py [--xseg]   (--xseg: fit on Backward segment, test on all Forward curves)
"""
import sys, time, numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import qr
from nsdata import load

t0 = time.time()
XSEG = "--xseg" in sys.argv
Ff = load("Forward"); n = Ff["n"]; nx = Ff["nx"]
F = Ff["force_nN"]
if XSEG:
    Ftr_all = load("Backward")["force_nN"]; Fte = F
    split = "fit=Backward all 10000, test=Forward all 10000"
else:
    rows = np.arange(F.shape[0]) // nx
    Ftr_all = F[rows < 50]; Fte = F[rows >= 50]
    split = "fit=Forward rows 0-49, test=Forward rows 50-99 (5000 curves)"
rows_tr = np.arange(Ftr_all.shape[0]) // nx
Ffit, Fval = Ftr_all[rows_tr < 40], Ftr_all[rows_tr >= 40]
x = np.arange(n)


def metrics(R, Fx):
    rng_ = np.ptp(Fx, axis=1)
    e = np.sqrt(((R - Fx) ** 2).mean(1)) / rng_
    dmax = np.abs(R.max(1) - Fx.max(1)) / rng_
    dadh = np.abs(R.min(1) - Fx.min(1)) / rng_
    return np.median(e), np.mean(e), np.percentile(e, 95), np.median(dmax), np.median(dadh)


def uniform(m):
    return np.unique(np.round(np.linspace(0, n - 1, m)).astype(int))


class Model:
    def __init__(s, Fx):
        s.mu = Fx.mean(0)
        U, S, Vt = np.linalg.svd(Fx - s.mu, full_matrices=False)
        s.Phi = Vt.T                      # n x n modes
        s.C = np.cov((Fx - s.mu).T)

    def qr_sensors(s, m):
        _, _, piv = qr(s.Phi[:, :m].T, pivoting=True)
        return np.sort(piv[:m])

    def gpod(s, Y, idx, r):
        P = s.Phi[:, :r]
        a = np.linalg.lstsq(P[idx], (Y - s.mu[idx]).T, rcond=None)[0]
        R = (s.mu[:, None] + P @ a).T
        R[:, idx] = Y
        return R

    def gauss(s, Y, idx, sig2):
        Css = s.C[np.ix_(idx, idx)] + sig2 * np.eye(len(idx))
        K = s.C[:, idx] @ np.linalg.inv(Css)
        R = s.mu + (Y - s.mu[idx]) @ K.T
        R[:, idx] = Y
        return R


def interp(Fx, idx, kind):
    if kind == "lin":
        return np.stack([np.interp(x, idx, f[idx]) for f in Fx])
    return CubicSpline(idx, Fx[:, idx], axis=1)(x)


mf = Model(Ffit)          # for model selection on the validation rows
mt = Model(Ftr_all)       # final model, refit on all train rows
print(split, "| n samples", n)
print("keep  pts  method    RMSE/range med   mean    p95  | |dFmax|/range med | |dAdh|/range med | choice (val)")
out = {}
for frac in (0.05, 0.10, 0.25):
    m = int(round(frac * n)); iu = uniform(m)
    for kind in ("lin", "cub"):
        r = metrics(interp(Fte, iu, kind), Fte); out[(frac, kind)] = r
        print(f"{frac:.2f} {len(iu):4d}  {kind:8s}  {100*r[0]:6.2f}%  {100*r[1]:6.2f}% {100*r[2]:6.2f}% | {100*r[3]:6.2f}% | {100*r[4]:6.2f}% |")
    for sens in ("u", "qr"):
        idx_v = iu if sens == "u" else mf.qr_sensors(len(iu))
        idx_t = iu if sens == "u" else mt.qr_sensors(len(iu))
        # gappy POD: pick rank r on validation rows
        rs = range(1, len(idx_v) + 1)
        best_r = min(rs, key=lambda rr: metrics(mf.gpod(Fval[:, idx_v], idx_v, rr), Fval)[0])
        r = metrics(mt.gpod(Fte[:, idx_t], idx_t, best_r), Fte); out[(frac, "gpod-" + sens)] = r
        print(f"{frac:.2f} {len(idx_t):4d}  {'gpod-'+sens:8s}  {100*r[0]:6.2f}%  {100*r[1]:6.2f}% {100*r[2]:6.2f}% | {100*r[3]:6.2f}% | {100*r[4]:6.2f}% | r={best_r}")
        sigs = [10.0 ** k for k in np.arange(-5, 1.01, 0.5)]
        best_s = min(sigs, key=lambda sg: metrics(mf.gauss(Fval[:, idx_v], idx_v, sg), Fval)[0])
        r = metrics(mt.gauss(Fte[:, idx_t], idx_t, best_s), Fte); out[(frac, "gauss-" + sens)] = r
        print(f"{frac:.2f} {len(idx_t):4d}  {'gauss-'+sens:8s}  {100*r[0]:6.2f}%  {100*r[1]:6.2f}% {100*r[2]:6.2f}% | {100*r[3]:6.2f}% | {100*r[4]:6.2f}% | sig2={best_s:g} nN^2")
print(f"wall {time.time() - t0:.1f}s")
