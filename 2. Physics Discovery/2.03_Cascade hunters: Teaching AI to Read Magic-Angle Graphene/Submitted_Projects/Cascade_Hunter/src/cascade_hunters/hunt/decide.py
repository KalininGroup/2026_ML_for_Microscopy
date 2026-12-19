"""From fitted misfits to an answer: calibrated probabilities, near-mass decision, finite uncertainties.

Score of a fitted candidate: s_k = -log(R_k + R0), R_k the profiled misfit per column (fit.Fit.per_column). This is
a profiled approximation of the marginal likelihood (minimum over nuisances, not an integral over them), and it is
named as such. Probabilities are a softmax of s_k at a temperature tau fitted on fresh-seed validation maps
(`calibrate`); candidates that were not fitted get probability 0. The CNN output is not multiplied in.

Decision: the scorer counts a near hit when |dtheta| <= 0.021, |deps| <= 1.0001 and w0/w1 equal, so the expected
score of answering grid node j is sum_k A[j, k] p_k, with A the near matrix. We answer argmax_j of that.

Sigmas: posterior standard deviation of theta and eps under p, with floors (0.01 deg, 0.5) so that they are always
finite and positive; w0w1_sigma likewise with floor 0.05.
"""
import json
from pathlib import Path
import numpy as np

R0 = 1e-7                      # misfit floor (float32 storage of the maps)
FLOORS = dict(theta=0.01, eps=0.5, w0w1=0.05)
TIE_TOL = 0.01                 # expected near-hit within this of the best counts as a tie -> most probable node


def near_matrix(index):
    th = np.array([r["theta"] for r in index]); ep = np.array([r["eps"] for r in index])
    w = np.array([r["w0w1"] for r in index])
    return ((np.abs(th[:, None] - th[None, :]) <= 0.021) & (np.abs(ep[:, None] - ep[None, :]) <= 1.0001)
            & (np.abs(w[:, None] - w[None, :]) < 1e-6)).astype(float)


def probabilities(misfit, tau):
    """misfit: dict name -> per-column misfit of the fitted candidates. Returns dict name -> p."""
    names = list(misfit)
    s = -np.log(np.array([misfit[n] for n in names]) + R0) / tau
    s -= s.max()
    p = np.exp(s); p /= p.sum()
    return dict(zip(names, p))


def decide(p, index, A=None):
    """p: dict name -> probability. Returns answer dict with sigmas and the expected near-hit rate."""
    A = near_matrix(index) if A is None else A
    names = [r["name"] for r in index]
    pv = np.array([p.get(n, 0.0) for n in names])
    gain = A @ pv
    # ties in expected near-hit (e.g. all the mass on one node: its eps +-1 neighbours score the same) go to the most
    # probable node itself, which also maximises the exact-hit rate. "Tie" means within TIE_TOL: the stray mass of
    # far candidates (~1e-4) otherwise moves the answer off a near-certain node to a neighbour (dev: exact 70/95/60 %
    # -> 100/100/90 % per level with the same near-hit rate).
    j_map = int(np.argmax(pv))
    j = j_map if gain[j_map] >= gain.max() - TIE_TOL else int(np.argmax(gain))
    th = np.array([r["theta"] for r in index]); ep = np.array([r["eps"] for r in index])
    w = np.array([r["w0w1"] for r in index])

    def sd(x, floor):
        m = float(pv @ x)
        return max(float(np.sqrt(max(pv @ (x - m) ** 2, 0.0))), floor)

    return dict(theta=float(th[j]), eps=float(ep[j]), w0w1=float(w[j]), cascade=names[j],
                theta_sigma=sd(th, FLOORS["theta"]), eps_sigma=sd(ep, FLOORS["eps"]),
                w0w1_sigma=sd(w, FLOORS["w0w1"]), expected_near=float(gain[j]),
                p_top=float(pv.max()), map_cascade=names[int(np.argmax(pv))])


def fit_temperature(records, grid=np.geomspace(0.02, 5.0, 60)):
    """records: list of (dict name -> misfit, true name). Temperature that minimises the negative log-likelihood of
    the true cascade (a missing true cascade counts as probability 1e-6)."""
    best = (np.inf, 1.0)
    for tau in grid:
        nll = 0.0
        for mis, truth in records:
            p = probabilities(mis, tau)
            nll -= np.log(max(p.get(truth, 0.0), 1e-6))
        if nll < best[0]:
            best = (nll, float(tau))
    return best[1], best[0] / max(len(records), 1)


def load_calibration(path=None):
    if path and Path(path).exists():
        return json.loads(Path(path).read_text())
    return dict(tau=0.5, source="default (not calibrated)")


def validate_rows(rows):
    """Refuse a submission the scorer would read wrongly: NaN, inf, negative or missing sigmas."""
    bad = []
    for r in rows:
        for k in ("theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"):
            v = r.get(k)
            if v is None or not np.isfinite(float(v)) or (k.endswith("sigma") and float(v) <= 0):
                bad.append((r.get("id"), k, v))
    if bad:
        raise ValueError(f"invalid submission values: {bad[:5]}")
