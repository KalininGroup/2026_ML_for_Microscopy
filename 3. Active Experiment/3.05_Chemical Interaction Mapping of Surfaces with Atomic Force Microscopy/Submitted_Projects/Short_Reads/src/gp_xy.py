"""Exact per-height Matérn 3/2 GP. Inputs are observed plane coordinates and values only."""
from itertools import product
import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.spatial.distance import cdist


def kernel(x,y,length):
    r = np.sqrt(3.)*cdist(x/length,y/length)
    return (1+r)*np.exp(-r)


def trend(x, v, plane):
    if not plane:
        return np.array([np.mean(v),0.,0.])
    boundary = ((x==x.min(0))|(x==x.max(0))).any(1)
    a = np.column_stack([np.ones(len(x)),x])[boundary]
    b = v[boundary]
    w = np.ones(len(b))
    for _ in range(5):
        c = np.linalg.lstsq(a*w[:,None],b*w,rcond=None)[0]
        err = np.abs(a@c-b)
        w = np.sqrt(np.minimum(1.,1.5*max(np.median(err),1e-10)/np.maximum(err,1e-12)))
    return c


def predict(x, obs, query, variant, min_length=None):
    """x and query in Å, obs (n_xy,n_z) Hz. Return mean, latent SD, fit parameters.

    min_length: optional per-output lower bound on the length scale (Å), e.g. the
    height above the surface (P18: a signal seen from height z cannot vary laterally
    on scales much shorter than z). Candidates below it are skipped for that output.
    """
    if variant not in ("iso","ard","plane","wide"):
        raise ValueError(variant)
    if not np.isfinite(obs).all() or len(x)!=len(obs):
        raise ValueError("invalid observations")
    design = np.column_stack([np.ones(len(x)),x])
    qdesign = np.column_stack([np.ones(len(query)),query])
    coeff = np.stack([trend(x,v,variant=="plane") for v in obs.T],axis=1)
    residual = obs-design@coeff
    best = np.full(obs.shape[1],np.inf)
    mean = np.empty((len(query),obs.shape[1]))
    sd = np.empty_like(mean)
    fits = np.empty((obs.shape[1],4))
    scale = np.ptp(x,axis=0)/7
    # "wide" lets far-field planes be smooth and noise-dominated (reports/floor).
    ratios = (.4,.8,1.6,3.2,6.4) + ((12.8,25.6) if variant=="wide" else ())
    noises = (.0001,.01,.1) + ((1.,10.,100.) if variant=="wide" else ())
    # Profile marginal likelihood, independent output variance per height.
    for a,b in product(ratios,repeat=2):
        if variant in ("iso","wide") and a!=b:
            continue
        length = scale*[a,b]
        K = kernel(x,x,length)
        cross = None
        for noise in noises:
            L = cholesky(K+(noise+1e-9)*np.eye(len(x)),lower=True)
            alpha = cho_solve((L,True),residual)
            variance = np.maximum((residual*alpha).mean(0),1e-20)
            loss = len(x)*np.log(variance)+2*np.log(np.diag(L)).sum()
            if min_length is not None:
                loss = np.where(min(length) < np.asarray(min_length), np.inf, loss)
            mask = loss<best
            if not mask.any():
                continue
            best[mask] = loss[mask]
            fits[mask] = np.column_stack([np.tile([*length,noise],(mask.sum(),1)),variance[mask]])
            if cross is None:
                cross = kernel(query,x,length)
            mean[:,mask] = cross@alpha[:,mask]
            v = solve_triangular(L,cross.T,lower=True)
            sd[:,mask] = np.sqrt(np.maximum(1-(v*v).sum(0),0)[:,None]*variance[mask])
    return mean+qdesign@coeff,sd,fits


def degenerate_floor(x, obs, heights, c=1.0, variant="wide"):
    """P18b: per-output length floor c·z, applied only where the free fit is degenerate.

    A fit is degenerate when the noise ratio sits at the top of the grid (100): signal
    and noise are then unidentifiable and the GP stops averaging neighbours. Elsewhere
    the floor is 0, so well-determined layers are untouched.
    """
    fits = predict(x, obs, x[:1], variant)[2]
    return np.where(fits[:, 2] >= 100.0, c * np.asarray(heights, dtype=float), 0.0)
