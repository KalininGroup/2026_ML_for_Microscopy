"""Alternative estimators compared with the codebook-histogram approach.

1. Sufficient statistics (ours, improved).  For a pair-interaction lattice gas the energy is
   E = sum_shells w_shell * (# unlike pairs in that shell), so the unlike-pair fractions of the
   *discovered* shells (orbits of discovered offsets under the discovered symmetry group) are a
   sufficient statistic of only a few numbers, instead of a 12-2862-bin histogram.

2. Cluster expansion with cross-validation (alloy theory).  Candidate "clusters" are pair
   correlations for every symmetry orbit of offsets within 2 steps plus nearest-neighbour triplet
   correlations; the subset kept is chosen by 2-fold cross-validation on the simulation library
   (fit on MC run A, test on run B).

   Both 1 and 2 fit parameters by a Gaussian likelihood of the features against the library:
       NLL(theta) = sum_j [ (phi_j - mu_j(theta))^2 / sigma_j(theta)^2 + ln sigma_j(theta)^2 ].

3. Pseudo-likelihood ("inverse Ising"; Ravikumar et al. 2010, Ekeberg et al. 2013); l1-selected for
   two species, a conditional-logit (Potts) pseudo-likelihood for K > 2 species.
   Logistic regression of each site on all sites within 2 steps.  For pair interactions
   log P(s_i=1|rest)/P(s_i=0|rest) = const + sum_d 2 w_d s_{i+d}, so coefficients / 2 are the
   couplings directly.  l1 with cross-validation selects neighbours; the selected ones are refit
   without penalty (relaxed lasso).  No simulation library is needed.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import KFold

from .discovery import _shifted, candidate_offsets, _closure
from .inference import refine_grid

R = 2   # all features use interior sites at least 2 steps from the edge


# ------------------------------------------------------------------ features

def pair_features(labels, orbits):
    """Unlike-pair fraction for each orbit (list of offsets)."""
    L = np.asarray(labels)
    core = _shifted(L, R, 0, 0)
    return np.array([np.mean([(core != _shifted(L, R, *o)).mean() for o in orb]) for orb in orbits])


TRIPLETS = {'L': [((-1, 0), (0, 1)), ((0, 1), (1, 0)), ((1, 0), (0, -1)), ((0, -1), (-1, 0))],
            'line-x': [((0, -1), (0, 1))], 'line-y': [((-1, 0), (1, 0))]}


def triplet_features(labels, kinds):
    """Fraction of 'all three the same species' triplets (centre + two neighbours)."""
    L = np.asarray(labels)
    core = _shifted(L, R, 0, 0)
    out = []
    for k in kinds:
        out.append(np.mean([((core == _shifted(L, R, *a)) & (core == _shifted(L, R, *b))).mean()
                            for a, b in TRIPLETS[k]]))
    return np.array(out)


def candidate_clusters(group):
    """Pair orbits (under the discovered group) of all offsets within 2 steps + triplets."""
    left = candidate_offsets(2.0)
    orbits = []
    while left:
        orb = sorted(set(_closure([left[0]], group)) & set(left))
        orbits.append(orb)
        left = [o for o in left if o not in orb]
    swap = any(M[0, 1] != 0 for M in group)             # x<->y equivalent?
    trip = ['L'] + (['line-x', 'line-y'] if not swap else ['line'])
    return orbits, trip


def cluster_features(labels, orbits, trip):
    t = []
    for k in trip:
        if k == 'line':
            t.append(triplet_features(labels, ['line-x', 'line-y']).mean())
        else:
            t.append(triplet_features(labels, [k])[0])
    return np.concatenate([pair_features(labels, orbits), np.array(t)])


# ------------------------------------------------------------------ Gaussian feature fit

def library_features(lib, fn):
    """(P, S, J) feature array over library points and samples (detected lattices)."""
    return np.array([[fn(s['det']) for s in pts] for pts in lib.samples])


def gaussian_nll(phi, F, sel=None):
    """NLL of the target features phi at every library point; F: (P, S, J)."""
    if sel is not None:
        F, phi = F[..., sel], phi[sel]
    mu, var = F.mean(1), F.var(1, ddof=1) + 1e-8
    return (((phi - mu) ** 2) / var + np.log(var)).sum(1)


def fit_features(phi, F, grid, sel=None):
    return refine_grid(gaussian_nll(phi, F, sel), grid)


def cv_select(F, grid, max_steps=None):
    """Greedy forward selection of feature columns by 2-fold CV over the MC runs of the library."""
    P, S, J = F.shape
    A, B = F[:, :S // 2], F[:, S // 2:]
    span = np.ptp(grid, 0) + 1e-9

    def err(sel):
        e = []
        for (tr, te) in ((A, B), (B, A)):
            mu = tr[..., sel].mean(1); var = tr[..., sel].var(1, ddof=1) + 1e-8
            phi = te[..., sel]                                         # (P, S', j)
            nll = (((phi[:, :, None, :] - mu[None, None]) ** 2) / var + np.log(var)).sum(-1)  # (P,S',P')
            best = grid[nll.argmin(-1)]                                # (P, S', k)
            e.append((((best - grid[:, None, :]) / span) ** 2).mean())
        return float(np.mean(e))

    sel, cur, log = [], np.inf, []
    while len(sel) < (max_steps or J):
        trials = [(err(sel + [j]), j) for j in range(J) if j not in sel]
        if not trials:
            break
        e, j = min(trials)
        if e >= cur * 0.99:
            break
        sel.append(j); cur = e; log.append((j, e))
    return sel, log


# ------------------------------------------------------------------ pseudo-likelihood

def pseudo_likelihood_couplings(labels, K=2, radius=2.0, seed=0):
    """Return {offset: w_offset} estimated by l1-selected, unpenalised-refit logistic regression."""
    L = np.asarray(labels).astype(np.int64)
    offs = candidate_offsets(radius)
    y = _shifted(L, R, 0, 0).ravel()
    cols = [_shifted(L, R, *o).ravel() for o in offs]
    if K == 2:
        X = np.column_stack(cols).astype(float)
        cv = LogisticRegressionCV(alphas=np.logspace(-5, 0, 12), l1_ratios=(1.0,), solver='saga',
                                  cv=KFold(5), scoring='neg_log_loss', max_iter=2000).fit(X, y)
        keep = np.flatnonzero(np.abs(cv.coef_[0]) > 1e-8)
        w = np.zeros(len(offs))
        if len(keep):
            lr = LogisticRegression(alpha=1e-8, max_iter=5000).fit(X[:, keep], y)
            w[keep] = lr.coef_[0] / 2
        return dict(zip(offs, w))
    # K species (Potts): conditional-logit pseudo-likelihood with one coupling per offset,
    #   log P(s_i = a | rest) = c_a + sum_d w_d [s_{i+d} = a] - log sum_b exp(c_b + sum_d w_d [s_{i+d} = b]),
    # which follows from E = sum_d w_d #(unlike pairs at offset d).  Unpenalised; L-BFGS.
    from scipy.optimize import minimize
    same = np.stack([np.stack([c == a for c in cols], 1) for a in range(K)], 1).astype(float)  # (N, K, D)
    n, D = len(y), len(offs)

    def nll(theta):
        cc = np.concatenate([[0.0], theta[:K - 1]]); w = theta[K - 1:]
        logits = cc[None, :] + same @ w                         # (N, K)
        m = logits.max(1, keepdims=True)
        lse = (m[:, 0] + np.log(np.exp(logits - m).sum(1)))
        p = np.exp(logits - lse[:, None])
        f = (lse - logits[np.arange(n), y]).sum()
        g_logit = p.copy(); g_logit[np.arange(n), y] -= 1.0      # dNLL/dlogits
        gc = g_logit.sum(0)[1:]
        gw = np.einsum('nk,nkd->d', g_logit, same)
        return f / n, np.concatenate([gc, gw]) / n

    res = minimize(nll, np.zeros(K - 1 + D), jac=True, method='L-BFGS-B')
    return dict(zip(offs, res.x[K - 1:]))


def couplings_to_params(w, names):
    nn_x = np.mean([w[(0, 1)], w[(0, -1)]]); nn_y = np.mean([w[(1, 0)], w[(-1, 0)]])
    diag = np.mean([w[o] for o in [(1, 1), (1, -1), (-1, 1), (-1, -1)]])
    out = []
    for n in names:
        if n == 'w0':
            out.append(nn_y if 'dwx' in names else (nn_x + nn_y) / 2)
        elif n == 'w1':
            out.append(diag)
        elif n == 'dwx':
            out.append(nn_x - nn_y)
    return np.array(out)
