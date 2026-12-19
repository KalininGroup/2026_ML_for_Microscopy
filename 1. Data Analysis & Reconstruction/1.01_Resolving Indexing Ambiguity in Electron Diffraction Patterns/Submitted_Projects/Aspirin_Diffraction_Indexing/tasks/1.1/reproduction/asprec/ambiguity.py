"""Resolution of the a/c indexing ambiguity from repeated-reflection intensities.

The metric lattice (a ~ c) has four proper rotations (geometry.OPS), a group
Z2 x Z2.  A geometric indexing solution fixes each frame only up to one of them.
For every pair of frames f, f' and every relative operator r the covariance of
normalised intensities over common reflections, C_r[f, f'], is accumulated.
Because the group is abelian the problem separates into its three non-trivial
characters chi_j: J_j = sum_r chi_j(r) C_r is a +-1 coupling matrix whose
leading eigenvector gives the per-frame sign.  Character A is the a<->c swap.
Only Friedel's law is used to identify reflections; no Laue or space-group
symmetry enters the assignment."""
import numpy as np
import scipy.sparse as sp
from . import geometry as G

CHARS = {'A_swap': np.array([1, 1, -1, -1]), 'B': np.array([1, -1, 1, -1]), 'C': np.array([1, -1, -1, 1])}


def friedel_canon(H):
    H = np.array(H, int)
    neg = (H[:, 0] < 0) | ((H[:, 0] == 0) & (H[:, 1] < 0)) | ((H[:, 0] == 0) & (H[:, 1] == 0) & (H[:, 2] < 0))
    H[neg] *= -1
    return H


def laue_canon(H, laue):
    """Canonical representative under '-1', '2/m' (b unique) or 'mmm_pseudo'
    (the metric pseudo-symmetry including the a<->c exchange)."""
    H = np.array(H, int)
    if laue == '-1':
        return friedel_canon(H)
    if laue == '2/m':
        # equivalents: (h,k,l), (-h,k,-l), (-h,-k,-l), (h,-k,l)
        H[:, 1] = np.abs(H[:, 1])
        neg = (H[:, 0] < 0) | ((H[:, 0] == 0) & (H[:, 2] < 0))
        H[neg, 0] *= -1; H[neg, 2] *= -1
        return H
    if laue == 'mmm_pseudo':
        H = laue_canon(H, '2/m')
        # exchange (h,k,l) <-> (l,k,h) (modulo 2/m): pick the lexicographically larger
        S = laue_canon(H[:, [2, 1, 0]], '2/m')
        swap = (S[:, 0] > H[:, 0]) | ((S[:, 0] == H[:, 0]) & (S[:, 2] > H[:, 2]))
        H[swap] = S[swap]
        return H
    raise ValueError(laue)


def key(H):
    return (H[:, 0] + 64) * 16641 + (H[:, 1] + 64) * 129 + (H[:, 2] + 64)


def covariances(fidx, H, y, nframes):
    n = len(H)
    keys = [key(friedel_canon(H @ op)) for op in G.OPS]
    uniq, inv = np.unique(np.concatenate(keys), return_inverse=True)
    M = [sp.csr_matrix((y, (fidx, inv[a * n:(a + 1) * n])), shape=(nframes, len(uniq))) for a in range(4)]
    C = [(M[0] @ M[a].T).toarray() for a in range(4)]
    for c in C:
        c[:] = (c + c.T) / 2
        np.fill_diagonal(c, 0)
    return C


def spectral(C, char):
    J = sum(c * x for c, x in zip(C, char))
    w, v = np.linalg.eigh(J)
    return J, w, v[:, -1]


def polish(J, s, sweeps=50):
    """Greedy single-flip ascent on s^T J s from the spectral start."""
    s = np.sign(s).astype(float); s[s == 0] = 1
    for _ in range(sweeps):
        changed = 0
        field = J @ s
        for f in np.argsort(s * field):
            fl = J[f] @ s
            if s[f] * fl < 0:
                s[f] = -s[f]; changed += 1
        if not changed:
            break
    return s
