"""Automatic descriptor learning: Markov-blanket neighbourhood + data-driven symmetry.

Step A - neighbourhood (which sites belong in the descriptor).
    For a Gibbs random field the conditional law of a site given all others depends only
    on its Markov blanket (Hammersley-Clifford).  We find the blanket greedily: starting
    from the empty set B, we add the candidate offset d that maximises the conditional
    mutual information I(s_i ; s_{i+d} | pattern on B), as long as the G-test
    G = 2 N I_hat is significant (Bonferroni-corrected).  Nothing about the interaction
    range is assumed; NN-only physics gives the 4 NN, NNN physics adds the diagonals.

Step B - symmetry (which neighbour permutations are equivalent).
    Candidate transformations are the isometries of the *detected* lattice that map the
    blanket onto itself.  Each one is accepted only if the pattern histogram is
    statistically invariant under it, judged by a tile-wise randomisation test.  The
    accepted elements are reduced to their largest closed subset (a group).

Step C - codebook = orbits of blanket patterns under the accepted group.
"""
import itertools
import numpy as np
from scipy.stats import chi2

from .codebooks import Codebook, orbit_bins, matrix_to_perm, permute_code


def _shifted(L, r, dy, dx):
    H, W = L.shape
    return L[r + dy:H - r + dy, r + dx:W - r + dx]


def candidate_offsets(radius=2.0, metric=np.eye(2)):
    """All integer offsets with 0 < |d| <= radius in the lattice metric, sorted by length."""
    R = int(np.ceil(radius)) + 1
    out = []
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            v = np.array([dy, dx])
            d = np.sqrt(v @ metric @ v)
            if 0 < d <= radius + 1e-9:
                out.append(((dy, dx), d))
    out.sort(key=lambda t: (t[1], t[0]))
    return [o for o, _ in out]


def cmi_gtest(c, x, strata):
    """G statistic, dof and plug-in CMI (nats) for binary c, x given integer strata."""
    _, s = np.unique(strata, return_inverse=True)
    S = s.max() + 1
    n = np.bincount(s * 4 + c * 2 + x, minlength=4 * S).reshape(S, 2, 2).astype(float)
    ns = n.sum((1, 2))[:, None, None]
    nc = n.sum(2, keepdims=True)
    nx = n.sum(1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        term = np.where(n > 0, n * np.log(n * ns / (nc * nx)), 0.0)
    G = 2 * term.sum()
    dof = (((nc[..., 0] > 0).sum(1) - 1).clip(0) * ((nx[:, 0, :] > 0).sum(1) - 1).clip(0)).sum()
    return G, int(dof), G / (2 * len(c))


def cmh_test(c, x, strata, shape=None, tile=8):
    """Cochran-Mantel-Haenszel test of conditional independence of binary c and x given
    strata (1 dof, powerful against a common log-odds shift across strata).

    Overlapping local patterns make sites dependent, which inflates the classic CMH
    statistic.  If the 2-D site grid `shape` is given, the variance of the CMH numerator
    is also estimated from tile sums of the per-site scores u_i = (c_i - cbar_k)(x_i - xbar_k)
    (sum_i u_i = sum_k (a_k - E a_k)), and the larger of the two variances is used.
    Returns (chi2 statistic, dof=1, plug-in CMI in nats)."""
    _, s = np.unique(strata, return_inverse=True)
    S = s.max() + 1
    n = np.bincount(s * 4 + c * 2 + x, minlength=4 * S).reshape(S, 2, 2).astype(float)
    nk_all = n.sum((1, 2))
    ok = nk_all > 1
    nn, nk = n[ok], nk_all[ok]
    r1, c1 = nn[:, 1, :].sum(1), nn[:, :, 1].sum(1)
    a = nn[:, 1, 1]
    E = r1 * c1 / nk
    V = (r1 * (nk - r1) * c1 * (nk - c1) / (nk ** 2 * (nk - 1))).sum()
    num = (a - E).sum()
    if shape is not None:
        cbar = np.bincount(s, weights=c, minlength=S) / np.maximum(nk_all, 1)
        xbar = np.bincount(s, weights=x, minlength=S) / np.maximum(nk_all, 1)
        u = ((c - cbar[s]) * (x - xbar[s]) * ok[s]).reshape(shape)
        h, w = shape
        ht, wt = h // tile, w // tile
        U = u[:ht * tile, :wt * tile].reshape(ht, tile, wt, tile).sum((1, 3)).ravel()
        V = max(V, (U ** 2).sum() * (h * w) / (ht * wt * tile * tile))
    stat = (abs(num) - 0.5) ** 2 / max(V, 1e-12)
    _, _, I = cmi_gtest(c, x, strata)
    return stat, 1, I


def _score_vectors(c, x, strata, K):
    """Per-site vectors u_i = (e(c_i) - pbar_k) (x) (e(x_i) - qbar_k), e = one-hot without the last
    category, bars = means within the stratum k of site i.  sum_i u_i = sum_k (O_k - E_k): the
    generalised Cochran-Mantel-Haenszel numerator."""
    _, s = np.unique(strata, return_inverse=True)
    S = s.max() + 1
    nk = np.bincount(s, minlength=S).astype(float)
    m = K - 1
    ec = np.eye(K)[c][:, :m]; ex = np.eye(K)[x][:, :m]
    pb = np.stack([np.bincount(s, ec[:, j], S) for j in range(m)], 1) / np.maximum(nk, 1)[:, None]
    qb = np.stack([np.bincount(s, ex[:, j], S) for j in range(m)], 1) / np.maximum(nk, 1)[:, None]
    dc, dx = ec - pb[s], ex - qb[s]
    u = (dc[:, :, None] * dx[:, None, :]).reshape(len(c), m * m)
    return u * (nk[s] > 1)[:, None], s, nk, pb, qb


def _tile_cov(u, shape, tile=8):
    h, w = shape
    ht, wt = h // tile, w // tile
    U = u.reshape(h, w, -1)[:ht * tile, :wt * tile].reshape(ht, tile, wt, tile, -1).sum((1, 3))
    U = U.reshape(ht * wt, -1)
    return U.T @ U * (h * w) / (ht * wt * tile * tile)


def _quad(num, V):
    return float(num @ np.linalg.pinv(V) @ num)


def gcmh_test(c, x, strata, K, shape=None, tile=8):
    """Generalised CMH test (K x K tables, (K-1)^2 dof) with the same block-robust safeguard
    as cmh_test: the smaller of the model-based and the tile-based statistics is returned."""
    u, s, nk, pb, qb = _score_vectors(c, x, strata, K)
    num = u.sum(0)
    m = K - 1
    V = np.zeros((m * m, m * m))
    for k in np.flatnonzero(nk > 1):
        Vp = np.diag(pb[k]) - np.outer(pb[k], pb[k])
        Vq = np.diag(qb[k]) - np.outer(qb[k], qb[k])
        V += nk[k] ** 2 / (nk[k] - 1) * np.kron(Vp, Vq)
    stat = _quad(num, V)
    if shape is not None:
        stat = min(stat, _quad(num, _tile_cov(u, shape, tile)))
    return stat, m * m, np.nan


def pooled_shell_test(centre, vals, offsets, strata, K, shape, tile=8):
    """Joint test of several offsets (one symmetry orbit): their score vectors are summed, so
    the evidence of symmetry-equivalent neighbours is pooled.  Tile-based covariance only."""
    u = sum(_score_vectors(centre, vals[o], strata, K)[0] for o in offsets)
    return _quad(u.sum(0), _tile_cov(u, shape, tile)), (K - 1) ** 2


def discover_blanket(labels, radius=2.0, alpha=1e-3, max_size=12, metric=np.eye(2), test='cmh', K=2):
    L = np.asarray(labels).astype(np.int64)
    if K == 2:
        L = (L > 0).astype(np.int64)
    cands = candidate_offsets(radius, metric)
    r = int(np.ceil(radius))
    core_shape = _shifted(L, r, 0, 0).shape
    centre = _shifted(L, r, 0, 0).ravel()
    vals = {o: _shifted(L, r, *o).ravel() for o in cands}
    chosen, log = [], []
    strata = np.zeros_like(centre)
    while len(chosen) < max_size:
        rest = [o for o in cands if o not in chosen]
        if not rest:
            break
        tests = []
        for o in rest:
            if K > 2:
                G, dof, I = gcmh_test(centre, vals[o], strata, K, shape=core_shape)
            elif test == 'cmh':
                G, dof, I = cmh_test(centre, vals[o], strata, shape=core_shape)
            else:
                G, dof, I = cmi_gtest(centre, vals[o], strata)
            p = chi2.sf(G, max(dof, 1))
            tests.append((p, -G, o, G, dof, I))
        tests.sort()
        p, _, o, G, dof, I = tests[0]
        log.append(dict(offset=o, G=G, dof=dof, cmi=I, p=p, threshold=alpha / len(rest),
                        accepted=p < alpha / len(rest)))
        if p >= alpha / len(rest):
            break
        chosen.append(o)
        strata = strata * K + vals[o]
    # shrink phase (IAMB): drop members that are independent of the centre given the rest
    removed = True
    while removed and len(chosen) > 1:
        removed = False
        worst = None
        for o in chosen:
            st = np.zeros_like(centre)
            for q in chosen:
                if q != o:
                    st = st * K + vals[q]
            if K > 2:
                G, dof, I = gcmh_test(centre, vals[o], st, K, shape=core_shape)
            else:
                G, dof, I = (cmh_test(centre, vals[o], st, shape=core_shape) if test == 'cmh'
                             else cmi_gtest(centre, vals[o], st))
            p = chi2.sf(G, max(dof, 1))
            if worst is None or p > worst[0]:
                worst = (p, o, G)
        if worst[0] >= alpha / len(chosen):
            chosen.remove(worst[1])
            log.append(dict(offset=worst[1], G=worst[2], dof=(K - 1) ** 2, cmi=np.nan, p=worst[0],
                            threshold=alpha / (len(chosen) + 1), accepted=False, phase='shrink'))
            removed = True
    return chosen, log


def _tile_counts(labels, offsets, tile=8, K=2):
    from .codebooks import pattern_codes
    L = np.asarray(labels)
    r = max(max(abs(a), abs(b)) for a, b in offsets)
    H, W = L.shape
    codes = pattern_codes(L, offsets, K).reshape(H - 2 * r, W - 2 * r)
    P = K ** (len(offsets) + 1)
    h, w = codes.shape
    C = []
    for i in range(0, h - tile + 1, tile):
        for j in range(0, w - tile + 1, tile):
            C.append(np.bincount(codes[i:i + tile, j:j + tile].ravel(), minlength=P))
    return np.array(C, float)


def _sym_stat(n, ng):
    tot = n + ng
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(tot > 0, (n - ng) ** 2 / tot, 0.0).sum(-1)


def symmetry_test(labels, offsets, M, n_perm=2000, tile=8, seed=0, K=2):
    """Randomisation test of H0: pattern law invariant under lattice map M. Returns p-value."""
    perm = matrix_to_perm(M, offsets)
    if perm is None:
        return None
    C = _tile_counts(labels, offsets, tile, K)
    P = np.arange(C.shape[1])
    gidx = permute_code(P, perm, K)
    Cg = np.zeros_like(C)
    Cg[:, gidx] = C                                   # counts of g-transformed patterns
    D = C - Cg                                        # flipping a tile negates its row of D
    S = C + Cg
    t_obs = _sym_stat(C.sum(0), Cg.sum(0))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(C)))
    diff = signs @ D                                  # n - n_g under random tile flips
    tot = S.sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        t_null = np.where(tot > 0, diff ** 2 / tot, 0.0).sum(1)
    return (1 + (t_null >= t_obs - 1e-9).sum()) / (1 + n_perm)


def lattice_isometries(metric=np.eye(2)):
    """Integer 2x2 matrices with entries in {-1,0,1} preserving the detected lattice metric."""
    out = []
    for a, b, c, d in itertools.product([-1, 0, 1], repeat=4):
        M = np.array([[a, b], [c, d]])
        if abs(round(np.linalg.det(M))) == 1 and np.allclose(M.T @ metric @ M, metric, rtol=0.03):
            out.append(M)
    return out


def _largest_closed_subset(mats):
    key = lambda M: tuple(M.ravel())
    ident = [M for M in mats if (M == np.eye(2)).all()]
    others = [M for M in mats if not (M == np.eye(2)).all()]
    best = ident
    for k in range(len(others), 0, -1):
        for sub in itertools.combinations(others, k):
            S = ident + list(sub)
            keys = {key(M) for M in S}
            if all(key(A @ B) in keys for A in S for B in S):
                return S
    return best


def discover_symmetry(labels, offsets, metric=np.eye(2), alpha=0.05, n_perm=2000, seed=0, K=2):
    cands = [M for M in lattice_isometries(metric) if matrix_to_perm(M, offsets) is not None]
    tests = []
    n_test = max(len(cands) - 1, 1)
    for M in cands:
        if (M == np.eye(2)).all():
            tests.append(dict(M=M, p=1.0, accepted=True))
            continue
        p = symmetry_test(labels, offsets, M, n_perm=n_perm, seed=seed, K=K)
        tests.append(dict(M=M, p=p, accepted=p > alpha / n_test))
    group = _largest_closed_subset([t['M'] for t in tests if t['accepted']])
    return group, tests


def _closure(offsets, mats):
    out = {tuple(o) for o in offsets}
    for o in list(out):
        for M in mats:
            out.add(tuple(int(v) for v in M @ np.array(o)))
    return sorted(out, key=lambda o: (o[0] ** 2 + o[1] ** 2, o))


class AutoCodebook:
    """Learn (neighbourhood, symmetry) from one label array; produce a Codebook."""

    def __init__(self, radius=2.0, alpha_blanket=1e-2, alpha_sym=0.05, max_size=10,
                 force_offsets=None, force_group=None, pool_shells=False, alpha_pool=1e-2):
        """pool_shells: after the symmetry is known, test every remaining symmetry orbit of
        candidate offsets jointly (pooled evidence; detects weaker couplings)."""
        self.pool_shells, self.alpha_pool = pool_shells, alpha_pool
        self.radius, self.alpha_blanket, self.alpha_sym = radius, alpha_blanket, alpha_sym
        self.max_size = max_size
        self.force_offsets, self.force_group = force_offsets, force_group

    def fit(self, labels, metric=np.eye(2), K=None):
        labels = np.asarray(labels)
        self.K_ = K = int(K or max(2, labels.max() + 1))
        if self.force_offsets is None:
            offs, self.blanket_log_ = discover_blanket(labels, self.radius, self.alpha_blanket,
                                                       self.max_size, metric, K=K)
        else:
            offs, self.blanket_log_ = list(self.force_offsets), []
        offs = sorted(offs, key=lambda o: (o[0] ** 2 + o[1] ** 2, o))
        if not offs:     # no detectable correlation: fall back to the first coordination shell
            cands = candidate_offsets(self.radius, metric)
            d = [np.sqrt(np.array(o) @ metric @ np.array(o)) for o in cands]
            offs = [o for o, di in zip(cands, d) if di < min(d) * 1.01]
        if self.force_group is None:
            # test symmetries on the geometric hull of the blanket (closed under all lattice
            # isometries, so every candidate is testable), then close the blanket under the
            # *accepted* group only.
            hull = _closure(offs, lattice_isometries(metric))
            group, self.symmetry_log_ = discover_symmetry(labels, hull, metric, self.alpha_sym, K=K)
            offs = _closure(offs, group)
        else:
            group, self.symmetry_log_ = self.force_group, []
        self.pool_log_ = []
        if self.pool_shells:
            offs = self._pool(labels, offs, group, metric, K)
        perms = [matrix_to_perm(M, offs) for M in group]
        self.offsets_, self.group_ = offs, group
        self.codebook_ = Codebook(offs, orbit_bins(len(offs), perms, K),
                                  f'auto ({len(offs)} nbrs, |G|={len(group)})', K)
        return self.codebook_

    def orbits(self, offsets=None):
        """Partition offsets into orbits under the accepted group (the 'shells' of the codebook)."""
        offsets = self.offsets_ if offsets is None else offsets
        left, out = [tuple(o) for o in offsets], []
        while left:
            orb = sorted(set(_closure([left[0]], self.group_)) & set(left))
            out.append(orb)
            left = [o for o in left if o not in orb]
        return out

    def _pool(self, labels, offs, group, metric, K):
        L = np.asarray(labels).astype(np.int64)
        if K == 2:
            L = (L > 0).astype(np.int64)
        r = int(np.ceil(self.radius))
        shape = _shifted(L, r, 0, 0).shape
        centre = _shifted(L, r, 0, 0).ravel()
        cands = [o for o in candidate_offsets(self.radius, metric) if tuple(o) not in offs]
        vals = {o: _shifted(L, r, *o).ravel() for o in cands + list(offs)}
        self.group_ = group
        while cands:
            strata = np.zeros_like(centre)
            for q in offs:
                strata = strata * K + vals[q]
            orbs = self.orbits(cands)
            res = []
            for orb in orbs:
                stat, dof = pooled_shell_test(centre, vals, orb, strata, K, shape)
                res.append((chi2.sf(stat, dof), orb, stat))
            res.sort(key=lambda t: t[0])
            p, orb, stat = res[0]
            ok = p < self.alpha_pool / len(orbs)
            self.pool_log_.append(dict(orbit=orb, stat=stat, p=p, accepted=ok))
            if not ok:
                break
            offs = sorted(set(offs) | set(orb), key=lambda o: (o[0] ** 2 + o[1] ** 2, o))
            cands = [o for o in cands if o not in orb]
        return list(offs)
