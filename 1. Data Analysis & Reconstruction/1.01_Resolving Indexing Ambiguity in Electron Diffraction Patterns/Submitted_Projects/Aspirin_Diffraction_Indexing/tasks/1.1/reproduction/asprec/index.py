"""Orientation indexing of single precessed stills from the unit-cell metric.

Conventions: g_lab = hkl @ B @ U.T with B rows a*,b*,c* (A^-1); the beam is +z,
detector axes are lab x,y.  A reflection is on the Ewald sphere when
g_z = -lambda |g|^2 / 2; with precession semi-angle phi it is swept when the
excitation error |s| = |g_z + lambda |g|^2/2| <= phi |g_xy| (+ rod half-width)."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from . import geometry as G

B = G.recip_matrix()
BINV = np.linalg.inv(B)
LAM = G.LAMBDA
PHI = G.PRECESSION

GMAX_PAIR = 0.85
_HP, _GP = G.lattice_points(GMAX_PAIR)
_GPN = np.linalg.norm(_GP, axis=1)
_o = np.argsort(_GPN); _HP, _GP, _GPN = _HP[_o], _GP[_o], _GPN[_o]


def swap_rotation(op):
    """Crystal-frame proper rotation Rc that realises index operator `op` on the
    (pseudo-symmetric) lattice: op @ B @ Rc.T ~ B.  Nearest rotation by SVD."""
    M = np.linalg.inv(op @ B) @ B            # ~ Rc.T
    u, s, vt = np.linalg.svd(M)
    R = u @ vt
    assert np.linalg.det(R) > 0
    return R.T, s


def misorientation(U, V):
    return np.arccos(np.clip((np.trace(U @ V.T) - 1) / 2, -1, 1))


_EQUIV = [swap_rotation(op)[0] for op in G.OPS]
_RZ = np.diag([-1.0, -1.0, 1.0])   # Friedel-related orientation: 180 deg about the beam


def triad(v1, v2):
    e1 = v1 / np.linalg.norm(v1, axis=-1, keepdims=True)
    e3 = np.cross(v1, v2); e3 = e3 / np.maximum(np.linalg.norm(e3, axis=-1, keepdims=True), 1e-12)
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3], -1)        # columns


def lift(q):
    """Detector reciprocal vector (.., 2) -> lab 3-vector on the Ewald sphere."""
    z = -LAM * (q ** 2).sum(-1) / 2
    return np.concatenate([q, z[..., None]], -1)


def candidates(q, order, n_seed=12, rel=0.02, ab=0.004):
    """Orientation candidates from pairs of seed spots (strongest first)."""
    qn = np.linalg.norm(q, axis=1)
    seeds = [i for i in order if 0.07 < qn[i] < GMAX_PAIR * 0.97][:n_seed]
    q3 = lift(q)
    Us = []
    cand = {}
    for i in seeds:
        tol = rel * qn[i] + ab
        lo, hi = np.searchsorted(_GPN, [qn[i] - tol, qn[i] + tol])
        cand[i] = np.arange(lo, hi)
    for a in range(len(seeds)):
        for b in range(a + 1, len(seeds)):
            i, j = seeds[a], seeds[b]
            cr = q[i, 0] * q[j, 1] - q[i, 1] * q[j, 0]
            if abs(cr) < 0.25 * qn[i] * qn[j]:
                continue                       # nearly collinear: poor triad
            ci, cj = cand[i], cand[j]
            if not len(ci) or not len(cj):
                continue
            dot = _GP[ci] @ _GP[cj].T
            ok = np.abs(dot - q[i] @ q[j]) < 2 * rel * qn[i] * qn[j] + ab * (qn[i] + qn[j])
            ia, ib = np.nonzero(ok)
            if not len(ia):
                continue
            C = triad(_GP[ci[ia]], _GP[cj[ib]])
            L = triad(q3[i][None], q3[j][None])
            Us.append(L @ np.swapaxes(C, -1, -2))
    if not Us:
        return np.zeros((0, 3, 3))
    return np.concatenate(Us)


def quick_score(Us, q, tol=0.012, rod=0.004, nt=7):
    """Vectorised match count for many orientations: spots within `tol` (A^-1)
    of a lattice point that lies inside the precession band."""
    q3 = lift(q)                                         # (S,3)
    qn = np.linalg.norm(q, axis=1)
    band = PHI * qn + rod                                # (S,)
    t = np.linspace(-1, 1, nt)[None, :] * band[:, None]  # (S,T)
    pts = q3[:, None, :] + t[..., None] * np.array([0, 0, 1.0])   # (S,T,3)
    # hkl = g_lab @ U @ BINV
    h = np.einsum('stk,ckj->cstj', pts, Us) @ BINV       # (C,S,T,3)
    H = np.rint(h)
    g = (H @ B)
    g = np.einsum('cstj,ckj->cstk', g, Us)               # back to lab
    dxy = np.linalg.norm(g[..., :2] - q[None, :, None, :], axis=-1)
    s = g[..., 2] + LAM * (g ** 2).sum(-1) / 2
    inside = np.abs(s) <= band[None, :, None] * 1.0 + 1e-9
    d = np.where(inside, dxy, 9.0).min(-1)               # (C,S)
    m = d < tol
    return m.sum(1), np.where(m, d, 0).sum(1) / np.maximum(m.sum(1), 1)


def assign(U, q, rod=0.004, nt=9):
    """Best in-band integer index for each spot. Returns H, xy residual (A^-1), s."""
    q3 = lift(q); qn = np.linalg.norm(q, axis=1)
    band = PHI * qn + rod
    t = np.linspace(-1, 1, nt)[None, :] * band[:, None]
    pts = q3[:, None, :] + t[..., None] * np.array([0, 0, 1.0])
    H = np.rint(pts @ U @ BINV)
    g = H @ B @ U.T
    dxy = np.linalg.norm(g[..., :2] - q[:, None, :], axis=-1)
    s = g[..., 2] + LAM * (g ** 2).sum(-1) / 2
    pen = dxy + np.clip(np.abs(s) - band[:, None], 0, None)
    k = pen.argmin(1); r = np.arange(len(q))
    return H[r, k].astype(int), dxy[r, k], s[r, k]


def refine(U, xy, H, cal=G.CAL, fit_scale=True, fit_center=True, rod=0.004):
    """Refine orientation (+ centre shift, + isotropic scale) against spot
    positions xy (pixels relative to the nominal beam centre) for fixed H.
    The out-of-band excitation error enters as a soft restraint, which is what
    constrains the two tilt angles."""
    g0 = H @ B
    gn = np.linalg.norm(g0, axis=1)

    def model(p):
        R = Rotation.from_rotvec(p[:3]).as_matrix() @ U
        g = g0 @ R.T
        sc = np.exp(p[5]) if fit_scale else 1.0
        cx, cy = (p[3], p[4]) if fit_center else (0.0, 0.0)
        pred = g[:, :2] / (cal * sc) + np.array([cx, cy])
        s = g[:, 2] + LAM * gn ** 2 / 2
        over = np.clip(np.abs(s) - (PHI * np.linalg.norm(g[:, :2], axis=1) + rod), 0, None)
        return pred, s, over

    def fun(p):
        pred, s, over = model(p)
        return np.concatenate([(pred - xy).ravel(), over / cal])

    p0 = np.zeros(6)
    r = least_squares(fun, p0, loss='soft_l1', f_scale=1.0, x_scale=[1e-2, 1e-2, 1e-2, 1, 1, 1e-2])
    p = r.x
    if not fit_scale:
        p[5] = 0
    if not fit_center:
        p[3:5] = 0
    Un = Rotation.from_rotvec(p[:3]).as_matrix() @ U
    pred, s, over = model(p)
    return Un, p[3:5].copy(), float(np.exp(p[5])), pred, s


def index_frame(xy, inten, n_seed=12, n_keep=8, tol_px=2.0, cal=G.CAL):
    """xy: spot positions in uniform-pitch pixels relative to the beam centre.
    Returns the best solution dict or None, plus diagnostics."""
    q = xy * cal
    order = np.argsort(-inten)
    Us = candidates(q, order, n_seed=n_seed)
    diag = dict(n_spots=len(q), n_cand=len(Us))
    if len(Us) == 0:
        return None, diag
    use = order[:60]
    cnt = np.zeros(len(Us), int); res = np.zeros(len(Us))
    for a in range(0, len(Us), 2000):
        c, r = quick_score(Us[a:a + 2000], q[use], tol=tol_px * cal)
        cnt[a:a + 2000] = c; res[a:a + 2000] = r
    rank = np.lexsort((res, -cnt))
    diag['quick_counts'] = np.sort(cnt)[::-1][:50].tolist()
    diag['quick_median'] = float(np.median(cnt))
    sols = []
    tried = []
    for k in rank[:200]:
        U = Us[k]
        # skip near-duplicates of orientations already refined
        if any(np.arccos(np.clip((np.trace(U @ V.T) - 1) / 2, -1, 1)) < np.deg2rad(1.0) for V in tried):
            continue
        tried.append(U)
        if len(tried) > n_keep:
            break
        c = np.zeros(2); sc = 1.0
        Ucur = U
        for it in range(4):
            xyc = (xy - c) * sc
            H, d, s = assign(Ucur, xyc * cal)
            m = d < (tol_px if it else 1.5 * tol_px) * cal
            m &= np.abs(H).sum(1) > 0
            if m.sum() < 5:
                break
            Ucur, c, sc, pred, s = refine(Ucur, xy[m], H[m], cal=cal)
        else:
            xyc = (xy - c) * sc
            H, d, s = assign(Ucur, xyc * cal)
            m = (d < tol_px * cal) & (np.abs(H).sum(1) > 0)
            sol = dict(U=Ucur, center=c, scale=sc, H=H, match=m, resid_px=d / cal, s=s,
                       n_match=int(m.sum()), rms_px=float(np.sqrt((d[m] ** 2).mean()) / cal) if m.any() else 9.0,
                       I_match=float(inten[m].sum() / max(inten.sum(), 1e-9)))
            sols.append(sol)
    diag['n_refined'] = len(tried)
    if not sols:
        return None, diag
    sols.sort(key=lambda z: (-z['n_match'], z['rms_px']))
    best = sols[0]
    # runner-up: best refined orientation that is not the same lattice
    # orientation up to the four metric (pseudo)symmetry rotations
    alt = 0
    for z in sols[1:]:
        if min(misorientation(best['U'], F @ z['U'] @ R) for R in _EQUIV for F in (np.eye(3), _RZ)) > np.deg2rad(3.0):
            alt = max(alt, z['n_match'])
    best['runner_up'] = alt
    return best, diag


def predict(U, gmax, rod=0.004, cal=G.CAL, hg=None):
    """All reflections swept by the precession for orientation U up to gmax.
    Returns hkl, xy (px, relative to beam), s, |g|."""
    H, g = hg if hg is not None else G.lattice_points(gmax)
    gl = g @ U.T
    gn = np.linalg.norm(g, axis=1)
    s = gl[:, 2] + LAM * gn ** 2 / 2
    ok = np.abs(s) <= PHI * np.linalg.norm(gl[:, :2], axis=1) + rod
    return H[ok], gl[ok, :2] / cal, s[ok], gn[ok]
