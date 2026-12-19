"""Stage 3: final per-frame geometry, prediction and integration.

For each frame indexed in stage 2:
  1. tilt search: the two tilt angles are barely constrained by spot positions,
     so they are set by which spots are observed: maximise the sqrt(I)-weighted
     number of matched spots inside the precession band, for the orientation and
     for its Friedel-related partner (180 deg about the beam);
  2. position refinement of in-plane rotation, centre, isotropic scale and a
     symmetric traceless strain (per-frame projector distortion);
  3. prediction of every reflection swept by the precession and aperture
     photometry at the predicted position (recentred within a small radius).
No intensities, symmetry or structure information is used."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from . import geometry as G, index as IX, spots as SP

B = IX.B; LAM = IX.LAM; PHI = IX.PHI; CAL = G.CAL
ROD = 0.003            # A^-1; relrod half-width allowed beyond the precession band
PRED_ROD = 0.03        # A^-1; every reflection this close to the swept band is integrated and recorded
_T = np.deg2rad(np.arange(-4, 4.001, 0.1))
_TX, _TY = np.meshgrid(_T, _T, indexing='ij')
_YY, _XX = np.mgrid[-9:10, -9:10]
_D2 = _YY ** 2 + _XX ** 2
_ANN = (_D2 >= 49) & (_D2 <= 81)
_AANN = np.c_[np.ones(_ANN.sum()), _XX[_ANN], _YY[_ANN]]


def reunseam(xy, gain=SP.SEAM_GAIN):
    """Inverse of spots.unseam: uniform-pitch coordinates -> raw pixel coordinates."""
    d = np.asarray(xy, float) - 255.5
    inner = np.abs(d) <= gain
    return 255.5 + np.where(inner, d / gain, d - np.sign(d) * (gain - 1.0))


def excitation(U, H):
    g = H @ B @ U.T
    gn = np.linalg.norm(g, axis=1)
    return g[:, 2] + LAM * gn ** 2 / 2, gn, g


def tilt_search(U, H, w):
    """Best small tilt (rotation about lab x and y) by weighted in-band count."""
    g = H @ B @ U.T
    gn = np.linalg.norm(g, axis=1)
    gz = g[:, 2][None, None, :] + _TX[..., None] * g[:, 1] - _TY[..., None] * g[:, 0]
    s = gz + LAM * gn ** 2 / 2
    band = PHI * gn + ROD
    inside = np.abs(s) <= band
    # tie-break: prefer small normalised excitation errors
    score = (inside * w).sum(-1) - 1e-3 * (np.clip(np.abs(s) / band, 0, 3) * w).sum(-1)
    k = np.unravel_index(score.argmax(), score.shape)
    R = Rotation.from_rotvec([_TX[k], _TY[k], 0.0]).as_matrix()
    return R @ U, float(score[k]), (float(np.rad2deg(_TX[k])), float(np.rad2deg(_TY[k])))


def strain_matrix(e1, e2):
    return np.array([[1 + e1, e2], [e2, 1 - e1]])


def project(U, H, c, sc, e):
    """Predicted detector position (uniform-pitch px relative to nominal beam)."""
    g = H @ B @ U.T
    return (g[:, :2] / (CAL * sc)) @ strain_matrix(*e) + c


def refine_positions(U, xy, H, e0=(0.0, 0.0), fit_strain=True):
    """Refine in-plane rotation, centre, scale (and strain) for fixed tilt."""
    g0 = H @ B @ U.T

    def pred(p):
        cz, sz = np.cos(p[0]), np.sin(p[0])
        g = g0[:, :2] @ np.array([[cz, sz], [-sz, cz]])
        e = (p[4], p[5]) if fit_strain else e0
        return (g / (CAL * np.exp(p[3]))) @ strain_matrix(*e) + p[1:3]

    def fun(p):
        return (pred(p) - xy).ravel()

    p0 = np.zeros(6 if fit_strain else 4)
    if fit_strain:
        p0[4:6] = e0
    xs = [1e-2, 1, 1, 1e-2] + ([1e-2, 1e-2] if fit_strain else [])
    r = least_squares(fun, p0, loss='soft_l1', f_scale=1.0, x_scale=xs)
    p = r.x
    Un = Rotation.from_rotvec([0, 0, p[0]]).as_matrix() @ U
    e = (float(p[4]), float(p[5])) if fit_strain else tuple(e0)
    return Un, p[1:3].copy(), float(np.exp(p[3])), e, pred(p)


def match(U, xy, c, sc, e, tol_px=2.0):
    """Assign each spot the nearest in-band lattice point. Returns H, residual px, s, ok."""
    q = ((xy - c) @ np.linalg.inv(strain_matrix(*e))) * sc * CAL
    H, d, s = IX.assign(U, q, rod=ROD)
    gn = np.linalg.norm(H @ B, axis=1)
    pred = project(U, H, c, sc, e)
    res = np.linalg.norm(pred - xy, axis=1)
    ok = (res < tol_px) & (np.abs(s) <= PHI * gn + ROD) & (np.abs(H).sum(1) > 0)
    return H, res, s, ok


def final_geometry(U0, xy, inten, e_global=(0.0, 0.0), min_strain_spots=14):
    w = np.sqrt(np.clip(inten, 1, None))
    best = None
    for F in (np.eye(3), IX._RZ):
        U = F @ U0
        c = np.zeros(2); sc = 1.0; e = tuple(e_global)
        # loose first assignment (positions only), then alternate tilt / positions
        q = xy * CAL
        H, d, s = IX.assign(U, q, rod=4 * ROD)
        m = (d < 2.5 * CAL) & (np.abs(H).sum(1) > 0)
        ok = m
        for it in range(3):
            if m.sum() < 5:
                break
            U, tscore, tilt = tilt_search(U, H[m], w[m])
            fs = m.sum() >= min_strain_spots
            U, c, sc, e, _ = refine_positions(U, xy[m], H[m], e0=e if fs else e_global, fit_strain=fs)
            H, res, s, ok = match(U, xy, c, sc, e)
            # spots used for the next round: position match, any excitation error
            m = (res < 2.0) & (np.abs(H).sum(1) > 0)
        if m.sum() < 5:
            continue
        sol = dict(U=U, center=c, scale=sc, strain=e, H=H, resid_px=res, s=s, inband=ok, posmatch=m,
                   n_inband=int(ok.sum()), n_pos=int(m.sum()),
                   w_inband=float((w * ok).sum() / w.sum()),
                   rms_px=float(np.sqrt((res[ok] ** 2).mean())) if ok.any() else 9.0)
        if best is None or (sol['n_inband'], sol['w_inband']) > (best['n_inband'], best['w_inband']):
            best = sol
    return best


def photometry(a, x, y, recenter=2.0, rad2=20.0):
    """Aperture photometry at raw pixel position (x, y) on flat-fielded image a.
    Plane background from the 7-9 px annulus; optional recentring limited to
    `recenter` px.  Returns net, sigma, dx, dy, peak, bg or None near the edge."""
    j0, i0 = int(round(x)), int(round(y))
    if not (10 <= i0 < 502 and 10 <= j0 < 502):
        return None
    win = a[i0 - 9:i0 + 10, j0 - 9:j0 + 10]
    v = win[_ANN]
    keep = np.ones(len(v), bool)
    for _ in range(2):
        coef = np.linalg.lstsq(_AANN[keep], v[keep], rcond=None)[0]
        rr = v - _AANN @ coef
        bs = 1.4826 * np.median(np.abs(rr[keep])) + 1e-6
        keep = np.abs(rr) < 3 * bs
        if keep.sum() < 20:
            keep[:] = True; break
    w = win - (coef[0] + coef[1] * _XX + coef[2] * _YY)
    fx, fy = x - j0, y - i0
    cx, cy = fx, fy
    if recenter > 0:
        for _ in range(6):
            u = w * np.exp(-((_YY - cy) ** 2 + (_XX - cx) ** 2) / (2 * 2.0 ** 2))
            s = u.sum()
            if s <= 3 * bs:
                cx, cy = fx, fy
                break
            cx += 1.5 * (u * (_XX - cx)).sum() / s; cy += 1.5 * (u * (_YY - cy)).sum() / s
            r = np.hypot(cx - fx, cy - fy)
            if r > recenter:
                cx = fx + (cx - fx) * recenter / r; cy = fy + (cy - fy) * recenter / r
    ap = ((_YY - cy) ** 2 + (_XX - cx) ** 2) <= rad2
    n = ap.sum()
    net = w[ap].sum()
    var = n * bs ** 2 * (1 + n / keep.sum())
    return net, np.sqrt(var), cx - fx, cy - fy, float(w[ap].max()), float(coef[0]), bs


def integrate_frame(path, beam_raw, sol, gmax=1.25, hg=None, rod=None):
    """Predict and integrate. Returns structured rows per predicted reflection."""
    a = SP.flatfield(SP.load(path))
    H, xyp, s, gn = IX.predict(sol['U'], gmax, rod=ROD if rod is None else rod, hg=hg)
    P = project(sol['U'], H, sol['center'], sol['scale'], sol['strain'])
    raw = reunseam(P + SP.unseam(np.array(beam_raw)))
    rows = []
    for h, (x, y), si, gi in zip(H, raw, s, gn):
        if gi * 1.0 < 0.06:          # inside the direct-beam halo
            continue
        ph = photometry(a, x, y)
        if ph is None:
            continue
        seam = min(abs(x - 255.5), abs(y - 255.5)) < 6.0
        rows.append((h[0], h[1], h[2], ph[0], ph[1], x, y, ph[2], ph[3], si, gi, ph[4], ph[5], ph[6], seam))
    return np.array(rows, float).reshape(-1, 15)
