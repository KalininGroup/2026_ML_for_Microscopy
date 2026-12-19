"""Four-quadrant BSD analysis: contrast decomposition, slopes and height.

Signals (after per-detector gain balancing on the valid area):

* ``S``  = NE + NW + SE + SW                      -> material (Z) + topography
* ``A``  = (NE - SW) / S                           -> slope along the NE axis
* ``B``  = (NW - SE) / S                           -> slope along the NW axis
* ``R``  = (NE + SW - NW - SE) / S                 -> redundancy residual; ~0 for
  an ideal symmetric detector.  Large |R| flags shadowing / edges /
  detector disagreement and is used as an uncertainty map.

Slopes are recovered three ways so that each can be benchmarked against AFM:

``geometric``  detectors assumed at 45/135/225/315 deg (uncalibrated, relative)
``pca``        principal-image decomposition (Neggers et al. 2021, as in
               sem2surface) with curl-minimising orientation (uncalibrated)
``afm_cal``    2x2 linear response (+offset, + optional cubic) fitted to AFM
               slopes on *training blocks only*, evaluated on held-out blocks

Integration: Frankot-Chellappa (FFT), DCT Poisson (Neumann boundary) and a
confidence-weighted least-squares solver that ignores unreliable pixels
(Quéau et al. 2018 style).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.fft import dctn, idctn
from scipy.sparse import diags, eye, kron, vstack
from scipy.sparse.linalg import cg

QUADS = ("NE", "NW", "SE", "SW")


def decompose(quads: dict, valid=None, low_signal_frac=0.55):
    """Gain-balanced sum / difference signals and reliability masks."""
    q = {k: np.asarray(quads[k], float) for k in QUADS}
    fin = np.all([np.isfinite(q[k]) for k in QUADS], 0)
    if valid is not None:
        fin &= valid
    gains = {k: np.median(q[k][fin]) for k in QUADS}
    g0 = np.mean(list(gains.values()))
    qn = {k: np.where(fin, q[k] * g0 / gains[k], np.nan) for k in QUADS}
    S = sum(qn.values())
    A = (qn["NE"] - qn["SW"]) / S
    B = (qn["NW"] - qn["SE"]) / S
    R = (qn["NE"] + qn["SW"] - qn["NW"] - qn["SE"]) / S
    med = np.nanmedian(S)
    reliable = fin & (S > low_signal_frac * med)
    # Data-driven redundancy residual: of the 3 independent normalised
    # differences, the principal component with the smallest variance is the
    # one that carries no slope signal for a symmetric detector.  Its
    # magnitude flags shadowing / edges / detector disagreement.  (We do NOT
    # assume which labelled combination is the redundant one: on the brass
    # data the quadrant labels turn out not to follow the image axes.)
    X = np.stack([A[reliable], B[reliable], R[reliable]], 1)
    X = X - X.mean(0)
    w, V = np.linalg.eigh(np.cov(X.T))
    v = V[:, 0]
    E = v[0] * A + v[1] * B + v[2] * R
    E = E - np.nanmedian(E[reliable])
    es = 1.4826 * np.nanmedian(np.abs(E[reliable]))
    reliable &= np.abs(E) < 5 * es
    return {"S": S, "A": A, "B": B, "R": R, "E": E, "valid": fin, "reliable": reliable,
            "gains": {k: float(gains[k] / g0) for k in QUADS},
            "pca_variances": w.tolist(), "residual_combination": v.tolist()}


def geometric_slopes(A, B):
    """Slopes (up to a common gain) for detectors on the image diagonals.

    With rows increasing downward, unit vectors are u_NE=(1,-1)/sqrt2 and
    u_NW=(-1,-1)/sqrt2 in (col,row); A ~ g.u_NE, B ~ g.u_NW.
    """
    gx = (A - B) / np.sqrt(2)
    gy = -(A + B) / np.sqrt(2)
    return gx, gy


def pca_slopes(quads: dict, valid):
    """Principal-image decomposition (Neggers et al.; sem2surface).

    Returns intensity image and two orthogonal slope components whose
    orientation is fixed by minimising the curl of the slope field.
    """
    I = np.stack([np.where(valid, quads[k], 0.0) for k in QUADS], 0)
    v = I[:, valid]
    C = v @ v.T
    U, s, _ = np.linalg.svd(C)
    A0 = np.tensordot(U[:, 0], I, 1)
    A0 = np.where(np.abs(A0) > 1e-12, A0, 1e-12)
    G1 = np.tensordot(U[:, 1], I, 1) / A0
    G2 = np.tensordot(U[:, 2], I, 1) / A0
    # curl(gx, gy) is linear in (cos th, sin th): minimise analytically
    # (same idea as sem2surface's slope-consistency orientation).
    inner = ndi.binary_erosion(valid, iterations=3)
    sm = [ndi.gaussian_filter(np.where(valid, g - np.mean(g[valid]), 0), 1) for g in (G1, G2)]
    d1y, d1x = np.gradient(sm[0])
    d2y, d2x = np.gradient(sm[1])
    best = None
    for hand in (1, -1):
        u = (d1y - hand * d2x)[inner]
        v = (-hand * d2y - d1x)[inner]
        Mx = np.array([[u @ u, u @ v], [u @ v, v @ v]])
        w, vec = np.linalg.eigh(Mx)
        if best is None or w[0] < best[0]:
            best = (w[0], np.arctan2(vec[1, 0], vec[0, 0]), hand)
    # the global sign (th vs th + pi, i.e. height vs -height) is NOT
    # identifiable from the BSD data alone; it is resolved later against a
    # reference (AFM) or by the prior that pits/scratches are depressions.
    _, th, hand = best
    gx = np.cos(th) * G1 - hand * np.sin(th) * G2
    gy = np.sin(th) * G1 + hand * np.cos(th) * G2
    return A0, gx, gy, {"angle_deg": float(np.degrees(th)), "handedness": int(hand),
                         "singular_values": s.tolist()}


# ----------------------------------------------------------------- integration
def frankot_chellappa(gx, gy, dx=1.0):
    gx = np.nan_to_num(gx)
    gy = np.nan_to_num(gy)
    H, W = gx.shape
    wx = np.fft.fftfreq(W) * 2 * np.pi
    wy = np.fft.fftfreq(H) * 2 * np.pi
    WX, WY = np.meshgrid(wx, wy)
    den = WX ** 2 + WY ** 2
    den[0, 0] = 1
    Z = (-1j * WX * np.fft.fft2(gx) - 1j * WY * np.fft.fft2(gy)) / den
    Z[0, 0] = 0
    return np.real(np.fft.ifft2(Z)) * dx


def poisson_dct(gx, gy, dx=1.0):
    """Least-squares integration with Neumann boundary (no periodic wrap)."""
    gx = np.nan_to_num(gx)
    gy = np.nan_to_num(gy)
    H, W = gx.shape
    # divergence with backward differences
    fx = np.zeros_like(gx)
    fy = np.zeros_like(gy)
    fx[:, 1:] = gx[:, 1:] - gx[:, :-1]
    fx[:, 0] = gx[:, 0]
    fy[1:, :] = gy[1:, :] - gy[:-1, :]
    fy[0, :] = gy[0, :]
    f = fx + fy
    F = dctn(f, type=2, norm="ortho")
    x = np.pi * np.arange(W) / W
    y = np.pi * np.arange(H) / H
    den = (2 * np.cos(x)[None, :] - 2) + (2 * np.cos(y)[:, None] - 2)
    den[0, 0] = 1
    Z = F / den
    Z[0, 0] = 0
    return idctn(Z, type=2, norm="ortho") * dx


def weighted_ls(gx, gy, w, dx=1.0, x0=None, maxiter=400):
    """Confidence-weighted least squares: min sum w (grad z - g)^2.

    Pixels with w=0 (inclusion interior, detector shadows, NaN borders)
    contribute no slope constraint; z is filled smoothly there.
    """
    H, W = gx.shape
    gx = np.nan_to_num(gx)
    gy = np.nan_to_num(gy)
    w = np.clip(np.nan_to_num(w), 0, None) + 1e-4  # weak regulariser keeps system PD

    def d1(n):
        return diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))

    Dx = kron(eye(H), d1(W), format="csr")
    Dy = kron(d1(H), eye(W), format="csr")
    wx = 0.5 * (w[:, 1:] + w[:, :-1]).ravel()
    wy = 0.5 * (w[1:, :] + w[:-1, :]).ravel()
    bx = 0.5 * (gx[:, 1:] + gx[:, :-1]).ravel()
    by = 0.5 * (gy[1:, :] + gy[:-1, :]).ravel()
    Ax = Dx.T @ diags(wx) @ Dx
    Ay = Dy.T @ diags(wy) @ Dy
    L = (Ax + Ay + 1e-8 * eye(H * W)).tocsr()
    rhs = Dx.T @ (wx * bx) + Dy.T @ (wy * by)
    if x0 is None:
        x0 = poisson_dct(gx, gy).ravel()
    else:
        x0 = x0.ravel() / dx
    Mdiag = L.diagonal()
    z, info = cg(L, rhs, x0=x0, maxiter=maxiter, M=diags(1.0 / Mdiag))
    return z.reshape(H, W) * dx


# ------------------------------------------------------------------ calibration
def fit_slope_model(feats, gx_ref, gy_ref, train, ridge=1e-6):
    """Fit [gx, gy] = M [features] + c on training pixels.

    `feats` is a list of signal images, normally [A, B, R]: all three
    independent normalised quadrant differences, so that the fit does not
    depend on the (unverified) physical position of each labelled quadrant.
    """
    X = np.stack([f[train] for f in feats] + [np.ones(train.sum())], 1)
    sd = X.std(0)
    sd[-1] = 1
    Xs = X / sd
    reg = ridge * np.eye(X.shape[1])
    reg[-1, -1] = 0
    XtX = Xs.T @ Xs + reg * len(X)
    cx = np.linalg.solve(XtX, Xs.T @ gx_ref[train]) / sd
    cy = np.linalg.solve(XtX, Xs.T @ gy_ref[train]) / sd
    return {"cx": cx, "cy": cy}


def apply_slope_model(model, feats):
    gx = sum(c * f for c, f in zip(model["cx"][:-1], feats)) + model["cx"][-1]
    gy = sum(c * f for c, f in zip(model["cy"][:-1], feats)) + model["cy"][-1]
    return gx, gy


def detector_azimuths(model, names=("A", "B", "R")):
    """Direction of steepest response of each difference signal.

    Azimuth is measured counter-clockwise from +x (image right) with +y
    pointing *up* the image (north), so it can be compared with the NE/NW/...
    quadrant labels.
    """
    out = {}
    for i, n in enumerate(names):
        vx, vy = model["cx"][i], model["cy"][i]
        out[n] = {"azimuth_deg": float(np.degrees(np.arctan2(-vy, vx))), "gain": float(np.hypot(vx, vy))}
    return out


# --------------------------------------------------------------------- metrics
def _block_index(shape, region, n):
    rr, cc = np.nonzero(region)
    r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    R, C = np.mgrid[0:shape[0], 0:shape[1]]
    bi = np.clip(((R - r0) * n) // max(r1 - r0, 1), 0, n - 1)
    bj = np.clip(((C - c0) * n) // max(c1 - c0, 1), 0, n - 1)
    return bi, bj


def guard_band(*labels, width=6):
    """Pixels within `width` px of any change in the given label images.

    Boundaries are found by explicit differences along rows AND columns, so a
    label that varies only vertically (block rows) is guarded as well as one
    that varies only horizontally (block columns).
    """
    edge = np.zeros(labels[0].shape, bool)
    for lab in labels:
        edge[1:, :] |= lab[1:, :] != lab[:-1, :]
        edge[:-1, :] |= lab[1:, :] != lab[:-1, :]
        edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
        edge[:, :-1] |= lab[:, 1:] != lab[:, :-1]
    return ndi.binary_dilation(edge, iterations=width) if width > 0 else edge


def block_split(shape, region, n=4, parity=0, guard=6):
    """Checkerboard of n x n blocks over the bounding box of `region`.

    Train/test pixels closer than `guard` px to any block boundary (rows and
    columns) are dropped so that smoothing kernels cannot leak across folds.
    """
    bi, bj = _block_index(shape, region, n)
    edge = guard_band(bi, bj, width=guard)
    train = ((bi + bj) % 2 == parity) & region & ~edge
    test = ((bi + bj) % 2 != parity) & region & ~edge
    return train, test


def half_split(shape, region, axis=1, parity=0, guard=6):
    """Contiguous half-field hold-out: fit on one half, score on the other.

    Harder than the checkerboard: the test half is one connected area that
    never borders a training pixel except along a single guarded line.
    """
    bi, bj = _block_index(shape, region, 2)
    half = bj if axis == 1 else bi
    edge = guard_band(half, width=guard)
    train = (half == parity) & region & ~edge
    test = (half != parity) & region & ~edge
    return train, test


def plane_design(shape, mask, order=1):
    R, C = np.mgrid[0:shape[0], 0:shape[1]]
    r = (R[mask] - shape[0] / 2) / shape[0]
    c = (C[mask] - shape[1] / 2) / shape[1]
    cols = [np.ones_like(r)]
    if order >= 1:
        cols += [r, c]
    if order >= 2:
        cols += [r * r, r * c, c * c]
    return np.stack(cols, 1)


def height_metrics(h_pred, h_ref, train, test, order=2, fit_scale=True):
    """Fit scale (optional) + polynomial background on train; score on test.

    Background removal of order 2 is applied because integrated BSD slopes
    have no reliable low-frequency content (bow/drift), and AFM processed
    data are themselves levelled.  Reported in the AFM's units (µm).
    """
    tr = train & np.isfinite(h_pred) & np.isfinite(h_ref)
    te = test & np.isfinite(h_pred) & np.isfinite(h_ref)
    P = plane_design(h_pred.shape, tr, order)
    X = np.c_[h_pred[tr], P] if fit_scale else P
    y = h_ref[tr] - (0 if fit_scale else h_pred[tr])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    Pt = plane_design(h_pred.shape, te, order)
    if fit_scale:
        pred = coef[0] * h_pred[te] + Pt @ coef[1:]
    else:
        pred = h_pred[te] + Pt @ coef
    ref = h_ref[te]
    err = pred - ref
    return {"scale": float(coef[0]) if fit_scale else 1.0,
            "mae_um": float(np.mean(np.abs(err))), "rmse_um": float(np.sqrt(np.mean(err ** 2))),
            "pearson_r": float(np.corrcoef(pred, ref)[0, 1]),
            "ref_rms_um": float(np.std(ref)), "n_test_px": int(te.sum())}


def background_only_metrics(h_ref, train, test, order=2):
    """Baseline: a quadratic background fitted to AFM on train, no BSD at all.

    Any height method must beat this to show that it adds information beyond
    the AFM-fitted levelling that the scoring itself provides.
    """
    return height_metrics(np.zeros_like(h_ref), h_ref, train, test, order, fit_scale=False)


def level(h, mask, order=2):
    """Remove a polynomial background fitted to `h` itself on `mask` (no reference used)."""
    m = mask & np.isfinite(h)
    P = plane_design(h.shape, m, order)
    c, *_ = np.linalg.lstsq(P, h[m], rcond=None)
    Pall = plane_design(h.shape, np.ones(h.shape, bool), order)
    return h - (Pall @ c).reshape(h.shape)


def reference_free_r(h_pred, h_ref, region, test, order=2):
    """Pearson r on test pixels when NOTHING is fitted to the AFM.

    Each map is levelled by its own quadratic over the region (standard AFM
    flattening, no cross-fitting); the prediction keeps its native scale and
    sign, so this is the score a user gets without any AFM in the loop.
    """
    a = level(np.where(np.isfinite(h_pred), h_pred, np.nan), region, order)
    b = level(h_ref, region, order)
    m = test & np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def slope_metrics(gx, gy, gx_ref, gy_ref, mask):
    m = mask & np.isfinite(gx) & np.isfinite(gx_ref) & np.isfinite(gy) & np.isfinite(gy_ref)
    ex = gx[m] - gx_ref[m]
    ey = gy[m] - gy_ref[m]
    ang = np.degrees(np.arctan(np.hypot(gx[m], gy[m]))) - np.degrees(np.arctan(np.hypot(gx_ref[m], gy_ref[m])))
    # angle between surface normals
    n1 = np.stack([-gx[m], -gy[m], np.ones(m.sum())], 1)
    n2 = np.stack([-gx_ref[m], -gy_ref[m], np.ones(m.sum())], 1)
    cosang = np.sum(n1 * n2, 1) / np.linalg.norm(n1, axis=1) / np.linalg.norm(n2, axis=1)
    nerr = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    return {"r_gx": float(np.corrcoef(gx[m], gx_ref[m])[0, 1]), "r_gy": float(np.corrcoef(gy[m], gy_ref[m])[0, 1]),
            "rmse_slope": float(np.sqrt(np.mean(ex ** 2 + ey ** 2) / 2)),
            "median_normal_angle_err_deg": float(np.median(nerr)),
            "p90_normal_angle_err_deg": float(np.percentile(nerr, 90)),
            "tilt_bias_deg": float(np.mean(ang)), "n_px": int(m.sum())}


def bandpass_corr(a, b, mask, bands_px=((1, 4), (4, 16), (16, 64), (64, 256))):
    """Correlation of two height maps in octave-like spatial bands (DoG)."""
    out = {}
    a0 = np.where(mask, a - np.nanmean(a[mask]), 0)
    b0 = np.where(mask, b - np.nanmean(b[mask]), 0)
    er = ndi.binary_erosion(mask, iterations=12)
    for lo, hi in bands_px:
        fa = ndi.gaussian_filter(a0, lo) - ndi.gaussian_filter(a0, hi)
        fb = ndi.gaussian_filter(b0, lo) - ndi.gaussian_filter(b0, hi)
        out[f"{lo}-{hi}px"] = float(np.corrcoef(fa[er], fb[er])[0, 1])
    return out
