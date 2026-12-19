# Ball model for S2 tin balls (flat substrate with spheres resting on it), from the aBSD sum image and shading.
# Written by Claude in a Console session for Petar, Task G, I and J, 2026-12-16. Copied unchanged from console_work/g_code/g_est.py.
"""Task G estimator (truth-free): tin-ball heights from a focus height map plus one set of 4 aBSD segment images.

    estimate(hs, conf, absd4, px_um, P) -> height map (um), info

Steps: (1) aBSD signals: sum image and normalised difference signals; (2) ball mask from the sum image (balls are bright);
(3) substrate = robust plane through the focus heights outside the balls; (4) discs packed greedily into the mask
(largest inscribed disc first), each a full sphere resting on the substrate: z = sub + R + sqrt(R^2 - d^2);
(5) optional: outside the discs keep a fraction of the focus detail. No truth anywhere in this file."""
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter

P0 = dict(sg=1.5, thr_f=0.5, lo_pct=20, hi_pct=98, open_r=1, rmin_px=3.0, r_scale=1.0, r_add_px=0.0, max_balls=6000,
          sub="plane", tilt_min_um=0.15, sub_keep=0.0, sub_smooth=0.0,
          refine=True, ref_min_px=6.0, ref_sg=1.0, ref_lo=0.6, ref_hi=1.35, ref_pad=4.0, ref_trim_px=1.5, ref_min_frac=0.35,
          ref_add_px=0.0, ref_weak=0.35, ref_first=0.5, register=True, reg_sg=1.5, reg_max_px=8.0,
          cut=True, cut_min_px=12.0, cut_cal_min_px=25.0, cut_rho_min=0.3, cut_min_n=150, cut_max_scale=40.0, cut_win=4.0, drop_inside=True, cap=True, cut_v2=False, cut_contour=False, contour_span=25.0, contour_add_px=0.0, cut_ramp=False, ramp_diag=False, cut_rim=True, cut_arc=False, cut_arc_span=50.0, cap_spread_deg=60.0, cap_max_err=0.03, limb_edge_px=4.0)


def signals(absd4, sg):
    a, b, c, d = (gaussian_filter(x.astype(np.float32), sg) for x in absd4); tot = a + b + c + d + 1e-3
    sx = (a + d - b - c) / tot; sy = (a + b - c - d) / tot
    return tot, sx - np.median(sx), sy - np.median(sy)


def ball_mask(tot, P):
    lo, hi = np.percentile(tot, [P["lo_pct"], P["hi_pct"]]); m = tot > lo + P["thr_f"] * (hi - lo)
    if P["open_r"] > 0: m = ndi.binary_opening(m, structure=ndi.generate_binary_structure(2, 1), iterations=int(P["open_r"]))
    return m


def robust_plane(h, m, iters=4):
    yy, xx = np.mgrid[:h.shape[0], :h.shape[1]]; sel = m.copy(); sel[::1] = sel[::1]
    x, y, z = xx[m][::37].astype(float), yy[m][::37].astype(float), h[m][::37].astype(float); w = np.ones(len(z), bool)
    for _ in range(iters):
        co = np.linalg.lstsq(np.column_stack([x[w], y[w], np.ones(w.sum())]), z[w], rcond=None)[0]
        r = z - (co[0] * x + co[1] * y + co[2]); s = 1.4826 * np.median(np.abs(r[w] - np.median(r[w]))) + 1e-9; w = np.abs(r - np.median(r[w])) < 2.5 * s
    return (co[0] * xx + co[1] * yy + co[2]).astype(np.float32), co


def pack_discs(mask, rmin_px, max_balls):
    """Greedy largest-inscribed-disc packing. Returns rows (cy, cx, r_px)."""
    dt = ndi.distance_transform_edt(mask); m = mask.copy(); out = []; H, W = mask.shape
    # A full argmax per disc costs seconds on a 2048 x 1536 frame, so keep the maximum of every B x B tile and redo only
    # the tiles a disc touched. Ties go to the first pixel in row order, as np.argmax does.
    B = 64; ny, nx = -(-H // B), -(-W // B); top = np.zeros((ny, nx)); at = np.zeros((ny, nx), np.int64)

    def rescan(y0, y1, x0, x1):
        for ty in range(y0 // B, (y1 - 1) // B + 1):
            for tx in range(x0 // B, (x1 - 1) // B + 1):
                tile = dt[ty * B:(ty + 1) * B, tx * B:(tx + 1) * B]; k = int(tile.argmax()); yy, xx = divmod(k, tile.shape[1])
                top[ty, tx] = tile[yy, xx]; at[ty, tx] = (ty * B + yy) * W + tx * B + xx

    rescan(0, H, 0, W)
    # process by decreasing radius with local updates of the distance transform
    for _ in range(max_balls):
        r = float(top.max()); i = int(at[top == r].min())
        if r < rmin_px: break
        cy, cx = divmod(i, W); out.append((cy, cx, r)); pad = int(2 * r + 4)
        y0, y1, x0, x1 = max(cy - pad, 0), min(cy + pad + 1, H), max(cx - pad, 0), min(cx + pad + 1, W)
        yy, xx = np.mgrid[y0:y1, x0:x1]; m[y0:y1, x0:x1][np.hypot(yy - cy, xx - cx) <= r] = False
        sub = m[y0:y1, x0:x1]; dt[y0:y1, x0:x1] = np.minimum(dt[y0:y1, x0:x1], ndi.distance_transform_edt(sub)) if sub.any() else 0
        rescan(y0, y1, x0, x1)
    return out


def _circle_once(T, cy, cx, r, P, lo, hi, mode):
    """One edge search along rays from (cy, cx) and a robust circle fit. Returns (fy, fx, fr) or None."""
    from scipy.ndimage import map_coordinates
    H, W = T.shape; n = int(np.clip(2 * np.pi * r / 2.0, 24, 240)); th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = np.arange(max(lo * r, 1.0), hi * r + P["ref_pad"], 0.5)
    Y = cy + np.outer(np.sin(th), rr); X = cx + np.outer(np.cos(th), rr)
    inside = (Y >= 0) & (Y <= H - 1) & (X >= 0) & (X <= W - 1)
    V = map_coordinates(T, [Y, X], order=1, mode="nearest"); D = np.gradient(V, axis=1) / 0.5
    D = np.where(inside, D, 0.0); ii = np.arange(n)
    if mode == "first":                                    # first strong descent going outward (ignores neighbours further out)
        first = np.argmax(D[:, 1:-1] < P["ref_first"] * D[:, 1:-1].min(axis=1, keepdims=True), axis=1) + 1
        win = np.clip(first[:, None] + np.arange(-2, 7)[None], 1, D.shape[1] - 2); k = win[ii, np.argmin(D[ii[:, None], win], axis=1)]
    else: k = np.argmin(D[:, 1:-1], axis=1) + 1
    a, b, c = D[ii, k - 1], D[ii, k], D[ii, k + 1]; den = a - 2 * b + c; off = np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / np.where(np.abs(den) > 1e-9, den, 1), 0.0)
    re = rr[k] + np.clip(off, -1, 1) * 0.5; strength = -b
    ok = inside[ii, k] & inside[ii, np.minimum(k + 2, len(rr) - 1)] & (strength > P["ref_weak"] * np.median(strength[inside[ii, k]]) if inside[ii, k].any() else False)
    py, pxx = cy + re * np.sin(th), cx + re * np.cos(th); w = ok.copy(); fit = None
    for it in range(8):
        if w.sum() < max(8, P["ref_min_frac"] * n): return None
        A = np.column_stack([2 * pxx[w], 2 * py[w], np.ones(w.sum())]); bb = pxx[w] ** 2 + py[w] ** 2
        sol = np.linalg.lstsq(A, bb, rcond=None)[0]; fx, fy = sol[0], sol[1]; fr = np.sqrt(max(sol[2] + fx * fx + fy * fy, 1e-9))
        res = np.hypot(pxx - fx, py - fy) - fr; fit = (fy, fx, fr)
        mad = 1.4826 * np.median(np.abs(res[w] - np.median(res[w])))                # loose trimming first, then down to ref_trim_px
        w2 = ok & (np.abs(res - np.median(res[w])) < max(P["ref_trim_px"], 2.5 * mad if it < 5 else 0.0))
        if (w2 == w).all() and it >= 5: break
        w = w2
    return fit


def refine_discs(tot, discs, P):
    """Sub-pixel circle per disc from the edge of the aBSD sum image: along rays from the packed centre, the edge is the
    steepest descent of the (lightly smoothed) sum; robust algebraic circle fit with trimming. Rays that leave the image
    or have a weak edge (another ball touches there) are dropped, so balls cut by the border are fitted from their arc.
    A second pass repeats the search from the fitted centre in a narrow band. Returns rows (cy, cx, r, refined_flag)."""
    T = gaussian_filter(tot, P["ref_sg"]) if P["ref_sg"] > 0 else tot; out = []
    good = lambda f, cy, cx, r: f is not None and (0.75 * r <= f[2] <= 2.5 * r) and np.hypot(f[0] - cy, f[1] - cx) <= max(0.35 * r, f[2] - 0.6 * r + 2)
    for cy, cx, r in discs:
        if r < P["ref_min_px"]: out.append((float(cy), float(cx), r + P["r_add_px"], False)); continue
        f = _circle_once(T, cy, cx, r, P, P["ref_lo"], P["ref_hi"], "first")
        if not good(f, cy, cx, r): f = _circle_once(T, cy, cx, r, P, P["ref_lo"], P["ref_hi"], "global")
        if not good(f, cy, cx, r): out.append((float(cy), float(cx), r + P["r_add_px"], False)); continue
        f2 = _circle_once(T, f[0], f[1], f[2], P, 0.85, 1.15, "first")
        if f2 is not None and abs(f2[2] - f[2]) < 0.1 * f[2] + 2 and np.hypot(f2[0] - f[0], f2[1] - f[1]) < 0.1 * f[2] + 2: f = f2
        out.append((f[0], f[1], f[2] + P["ref_add_px"], True))
    return out


def render(shape, base, discs, px_um):
    """Substrate (base) plus full spheres resting on it: z = base(centre) + R + sqrt(R^2 - d^2), maximum where they overlap."""
    out = base.astype(np.float32).copy(); H, W = shape
    for row in discs:
        cy, cx, Rp = row[0], row[1], row[2]; R = Rp * px_um; pad = int(Rp + 2); iy, ix = int(round(cy)), int(round(cx))
        y0, y1, x0, x1 = max(iy - pad, 0), min(iy + pad + 1, H), max(ix - pad, 0), min(ix + pad + 1, W)
        if y1 <= y0 or x1 <= x0: continue
        yy, xx = np.mgrid[y0:y1, x0:x1]; d2 = ((yy - cy) ** 2 + (xx - cx) ** 2) * px_um ** 2; ins = d2 <= R * R
        z = base[min(max(iy, 0), H - 1), min(max(ix, 0), W - 1)] + R + np.sqrt(np.maximum(R * R - d2, 0)); o = out[y0:y1, x0:x1]; o[ins] = np.maximum(o[ins], z[ins])
    return out


def selfcal(tot, sx, sy, discs, P):
    """Shading self-calibration on the fully visible fitted balls (no truth: a sphere's normal at a pixel is (x - c) / R).
    Returns dict(M (3x2: n_lin = [sx, sy, 1] @ M), resp (table of the radial response at rho_grid), rho_grid, n_pix) or None."""
    H, W = tot.shape; S, N, RHO, LR, LT, cen = [], [], [], [], [], []
    for cy, cx, R, fl in discs:
        if not fl or R < P["cut_cal_min_px"] or cy - R < 2 or cx - R < 2 or cy + R > H - 3 or cx + R > W - 3: continue
        y0, y1, x0, x1 = int(cy - R), int(cy + R) + 1, int(cx - R), int(cx + R) + 1; yy, xx = np.mgrid[y0:y1:2, x0:x1:2]
        ny, nx = (yy - cy) / R, (xx - cx) / R; rho = np.hypot(nx, ny); m = rho < 0.98; t = tot[y0:y1:2, x0:x1:2]
        S.append(np.column_stack([sx[y0:y1:2, x0:x1:2][m], sy[y0:y1:2, x0:x1:2][m]])); N.append(np.column_stack([nx[m], ny[m]])); RHO.append(rho[m])
        if (rho < 0.3).sum() > 5: cen.append(float(np.median(t[rho < 0.3]))); kl = (1 - rho) * R >= P["limb_edge_px"]; LR.append(rho[kl]); LT.append(t[kl] / cen[-1])   # away from the blurred rim, relative to the ball's own centre
    if not S or sum(len(r) for r in RHO) < 5000 or len(cen) < 3: return None
    cen_b = cen; S, N, RHO = np.concatenate(S), np.concatenate(N), np.concatenate(RHO); k = RHO < 0.6
    M = np.linalg.lstsq(np.column_stack([S[k], np.ones(k.sum())]), N[k], rcond=None)[0]
    nl = np.column_stack([S, np.ones(len(S))]) @ M; rad = np.hypot(nl[:, 0], nl[:, 1])
    grid = np.linspace(0.0, 0.98, 29); cen = 0.5 * (grid[:-1] + grid[1:]); idx = np.digitize(RHO, grid) - 1
    resp = np.array([np.median(rad[idx == i]) if (idx == i).sum() > 30 else np.nan for i in range(len(cen))])
    ok = np.isfinite(resp); resp = np.interp(cen, cen[ok], resp[ok]); resp = np.maximum.accumulate(resp)              # monotone
    hi = float(np.median(cen_b)); LR, LT = np.concatenate(LR), np.concatenate(LT); lg = np.linspace(0, 1.0, 51); lc = 0.5 * (lg[:-1] + lg[1:]); li = np.digitize(LR, lg) - 1
    limb = np.array([np.median(LT[li == i]) if (li == i).sum() > 40 else np.nan for i in range(50)]); okl = np.where(np.isfinite(limb))[0]
    last = okl[-1]; sl = (limb[last] - limb[okl[-3]]) / (lc[last] - lc[okl[-3]]) if len(okl) > 3 else 0.0                 # extrapolate linearly beyond the last calibrated bin
    limb = np.where(np.arange(50) > last, limb[last] + sl * (lc - lc[last]), np.interp(lc, lc[okl], limb[okl]))
    return dict(M=M, resp=resp, rho_grid=cen, n_pix=int(len(RHO)), hi=hi, limb=limb, limb_rho=lc, hi_sd=float(np.std(cen_b) / hi), n_balls=len(cen_b))


def normals(sx, sy, cal):
    """Per-pixel horizontal normal components (nx, ny) from the calibrated shading; |n| = rho from the response table."""
    nlx = sx * cal["M"][0, 0] + sy * cal["M"][1, 0] + cal["M"][2, 0]; nly = sx * cal["M"][0, 1] + sy * cal["M"][1, 1] + cal["M"][2, 1]
    rad = np.hypot(nlx, nly); r = cal["resp"] + np.arange(len(cal["resp"])) * 1e-9; rho = np.interp(rad, r, cal["rho_grid"], left=0.0, right=0.99)
    f = rho / np.maximum(rad, 1e-6); return (nlx * f).astype(np.float32), (nly * f).astype(np.float32), rho.astype(np.float32)


def fit_cut_ball(mask, nx, ny, rho, cy, cx, r, P):
    """Ball with only a small part inside the image (no usable rim arc): the centre is where the normal lines of its
    visible pixels meet (direction of the calibrated shading only; the magnitude saturates near the limb), and the
    radius is the distance from that centre to the far edge of the visible part. Returns (cy, cx, R, n_inliers) or None."""
    H, W = mask.shape; w = int(P["cut_win"] * r + 10); y0, y1, x0, x1 = max(int(cy) - w, 0), min(int(cy) + w + 1, H), max(int(cx) - w, 0), min(int(cx) + w + 1, W)
    lab, n = ndi.label(mask[y0:y1, x0:x1]); l0 = lab[min(max(int(cy) - y0, 0), y1 - y0 - 1), min(max(int(cx) - x0, 0), x1 - x0 - 1)]
    if l0 == 0: return None
    comp = ndi.binary_erosion(lab == l0, iterations=2); m = comp & (rho[y0:y1, x0:x1] > P["cut_rho_min"])
    if m.sum() < P["cut_min_n"]: return None
    yy, xx = np.mgrid[y0:y1, x0:x1]; X = np.column_stack([xx[m], yy[m]]).astype(float); U = np.column_stack([nx[y0:y1, x0:x1][m], ny[y0:y1, x0:x1][m]]).astype(float)
    U /= np.maximum(np.hypot(U[:, 0], U[:, 1]), 1e-6)[:, None]; wgt = np.ones(len(X), bool); c = None
    for _ in range(8):
        A = np.column_stack([U[wgt, 1], -U[wgt, 0]]); b = U[wgt, 1] * X[wgt, 0] - U[wgt, 0] * X[wgt, 1]
        c = np.linalg.lstsq(A, b, rcond=None)[0]; d = X - c; dist = np.hypot(d[:, 0], d[:, 1]) + 1e-6
        ang = np.abs(np.arcsin(np.clip((U[:, 1] * d[:, 0] - U[:, 0] * d[:, 1]) / dist, -1, 1))); out_side = (d * U).sum(1) > 0
        w2 = (ang < max(2.5 * 1.4826 * np.median(ang[wgt]), 0.08)) & out_side
        if w2.sum() < P["cut_min_n"]: return None
        if (w2 == wgt).all(): break
        wgt = w2
    dist = np.hypot(*(X[wgt] - c).T); R = float(np.percentile(dist, 97) + 2.5)                 # far edge (+ erosion and threshold margin)
    spread = float(np.degrees(np.ptp(np.unwrap(np.sort(np.arctan2(U[wgt, 1], U[wgt, 0]))))))
    if not (r * 0.9 <= R <= P["cut_max_scale"] * r): return None
    return float(c[1]), float(c[0]), R, int(wgt.sum()), spread


def fit_ramp(mask, nx, ny, rho, cy, cx, r, P, rho_lo=0.15, rho_hi=0.85):
    """Ball mostly outside the image, from the full shading ramp: on a sphere the horizontal normal is n = (x - c) / R,
    so x = c + R n is linear in the centre c and the radius R (two equations per pixel, three unknowns). Uses the
    calibrated normal with its magnitude (only where the response is not saturated, rho_lo < |n| < rho_hi), with
    iterative trimming. Returns (cy, cx, R, n_inliers, rms_px) or None."""
    H, W = mask.shape; w = int(P["cut_win"] * r + 10); y0, y1, x0, x1 = max(int(cy) - w, 0), min(int(cy) + w + 1, H), max(int(cx) - w, 0), min(int(cx) + w + 1, W)
    lab, n = ndi.label(mask[y0:y1, x0:x1]); l0 = lab[min(max(int(cy) - y0, 0), y1 - y0 - 1), min(max(int(cx) - x0, 0), x1 - x0 - 1)]
    if l0 == 0: return None
    rh = rho[y0:y1, x0:x1]; m = ndi.binary_erosion(lab == l0, iterations=2) & (rh > rho_lo) & (rh < rho_hi)
    if m.sum() < P["cut_min_n"]: return None
    yy, xx = np.mgrid[y0:y1, x0:x1]; X = np.column_stack([xx[m], yy[m]]).astype(float); N = np.column_stack([nx[y0:y1, x0:x1][m], ny[y0:y1, x0:x1][m]]).astype(float)
    if len(X) > 60000: sel = np.arange(0, len(X), len(X) // 60000 + 1); X, N = X[sel], N[sel]
    wg = np.ones(len(X), bool); sol = None
    for _ in range(8):
        k = wg.sum(); A = np.zeros((2 * k, 3)); A[:k, 0] = 1; A[:k, 2] = N[wg, 0]; A[k:, 1] = 1; A[k:, 2] = N[wg, 1]; sol = np.linalg.lstsq(A, np.r_[X[wg, 0], X[wg, 1]], rcond=None)[0]
        res = np.hypot(X[:, 0] - sol[0] - sol[2] * N[:, 0], X[:, 1] - sol[1] - sol[2] * N[:, 1]); w2 = res < max(2.5 * 1.4826 * np.median(res[wg]), 2.0)
        if w2.sum() < P["cut_min_n"]: return None
        if (w2 == wg).all(): break
        wg = w2
    if sol[2] <= 0: return None
    return float(sol[1]), float(sol[0]), float(sol[2]), int(wg.sum()), float(np.sqrt(np.mean(res[wg] ** 2)))


def fit_cap_limb(tot, mask, nx, ny, rho, cal, cy, cx, r, P):
    """Ball of which only a small cap at the limb is inside the image: radius from the limb darkening of the aBSD sum
    (curve self-calibrated on the capture's full balls). The centre lies on the line through the cap's apex (far edge of
    the visible part) along the mean normal direction; R is searched on a grid. Validated without truth on artificial
    caps cut from full balls (g_cap.py): R within about -25 / +30 %. Returns (cy, cx, R, err) or None."""
    H, W = mask.shape; w = int(P["cut_win"] * r + 10); y0, y1, x0, x1 = max(int(cy) - w, 0), min(int(cy) + w + 1, H), max(int(cx) - w, 0), min(int(cx) + w + 1, W)
    lab, n = ndi.label(mask[y0:y1, x0:x1]); l0 = lab[min(max(int(cy) - y0, 0), y1 - y0 - 1), min(max(int(cx) - x0, 0), x1 - x0 - 1)]
    if l0 == 0: return None
    comp = lab == l0; core = ndi.binary_erosion(comp, iterations=3)
    if core.sum() < P["cut_min_n"]: return None
    yy, xx = np.mgrid[y0:y1, x0:x1]; U = np.array([np.median(nx[y0:y1, x0:x1][core]), np.median(ny[y0:y1, x0:x1][core])]); nrm = np.hypot(*U)
    if nrm < 0.3: return None                                           # no clear outward direction: not a limb cap
    U /= nrm; X = np.column_stack([xx[core], yy[core]]).astype(float); t = tot[y0:y1, x0:x1][core] / cal["hi"]
    sall = xx[comp] * U[0] + yy[comp] * U[1]; s_max = np.percentile(sall, 99.5) + 0.5                  # rim position along U
    s = X @ U; lat = X - np.outer(s, U); lat0 = lat[np.argsort(s)[-max(5, len(s) // 50):]].mean(0); apex = lat0 + s_max * U
    best = None; errs = []
    for R in np.geomspace(max(r, 8.0), P["cut_max_scale"] * r, 90):
        c = apex - R * U; rh = np.hypot(*(X - c).T) / R; ok = rh < 1 - P["limb_edge_px"] / R
        if ok.sum() < 50: errs.append(np.inf); continue
        e = float(np.median(np.abs(t[ok] - np.interp(rh[ok], cal["limb_rho"], cal["limb"])))); errs.append(e)
        if best is None or e < best[0]: best = (e, R, c)
    if best is None or best[0] > P["cap_max_err"]: return None
    return float(best[2][1]), float(best[2][0]), float(best[1]), best[0]


def rim_radius(tot, cy, cx, R0, lo=0.6, hi=1.3, min_n=30):
    """Radius of a border-cut ball with a known centre: the steepest descent of the ring-median profile of the aBSD sum
    (median over the visible part of each 1 px ring, so neighbouring balls on part of the ring do not matter)."""
    H, W = tot.shape; y0, y1, x0, x1 = max(int(cy - hi * R0), 0), min(int(cy + hi * R0) + 2, H), max(int(cx - hi * R0), 0), min(int(cx + hi * R0) + 2, W)
    if y1 - y0 < 3 or x1 - x0 < 3: return R0
    yy, xx = np.mgrid[y0:y1, x0:x1]; d = np.hypot(yy - cy, xx - cx); m = (d >= lo * R0) & (d < hi * R0)
    if m.sum() < 20 * min_n: return R0
    b = (d[m] - lo * R0).astype(int); t = tot[y0:y1, x0:x1][m]; nb = int((hi - lo) * R0) + 1; order = np.argsort(b, kind="stable"); bs, ts = b[order], t[order]
    st = np.searchsorted(bs, np.arange(nb)); en = np.searchsorted(bs, np.arange(nb), side="right"); prof = np.array([np.median(ts[a:e]) if e - a >= min_n else np.nan for a, e in zip(st, en)])
    ok = np.isfinite(prof)
    if ok.sum() < 0.6 * nb: return R0
    prof = np.interp(np.arange(nb), np.flatnonzero(ok), prof[ok]); g = np.gradient(gaussian_filter(prof, 2.0)); k = int(np.argmin(g))
    if k < 2 or k > nb - 3 or g[k] >= 0: return R0
    den = g[k - 1] - 2 * g[k] + g[k + 1]; return float(lo * R0 + k + 0.5 + (0.5 * (g[k - 1] - g[k + 1]) / den if den > 0 else 0.0))


def rim_arc_fit(tot_s, cy, cx, R0, lo=0.8, hi=1.2, min_pts=40, min_span_deg=50.0):
    """Border-cut ball with a visible rim arc: rim points on rays from the current centre (steepest descent of the
    smoothed aBSD sum between lo R0 and hi R0, only rays whose whole segment is inside the image), then a trimmed
    algebraic circle fit. Returns (cy, cx, R, n, span_deg) or None."""
    from scipy.ndimage import map_coordinates
    H, W = tot_s.shape; na = int(min(max(2 * np.pi * R0 / 2.0, 90), 1440)); th = np.linspace(0, 2 * np.pi, na, endpoint=False); rr = np.arange(lo * R0, hi * R0, 0.5)
    if len(rr) < 8: return None
    Y = cy + np.outer(np.sin(th), rr); X = cx + np.outer(np.cos(th), rr); inside = ((Y >= 1) & (Y <= H - 2) & (X >= 1) & (X <= W - 2)).all(1)
    if inside.sum() < min_pts: return None
    prof = map_coordinates(tot_s, [Y[inside], X[inside]], order=1); g = np.gradient(gaussian_filter(prof, (0, 2.0)), axis=1); k = np.argmin(g, 1); gm = g[np.arange(len(k)), k]
    ok = (k > 1) & (k < len(rr) - 2) & (gm < 0.4 * np.median(gm)); t = th[inside][ok]
    if ok.sum() < min_pts: return None
    py = cy + np.sin(t) * rr[k[ok]]; pxx = cx + np.cos(t) * rr[k[ok]]; w = np.ones(len(t), bool)
    for _ in range(6):
        A = np.column_stack([2 * pxx[w], 2 * py[w], np.ones(w.sum())]); b = pxx[w] ** 2 + py[w] ** 2; c = np.linalg.lstsq(A, b, rcond=None)[0]; R = np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 1e-9))
        res = np.hypot(pxx - c[0], py - c[1]) - R; w2 = np.abs(res) < max(2.5 * 1.4826 * np.median(np.abs(res[w])), 1.0)
        if w2.sum() < min_pts: return None
        if (w2 == w).all(): break
        w = w2
    ang = np.sort(np.arctan2(py[w] - c[1], pxx[w] - c[0])); gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi]); span = float(np.degrees(2 * np.pi - gaps.max()))
    if span < min_span_deg: return None
    return float(c[1]), float(c[0]), float(R), int(w.sum()), span


def fit_rim_contour(mask, cy, cx, R0, seed_yx, win=0.4, min_pts=60, min_span_deg=25.0, max_rms=1.5):
    """Border-cut ball from its visible rim: outer boundary pixels of the ball's own mask component (the component that
    contains the packed disc; background outside along the radius; not on the image border) near the current circle,
    then a trimmed algebraic circle fit. A rim arc of 30 deg or more fixes the centre independently of the shading,
    whose small offset error moves the centre of a large ball by R x error. Returns (cy, cx, R, n, span_deg, rms_px) or None."""
    H, W = mask.shape; m = max(win * R0, 6.0); y0, y1, x0, x1 = max(int(cy - R0 - m) - 4, 0), min(int(cy + R0 + m) + 5, H), max(int(cx - R0 - m) - 4, 0), min(int(cx + R0 + m) + 5, W)
    sy_, sx_ = int(min(max(seed_yx[0], 0), H - 1)), int(min(max(seed_yx[1], 0), W - 1))
    if not (y0 <= sy_ < y1 and x0 <= sx_ < x1) or y1 - y0 < 8 or x1 - x0 < 8: return None
    lab, nl = ndi.label(mask[y0:y1, x0:x1]); l0 = lab[sy_ - y0, sx_ - x0]
    if l0 == 0: return None
    comp = lab == l0; bd = comp & ~ndi.binary_erosion(comp); yy, xx = np.nonzero(bd); yy = yy + y0; xx = xx + x0
    k = (yy >= 3) & (yy < H - 3) & (xx >= 3) & (xx < W - 3); yy, xx = yy[k], xx[k]; d = np.hypot(yy - cy, xx - cx); k = (np.abs(d - R0) < m) & (d > 1); yy, xx, d = yy[k], xx[k], d[k]
    if len(yy) < min_pts: return None
    uy, ux = (yy - cy) / d, (xx - cx) / d; cl = lambda v, n: np.clip(np.round(v).astype(int), 0, n - 1)
    k = ~mask[cl(yy + 3 * uy, H), cl(xx + 3 * ux, W)] & mask[cl(yy - 3 * uy, H), cl(xx - 3 * ux, W)]; py, pxx = yy[k].astype(float), xx[k].astype(float)
    if len(py) < min_pts: return None
    n0 = len(py); w = np.ones(n0, bool); c = None
    for _ in range(12):
        A = np.column_stack([2 * pxx[w], 2 * py[w], np.ones(w.sum())]); c = np.linalg.lstsq(A, pxx[w] ** 2 + py[w] ** 2, rcond=None)[0]; R = np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 1e-9))
        res = np.hypot(pxx - c[0], py - c[1]) - R; w2 = np.abs(res) < max(2.5 * 1.4826 * np.median(np.abs(res[w])), 1.0)
        if w2.sum() < min_pts: return None
        if (w2 == w).all(): break
        w = w2
    ang = np.sort(np.arctan2(py[w] - c[1], pxx[w] - c[0])); gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi]); span = float(np.degrees(2 * np.pi - gaps.max())); rms = float(np.sqrt(np.mean(res[w] ** 2)))
    if span < min_span_deg or rms > max_rms or w.mean() < 0.5 or not (0.6 * R0 <= R <= 2.0 * R0) or np.hypot(c[1] - cy, c[0] - cx) > 0.6 * R0: return None
    return float(c[1]), float(c[0]), float(R), int(w.sum()), span, rms


def register_shift(tot, guide, sg=1.5):
    """(dy, dx) to add to aBSD coordinates to land on the focus-stack frame: phase correlation of the two edge maps.
    The image shifts laterally with the focus setting, and the aBSD frame is taken at a different setting than the
    frames in which the substrate is in focus (the best-focus composite `guide`)."""
    import cv2
    from scipy.ndimage import sobel
    e = lambda im: np.hypot(sobel(gaussian_filter(im.astype(np.float32), sg), 0), sobel(gaussian_filter(im.astype(np.float32), sg), 1))
    a, b = e(tot), e(guide); a = ((a - a.mean()) / (a.std() + 1e-9)).astype(np.float32); b = ((b - b.mean()) / (b.std() + 1e-9)).astype(np.float32)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)); return float(dy), float(dx), float(resp)


def estimate(hs, conf, absd4, px_um, P=None, guide=None):
    P = dict(P0, **(P or {})); tot, sx, sy = signals(absd4, P["sg"]); mask = ball_mask(tot, P); reg = (0.0, 0.0, 0.0)
    if P["register"] and guide is not None:
        reg = register_shift(tot, guide, P["reg_sg"])
        if np.hypot(reg[0], reg[1]) > P["reg_max_px"]: reg = (0.0, 0.0, -1.0)          # implausible: do not shift
    plane, co = robust_plane(hs, ~ndi.binary_dilation(mask, iterations=3))
    tilt = float(np.hypot(co[0] * hs.shape[1], co[1] * hs.shape[0]))           # height change of the fitted plane across the image (um)
    if P["sub"] == "plane" or (P["sub"] == "auto" and tilt >= P["tilt_min_um"]): base = plane
    elif P["sub"] == "auto": base = np.full(hs.shape, float(np.median(plane)), np.float32)   # tilt within the noise of the focus heights: flat substrate
    elif P["sub"] == "const": base = np.full(hs.shape, float(np.median(hs[~mask])), np.float32)
    else: base = hs.astype(np.float32)
    if P["sub_keep"] > 0:                                  # keep part of the (smoothed) focus detail on the substrate
        det = hs - plane; det = gaussian_filter(det, P["sub_smooth"]) if P["sub_smooth"] > 0 else det; base = base + P["sub_keep"] * np.where(mask, 0, det)
    packed = pack_discs(mask, P["rmin_px"], P["max_balls"]); discs = packed
    if P["refine"]: discs = refine_discs(tot, discs, P)
    else: discs = [(float(cy), float(cx), r * P["r_scale"] + P["r_add_px"], False) for cy, cx, r in discs]
    cal = None; ncut = 0; H, W = tot.shape; cutlog = []; cand = []
    if P["drop_inside"] and P["refine"]:                   # a packed disc lying inside a larger fitted ball is part of that ball
        big = [d for d in discs if d[3] and d[2] >= 12]; keep = []
        for (pcy, pcx, pr), d in zip(packed, discs):
            inside = any((b is not d) and b[2] > 1.3 * d[2] and np.hypot(d[0] - b[0], d[1] - b[1]) + 0.5 * d[2] < b[2] for b in big)
            if not inside: keep.append(((pcy, pcx, pr), d))
        packed, discs = [k[0] for k in keep], [k[1] for k in keep]
    if P["cut"] and P["refine"]:
        cal = selfcal(tot, sx, sy, discs, P)
        if cal is not None:
            nx, ny, rho = normals(sx, sy, cal); new = []
            for (pcy, pcx, pr), d in zip(packed, discs):
                touches = pcy - pr < 2 or pcx - pr < 2 or pcy + pr > H - 3 or pcx + pr > W - 3
                if touches and not d[3] and pr >= P["cut_min_px"]:          # at the border and no usable rim arc
                    f = fit_cut_ball(mask, nx, ny, rho, pcy, pcx, pr, P)
                    g = fit_cap_limb(tot, mask, nx, ny, rho, cal, pcy, pcx, pr, P) if P["cap"] else None                       # small cap at the limb
                    rp = fit_ramp(mask, nx, ny, rho, pcy, pcx, pr, P) if (P["ramp_diag"] or P["cut_ramp"]) else None
                    cutlog.append(dict(packed=(float(pcy), float(pcx), float(pr)), normal=f, limb=g, ramp=rp))                    # diagnostics only
                    if P["cut_v2"]:                                      # Task I: collect, then keep one fit per ball (below)
                        use = ("n", f) if (f is not None and f[4] >= P["cap_spread_deg"]) else (("l", g) if g is not None else None)
                        if use is not None: cand.append((len(new), use[0], use[1], (pcy, pcx))); new.append(d); continue
                    if f is not None and f[4] >= P["cap_spread_deg"]: new.append((f[0], f[1], f[2], True)); ncut += 1; continue    # enough of the ball is visible
                    if g is not None: new.append((g[0], g[1], g[2], True)); ncut += 1; continue
                new.append(d)
            if P["cut_v2"] and cand:
                kept = []; tot_s = gaussian_filter(tot.astype(np.float32), 1.0)
                for i, kind, f, pk in sorted(cand, key=lambda c: -(c[2][3] if c[1] == "n" else 0)):          # normal-line fits with most pixels first
                    cy_, cx_, R_ = f[0], f[1], f[2]
                    if any(np.hypot(cy_ - k[0], cx_ - k[1]) < 0.3 * k[2] or np.hypot(cy_ - k[0], cx_ - k[1]) + 0.5 * R_ < k[2] for k in kept): continue   # same ball again, or inside a kept one
                    if P["cut_contour"]:                                 # Task J(1): the visible rim contour fixes the centre
                        a = fit_rim_contour(mask, cy_, cx_, R_, pk, min_span_deg=P["contour_span"])
                        if a is not None: cy_, cx_, R_ = a[0], a[1], a[2]; cutlog.append(dict(contour=a))
                    if (kind == "n" or P["cut_contour"]) and P["cut_rim"]: R_ = rim_radius(tot, cy_, cx_, R_)
                    if P["cut_arc"]:                                     # visible rim arc: fit centre and radius to it
                        for _ in range(2):
                            a = rim_arc_fit(tot_s, cy_, cx_, R_, min_span_deg=P["cut_arc_span"])
                            if a is None or np.hypot(a[0] - cy_, a[1] - cx_) > 0.25 * R_ or not (0.8 * R_ <= a[2] <= 1.25 * R_): break
                            cy_, cx_, R_ = a[0], a[1], a[2]
                    kept.append((cy_, cx_, R_)); new[i] = (cy_, cx_, R_, True); ncut += 1
            discs = new
    discs = [(d[0] + reg[0], d[1] + reg[1], d[2], d[3]) for d in discs]
    h = render(hs.shape, base, discs, px_um)
    return h, dict(mask=mask, discs=discs, plane=co, tilt=tilt, tot=tot, sx=sx, sy=sy, reg=reg, cal=cal, ncut=ncut, cutlog=cutlog)
