"""find_particles: list the particles of a wanted size and aspect ratio within +-3 um of the start position.

Physics
- Particles (MgO cubes, Au spheres, ZnO rods) of a powder are imaged in bright-field TEM at the start magnification
  (about 3 um field at 20 kx).  Particles remove electrons (mass-thickness / diffraction contrast), so they are DARK
  blobs on a flat bright background.  The beam must flood the whole field: at the start intensity the beam is a
  converged disc covering only part of the field, so the condenser intensity is stepped (spreading the beam) until the
  field is uniformly lit, and restored at the end.
- Contrast is weak (a 30 nm MgO cube absorbs ~0.5 %) and the camera noise is shot-noise like (~2.4 / sqrt(counts) per
  pixel).  A single pixel therefore cannot see such a particle, but a particle of diameter D integrates over ~D^2
  pixels: a smoothing filter matched to the particle size (Gaussian sigma ~ D / 4) raises the signal-to-noise by about
  D / (2 px).  The exposure is chosen so that the matched-filter response of the smallest wanted particle is well above
  the noise (2 s for 1024 px tiles; counts per pixel scale linearly with time, noise with 1 / sqrt(time)).  The noise
  of every filtered image is measured from the image itself (median absolute deviation) and the detection threshold
  is expressed in units of that noise.
- The stage readout is not exact and image axes may be rotated / mirrored w.r.t. the stage axes.  The centre tile is
  taken first, at the start position, before any stage move (a stage that went away and came back is not exactly at
  the start any more).  Two stage moves (x and y, 0.3 field) measured by image registration (FFT cross-correlation)
  give the 2x2 matrix G between stage displacement and feature shift in the image (rotation, mirroring, per-axis
  gain, skew); it is re-fitted with all tile moves.  The rotation is taken from the direction of the stage x axis and
  the mirroring from det G: the stage y axis can be skewed (stage defect) and the stage jitter (tens of nm per move)
  would otherwise be split between the axes.  Image lengths use the pixel size reported by the camera, never the
  stage readout (which is off by a hidden gain, about 20 % on the twin).
- The region (6 x 6 um) is covered by a grid of overlapping tiles.  Every tile is registered against the tiles already
  placed (the centre tile defines the frame = stage readout + position in the image), so stage calibration errors
  do not accumulate.  If registration is not trustworthy the commanded (readback) position is used and this is
  reported.
- Detection per tile: flat-field normalisation, multi-scale Gaussian matched filtering (scales from the wanted size),
  threshold at k sigma of the measured noise, local minima as candidates, watershed basins to separate touching
  particles, then for each candidate the area of the region darker than half of its own peak depth at the best scale.
  The blur of that smoothing is removed numerically: a disc (or a bar for rods) of known size is rendered, smoothed and
  measured in the same way, and the table size_measured -> size_true is inverted.  Size = equivalent diameter
  (circle of equal projected area); for elongated objects (rods) the equivalent diameter of the volume of a cylinder
  (diameter d, length L: (1.5 d^2 L)^(1/3), the way the equivalent diameter of a rod is defined).  Aspect =
  length / width.  Detections cut by the dark edge of the illuminated field or by the tile border are dropped (the
  neighbouring tile sees them whole); duplicates from overlapping tiles are merged.
- What is ignored and why: specimen drift (a few 0.01 nm/s on the twin and a real column after settling, negligible
  against 3 nm pixels over ~30 s); defocus (particles are detected by amplitude contrast; defocus of ~1 um displaces
  the edge by Fresnel fringes of lambda * df / d ~ 0.1 nm for 20 nm features, far below one pixel at 20 kx);
  beam-induced damage (dose is a few 10 e/A^2 per tile, one exposure per position).
- The state that was changed (intensity, stage x/y) is restored; magnification, defocus, beam tilt/shift and apertures
  are never touched.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage import measure, segmentation, morphology
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Find particles of a given size range and aspect ratio within 3 um of the start position by "
                        "flooding the field, tiling with registered images, and matched-filter blob detection.",
         "parameters": {"size_nm": "[min, max] equivalent diameter in nm", "aspect": "[min, max] length / width"}}


# ----------------------------------------------------------------------------------------------------------------------
# image helpers
# ----------------------------------------------------------------------------------------------------------------------
_COUNT = [0]


def _grab(m, n, t):
    _COUNT[0] += 1
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(n), float(t))
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _uniformity(a):
    """Dimmest 3 % of the field relative to the brightest 3 %: ~1 for a flooded field, ~0 for a converged disc."""
    g = ndi.gaussian_filter(a, max(1.0, a.shape[0] / 64.0))
    hi = float(np.percentile(g, 97))
    if hi <= 0:
        return 0.0, hi
    return float(np.percentile(g, 3) / hi), float(np.median(g))


def _flood(m, I0, log):
    """Step the condenser intensity (spread the beam) until the whole field is lit uniformly."""
    o = m.optics
    u0, _ = _uniformity(_grab(m, 128, 0.05)[0])
    log.append("uniformity at start intensity %.3f: %.2f" % (I0, u0))
    if u0 >= 0.85:
        return I0, u0
    for sign in (1.0, -1.0):
        for k in range(1, 11):
            I = I0 + sign * 0.05 * k
            if I < 0.02 or I > 0.98:
                break
            o.intensity = float(I)
            u, med = _uniformity(_grab(m, 128, 0.05)[0])
            log.append("I=%.3f uniformity %.2f median %.0f" % (I, u, med))
            if u >= 0.85:
                return float(I), u
    o.intensity = float(I0)
    return float(I0), u0


def _prep(a):
    """Flat-field normalised image r = a / background - 1 (dark particles negative)."""
    s = max(8.0, a.shape[0] / 12.0)
    w = (a > 0.5 * np.percentile(a, 90)).astype(float)
    bg = None
    for _ in range(2):
        num = ndi.gaussian_filter(a * w, s)
        den = ndi.gaussian_filter(w, s) + 1e-9
        bg = num / den
        r = a / np.maximum(bg, 1e-9) - 1.0
        sig = 1.4826 * np.median(np.abs(r[w > 0] - np.median(r[w > 0])))
        w = ((np.abs(r) < 3.0 * sig) & (w > 0)).astype(float)
        w = ndi.binary_erosion(w > 0, iterations=1).astype(float)
    return r


def _xcorr_shift(A, B, max_shift=None):
    """Shift d (rows, cols) with B[x] ~ A[x - d]; returns (d, quality)."""
    def band(x):
        x = x - ndi.gaussian_filter(x, 12)
        x = ndi.gaussian_filter(x, 1.2)
        h = np.hanning(x.shape[0])[:, None] * np.hanning(x.shape[1])[None, :]
        return (x - x.mean()) * h
    a, b = band(A), band(B)
    Fa, Fb = np.fft.fft2(a), np.fft.fft2(b)
    cps = Fb * np.conj(Fa)
    cps /= np.abs(cps) ** 0.7 + 1e-12
    c = np.real(np.fft.ifft2(cps))
    c = ndi.gaussian_filter(c, 0.7, mode="wrap")
    H, W = c.shape
    if max_shift is not None:
        rr = np.fft.fftfreq(H, 1.0 / H)[:, None]
        cc = np.fft.fftfreq(W, 1.0 / W)[None, :]
        c = np.where((np.abs(rr) <= max_shift) & (np.abs(cc) <= max_shift), c, c.min())
    i = int(np.argmax(c))
    pr, pc = divmod(i, W)
    peak = c[pr, pc]
    mask = np.ones_like(c, dtype=bool)
    mask[max(0, pr - 3):pr + 4, max(0, pc - 3):pc + 4] = False
    mask[:3, :] = mask[:, :3] = True
    other = np.abs(c[mask])
    q = float((peak - np.median(c)) / (other.std() + 1e-12))

    def sub(vm, v0, vp):
        den = vm - 2 * v0 + vp
        return 0.0 if abs(den) < 1e-15 else 0.5 * (vm - vp) / den
    dr = sub(c[(pr - 1) % H, pc], peak, c[(pr + 1) % H, pc])
    dc = sub(c[pr, (pc - 1) % W], peak, c[pr, (pc + 1) % W])
    r = pr + dr
    cx = pc + dc
    if r > H / 2:
        r -= H
    if cx > W / 2:
        cx -= W
    return np.array([r, cx]), q


def _register(A, B, d_exp, margin=6):
    """Shift of B relative to A (rows, cols) near the expected shift d_exp, from the overlapping parts only."""
    H, W = A.shape
    dr, dc = int(round(d_exp[0])), int(round(d_exp[1]))
    if abs(dr) >= H - 60 or abs(dc) >= W - 60:
        return None, 0.0
    a0, a1 = max(0, dr), H + min(0, dr)
    b0, b1 = max(0, -dr), H + min(0, -dr)
    c0, c1 = max(0, dc), W + min(0, dc)
    e0, e1 = max(0, -dc), W + min(0, -dc)
    # A index x overlaps B index x + d  (B[x] = A[x - d]  ->  B[y] with y = x + d)
    Ao = A[b0:b1, e0:e1]
    Bo = B[a0:a1, c0:c1]
    h = min(Ao.shape[0], Bo.shape[0])
    w = min(Ao.shape[1], Bo.shape[1])
    if h < 80 or w < 80:
        return None, 0.0
    d_res, q = _xcorr_shift(Ao[:h, :w], Bo[:h, :w], max_shift=max(60, int(0.12 * H)))
    return np.array([dr, dc], float) + d_res, q


def _frame_matrix(G):
    """Orthogonal image <- specimen-frame matrix from the stage calibration matrix G (image offset = G stage offset).

    The direction of the stage x axis in the image gives the rotation; the mirroring comes from the sign of det G.  The
    stage y axis may be skewed (non-orthogonal axes are a stage defect, not an image rotation), so its direction is not
    used for the rotation; the skew is reported.  Returns (Gn, mean gain, sign of det, angles in degrees)."""
    th = math.atan2(G[1, 0], G[0, 0])
    mir = np.linalg.det(G) < 0
    c, s_ = math.cos(th), math.sin(th)
    Gn = np.array([[c, -s_], [s_, c]]) @ np.diag([1.0, -1.0 if mir else 1.0])
    U, sv, Vt = np.linalg.svd(G)
    P = U @ Vt
    e2 = Gn[:, 1]
    g2 = G[:, 1] / max(float(np.linalg.norm(G[:, 1])), 1e-12)
    skew = math.degrees(math.atan2(e2[0] * g2[1] - e2[1] * g2[0], float(e2 @ g2)))
    ang = dict(x_axis=float(math.degrees(th)), polar=float(math.degrees(math.atan2(P[1, 0], P[0, 0]))),
               skew=float(skew))
    return Gn, float(np.mean(sv)), (-1.0 if mir else 1.0), ang


# ----------------------------------------------------------------------------------------------------------------------
# blur calibration: measure a rendered disc / bar of known size exactly like a particle, then invert the table
# ----------------------------------------------------------------------------------------------------------------------
_TABLES = {}


_EDGE_FRAC = [0.3]


def _half_region(g, cy, cx):
    """Connected region around (cy, cx) darker than a fraction of the peak depth of g (negative = dark)."""
    depth = -g[cy, cx]
    lab = measure.label(g < -_EDGE_FRAC[0] * depth)
    return lab == lab[cy, cx]


def _blur_table(sigma, kind):
    """(measured size, true size) in px for a disc (equal-area diameter) or an infinitely long bar (width)."""
    key = (round(float(sigma), 2), kind)
    if key in _TABLES:
        return _TABLES[key]
    sizes = np.concatenate([np.arange(1.0, 8.0, 0.5), np.arange(8.0, 40.0, 1.0)])
    meas = []
    for D in sizes:
        S = int(2 * (D + 8 * sigma) + 9) | 1
        yy, xx = np.mgrid[0:S, 0:S].astype(float)
        c = (S - 1) / 2.0
        if kind == "disc":
            f = np.clip(0.5 + (D / 2.0 - np.hypot(yy - c, xx - c)), 0.0, 1.0)
        else:
            f = np.clip(0.5 + (D / 2.0 - np.abs(xx - c)), 0.0, 1.0)
        g = -ndi.gaussian_filter(f, sigma)
        cy = cx = int(c)
        hr = _half_region(g, cy, cx)
        if kind == "disc":
            meas.append(2.0 * math.sqrt(hr.sum() / math.pi))
        else:
            meas.append(hr[cy, :].sum())
    meas = np.maximum.accumulate(np.array(meas) + 1e-6 * np.arange(len(sizes)))
    _TABLES[key] = (meas, sizes)
    return _TABLES[key]


def _true_size(meas_px, sigma, kind):
    meas, sizes = _blur_table(sigma, kind)
    if meas_px <= meas[0]:
        return float(sizes[0])
    if meas_px >= meas[-1]:
        return float(meas_px)
    return float(np.interp(meas_px, meas, sizes))


# ----------------------------------------------------------------------------------------------------------------------
# detection
# ----------------------------------------------------------------------------------------------------------------------
def _detect(a, px, lo_nm, hi_nm, k_thr=5.0, h_sig=2.0):
    """Dark particles of one tile.  Returns (list of dicts, info).  Pixel coordinates are (row, col)."""
    H, W = a.shape
    bright = np.percentile(a, 90)
    lit0 = ndi.gaussian_filter(a, 2.0) > 0.8 * bright
    lit = ndi.binary_erosion(np.pad(lit0, 1), iterations=6)[1:-1, 1:-1]
    dist = ndi.distance_transform_edt(np.pad(lit, 1))[1:-1, 1:-1]
    r = _prep(a)
    r = np.where(lit, r, 0.0)
    base = max(1.0, 0.25 * lo_nm / px)
    sigmas = []
    for s in (1.0, base, 1.8 * base, 3.2 * base):
        if not sigmas or s > 1.25 * sigmas[-1]:
            sigmas.append(float(s))
    gs, resp, scale_idx = [], None, None
    sgs = []
    for i, s in enumerate(sigmas):
        g = ndi.gaussian_filter(r, s)
        sg = 1.4826 * np.median(np.abs(g[lit] - np.median(g[lit])))
        gs.append(g)
        sgs.append(float(sg))
        z = -g / max(sg, 1e-9)
        if resp is None:
            resp, scale_idx = z, np.zeros(z.shape, dtype=np.int8)
        else:
            better = z > resp
            resp = np.where(better, z, resp)
            scale_idx = np.where(better, i, scale_idx).astype(np.int8)
    resp = np.where(lit, resp, 0.0)
    # significant maxima only: a peak must stand h sigma above the saddle to any higher peak, so that noise does not
    # break one large or elongated particle into several fragments
    hm = morphology.h_maxima(resp.astype(np.float32), h_sig) & (resp > k_thr)
    markers = measure.label(hm).astype(np.int32)
    n_mark = int(markers.max())
    info = dict(sigmas=sigmas, noise=sgs, n_peaks=n_mark)
    if n_mark == 0:
        return [], info
    pk = np.array(ndi.maximum_position(resp, markers, index=np.arange(1, n_mark + 1)), dtype=int).reshape(-1, 2)
    basins = segmentation.watershed(-resp, markers, mask=resp > 2.0)
    objs = ndi.find_objects(basins)
    out = []
    for i, (y, x) in enumerate(pk):
        sl = objs[i]
        if sl is None:
            continue
        si = int(scale_idx[y, x])
        s = sigmas[si]
        g = gs[si][sl]
        yy, xx = y - sl[0].start, x - sl[1].start
        depth = -g[yy, xx]
        if depth <= 0:
            continue
        half = (basins[sl] == i + 1) & (g < -_EDGE_FRAC[0] * depth)
        lab = measure.label(half)
        if lab[yy, xx] == 0:
            continue
        reg = lab == lab[yy, xx]
        area = float(reg.sum())
        if area < 3:
            continue
        rp = measure.regionprops(reg.astype(np.uint8))[0]
        cy, cx = rp.centroid
        cy += sl[0].start
        cx += sl[1].start
        M = max(rp.axis_major_length, 1e-3)
        mn = max(rp.axis_minor_length, 1e-3)
        cut = dist[int(round(cy)), int(round(cx))] < 0.5 * M + 2.0
        out.append(dict(row=float(cy), col=float(cx), area=area, major=float(M), minor=float(mn), sigma=s,
                        z=float(resp[y, x]), cut=bool(cut)))
    return out, info


def _measure(o, px):
    """Equivalent diameter (nm), aspect and kind of a detection, with the smoothing blur removed."""
    s = o["sigma"]
    A, M, mn = o["area"], o["major"], o["minor"]
    asp_raw = M / mn
    d_meas = 2.0 * math.sqrt(A / math.pi)
    D = _true_size(d_meas, s, "disc")
    if asp_raw >= 2.2:
        L = 0.866 * M                       # rectangle-equivalent length (variance L^2 / 12)
        w = A / max(L, 1e-3)
        wc = max(_true_size(w, s, "bar"), 0.7)
        Lc = max(L, wc)
        d_eq = (1.5 * (wc * px) ** 2 * (Lc * px)) ** (1.0 / 3.0)
        return d_eq, Lc / wc, "rod"
    delta = max(d_meas ** 2 - D ** 2, 0.0)
    Mc = math.sqrt(max(M ** 2 - delta, 0.25 * M ** 2))
    mc = math.sqrt(max(mn ** 2 - delta, 0.25 * mn ** 2))
    return D * px, max(Mc / max(mc, 1e-3), 1.0), "round"


# ----------------------------------------------------------------------------------------------------------------------
def run(microscope, size_nm=(10.0, 30.0), aspect=(1.0, 1.6), half_range_nm=3000.0, **params):
    m = microscope
    log = []
    res = {"positions_nm": [], "ok": False}
    o = m.optics
    st = m.specimen.stage
    p0 = st.position
    x0, y0 = float(p0.x) * 1e9, float(p0.y) * 1e9
    I0 = float(o.intensity)
    _COUNT[0] = 0
    lo, hi = float(size_nm[0]), float(size_nm[1])
    a_lo, a_hi = float(aspect[0]), float(aspect[1])
    N, texp = (1024, 2.0) if lo <= 20.0 else (512, 1.0)
    try:
        # --- 1. flood the field --------------------------------------------------------------------------------------
        I1, u = _flood(m, I0, log)
        res["intensity_used"] = I1
        res["uniformity"] = u

        # --- 2. centre tile at the start position, taken before any stage move (it defines the frame) ---------------
        img0, px0 = _grab(m, N, texp)
        field = px0 * N
        px = px0
        px512 = field / 512.0
        ref512 = img0.reshape(512, N // 512, 512, N // 512).mean(axis=(1, 3)) if N > 512 else img0

        def move(xn, yn):
            st.absolute_move(StagePosition(x=xn * 1e-9, y=yn * 1e-9))
            p = st.position
            return float(p.x) * 1e9, float(p.y) * 1e9

        # --- 3. orientation: two small moves, registered against the centre image ------------------------------------
        step = 0.3 * field
        cols = []
        for ax in (0, 1):
            tx, ty = (step, 0.0) if ax == 0 else (0.0, step)
            rx, ry = move(x0 + tx, y0 + ty)
            im, _ = _grab(m, 512, 0.2)
            t_read = np.array([rx - x0, ry - y0])
            d, q = _xcorr_shift(_prep(ref512), _prep(im), max_shift=int(0.45 * 512))
            s_nm = np.array([d[1], d[0]]) * px512
            cols.append((s_nm, t_read, q))
        move(x0, y0)
        T = np.array([cols[0][1], cols[1][1]]).T            # stage moves (columns)
        S = np.array([cols[0][0], cols[1][0]]).T            # feature shifts (columns), nm
        G = -S @ np.linalg.inv(T)                           # image offset = G (X - P)
        Gn, scale, det, ang = _frame_matrix(G)
        res["G_matrix"] = [[float(v) for v in row] for row in G]
        res["axes_mirrored"] = bool(det < 0)
        res["rotation_deg"] = ang["x_axis"]
        res["rotation_deg_polar"] = ang["polar"]
        res["stage_axes_skew_deg"] = ang["skew"]
        res["scale_image_per_stage"] = scale
        res["cal_quality"] = [float(cols[0][2]), float(cols[1][2])]
        if not (0.7 < scale < 1.4) or min(cols[0][2], cols[1][2]) < 3.0:
            log.append("orientation calibration weak: scale %.2f q %s" % (scale, res["cal_quality"]))
            if not (0.7 < scale < 1.4):
                Gn = np.eye(2)
                G = np.eye(2)
        Ginv = np.linalg.inv(Gn)      # image offset (nm) -> stage frame offset (nm), scale from the pixel size

        gain_x = float(np.clip(np.linalg.norm(G[:, 0]), 0.5, 1.6))     # image nm per commanded stage nm, per axis
        gain_y = float(np.clip(np.linalg.norm(G[:, 1]), 0.5, 1.6))
        res["stage_gain_xy"] = [gain_x, gain_y]

        # --- 4. tile grid ---------------------------------------------------------------------------------------------
        FOV = px * N
        reach = half_range_nm + 150.0
        ovl = 0.3 * FOV
        n_ax = max(1, int(math.ceil((2 * reach - FOV) / (FOV - ovl))) + 1) if 2 * reach > FOV else 1
        pitch = (2 * reach - FOV) / (n_ax - 1) if n_ax > 1 else 0.0
        offs = [(-reach + FOV / 2 + i * pitch) for i in range(n_ax)] if n_ax > 1 else [0.0]
        cells = [(i, j) for i in range(n_ax) for j in range(n_ax)]
        cells.sort(key=lambda c: (offs[c[0]] ** 2 + offs[c[1]] ** 2))
        tiles = [dict(img=img0, prep=_prep(img0), pose=np.array([x0, y0]), px=px0, cell=(-1, -1), q=0.0,
                      read=np.array([x0, y0]), ref=None, s_nm=None)]    # dicts: img, prep, pose (nm), px
        reg_fail = 0
        for (i, j) in cells:
            if abs(offs[i]) < 1.0 and abs(offs[j]) < 1.0:
                continue                                         # the centre tile is already taken
            tx, ty = x0 + offs[j] / gain_x, y0 + offs[i] / gain_y
            rx, ry = move(tx, ty)
            img, pxt = _grab(m, N, texp)
            pr = _prep(img)
            pose = np.array([rx, ry])
            read = np.array([rx, ry])
            best_q, best = 0.0, None
            for ti, t in enumerate(tiles):
                dpos = read - t["read"]
                d_exp_nm = -(G @ dpos)                       # feature shift (x, y) in nm
                d_exp = np.array([d_exp_nm[1], d_exp_nm[0]]) / pxt
                d, q = _register(t["prep"], pr, d_exp)
                if d is None:
                    continue
                if q > best_q:
                    best_q, best = q, (ti, d)
            ref, s_nm = None, None
            if best is not None and best_q >= 5.0:
                ref = best[0]
                s_nm = np.array([best[1][1], best[1][0]]) * pxt
                pose = tiles[ref]["pose"] - Ginv @ s_nm
            else:
                reg_fail += 1
                pose = read.copy()
            tiles.append(dict(img=img, prep=pr, pose=pose, px=pxt, cell=(i, j), q=best_q, read=read, ref=ref,
                              s_nm=s_nm))

        # refine the orientation matrix with all tile moves (long moves: the stage jitter of the two short
        # calibration moves would otherwise rotate the whole mosaic by up to a degree), then re-chain the poses
        pairs = [(t["read"] - tiles[t["ref"]]["read"], t["s_nm"]) for t in tiles if t["ref"] is not None]
        pairs += [(cols[a][1], cols[a][0]) for a in (0, 1)]
        res["orientation_refit"] = False
        if len(pairs) >= 4:
            Dm = np.array([p[0] for p in pairs])
            Sm = np.array([p[1] for p in pairs])
            sol, _, rank, _ = np.linalg.lstsq(Dm, -Sm, rcond=None)
            G2 = sol.T
            Gn2, scale2, det2, ang2 = _frame_matrix(G2)
            if rank == 2 and 0.7 < scale2 < 1.4 and det2 * det > 0:
                resid = Sm + Dm @ G2.T
                res["orientation_refit"] = True
                res["orientation_refit_rms_nm"] = float(np.sqrt(np.mean(resid ** 2)))
                res["rotation_deg_refit"] = ang2["x_axis"]
                res["rotation_deg_polar_refit"] = ang2["polar"]
                res["stage_axes_skew_deg_refit"] = ang2["skew"]
                res["G_matrix_refit"] = [[float(v) for v in row] for row in G2]
                # reported only: the long tile moves carry stage jitter and skew, so the rotation of the frame stays the
                # one of the stage x axis measured by the calibration moves
        res["registration_failures"] = reg_fail
        res["tile_poses_nm"] = [[float(t["pose"][0]), float(t["pose"][1])] for t in tiles]
        res["tile_reg_quality"] = [float(t["q"]) for t in tiles]
        res["n_tiles"] = len(tiles)

        # --- 5. detection and size / aspect selection ------------------------------------------------------------------
        found = []
        det_info = []
        poses = np.array([t["pose"] for t in tiles])
        for ti, t in enumerate(tiles):
            dets, info = _detect(t["img"], t["px"], lo, hi)
            H = t["img"].shape[0]
            c0 = (H - 1) / 2.0
            n_cut = 0
            for dd in dets:
                if dd["cut"]:
                    n_cut += 1
                    continue
                d_eq, asp, kind = _measure(dd, t["px"])
                q = np.array([(dd["col"] - c0) * t["px"], (dd["row"] - c0) * t["px"]])
                X = t["pose"] + Ginv @ q
                if int(np.argmin(np.hypot(poses[:, 0] - X[0], poses[:, 1] - X[1]))) != ti:
                    continue                                 # seen better (nearer to its centre) in another tile
                cen = math.hypot(dd["col"] - c0, dd["row"] - c0)
                found.append(dict(x=float(X[0]), y=float(X[1]), d=d_eq, asp=asp, cen=cen, z=dd["z"], kind=kind))
            det_info.append(dict(noise=[round(v, 5) for v in info["noise"]], peaks=info["n_peaks"], dets=len(dets),
                                 cut=n_cut))
        res["tile_detection"] = det_info
        # de-duplicate detections from overlapping tiles (keep the one nearest to its tile centre)
        found.sort(key=lambda f: f["cen"])
        kept = []
        dup_d = []
        for f in found:
            dup = False
            for k in kept:
                dist_nm = math.hypot(f["x"] - k["x"], f["y"] - k["y"])
                if dist_nm < 0.5 * max(f["d"], k["d"], lo) + 6.0:
                    dup = True
                    dup_d.append(dist_nm)
                    break
            if not dup:
                kept.append(f)
        if dup_d:
            res["median_duplicate_offset_nm"] = float(np.median(dup_d))
        res["n_detected"] = len(kept)
        sel = []
        for f in kept:
            if abs(f["x"] - x0) > half_range_nm + 60 or abs(f["y"] - y0) > half_range_nm + 60:
                continue
            if not (lo * 0.8 <= f["d"] <= hi * 1.2):
                continue
            if a_hi < 2.0:
                ok_asp = f["asp"] <= a_hi * 1.25 and f["kind"] == "round"
            else:
                ok_asp = f["asp"] >= a_lo * 0.75 and f["kind"] == "rod"
            if ok_asp:
                sel.append(f)
        res["positions_nm"] = [[round(f["x"], 1), round(f["y"], 1)] for f in sel]
        res["n_found"] = len(sel)
        res["all_detections"] = [[round(f["x"], 1), round(f["y"], 1), round(f["d"], 1), round(f["asp"], 2),
                                  round(f["z"], 1)] for f in kept]
        res["ok"] = True
    except Exception as ex:   # never stop on an exception: restore and report
        res["error"] = repr(ex)
    finally:
        try:
            o.intensity = float(I0)
        except Exception:
            pass
        try:
            st.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
        except Exception:
            pass
    res["n_images"] = _COUNT[0]
    res["log"] = log[-12:]
    res["note"] = ("intensity and stage x/y restored; magnification, defocus, beam tilt/shift untouched; positions in "
                   "the frame stage readout + image position at the start view; defocus not corrected; exposure "
                   "%.1f s per tile at %d px" % (texp, N))
    return res
