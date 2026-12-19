"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics and procedure
- Thin oxide / metal particles on carbon give little amplitude contrast in focus (MgO, ZnO are light), so the image is
  taken under-focused by 3 um relative to the start: Fresnel fringes (width ~ sqrt(lambda x defocus), about 3 nm for
  200 kV, i.e. about one pixel) outline every particle edge (phase contrast) and the carbon-support grain is less
  disturbing. Thick or dense bodies (rods, Au) are also dark (mass-thickness contrast). Part of the image noise is shot
  noise, so a long exposure (4 s) is used; the defocus step, the condenser change and the magnification are restored at
  the end (the defocus returns to the start readback; the lens hysteresis of the 3 um excursion is measured and
  returned).
- The condenser (C2 intensity) is set so that the beam floods the whole camera field.
- The +-3 um area is covered by a 3 x 3 stage raster at ~20 kx (1024 px, ~2.9 nm/px). The stage travels only
  ~75-105 % of the commanded distance, so tiles are placed by phase correlation of their overlaps (the alias of the
  correlation peak is chosen by the normalised correlation on the overlap), not by the stage readback.
- The camera axes are rotated against the stage axes. The raster is a spiral of pure stage-x and pure stage-y steps, so
  the image displacement of each step gives the camera direction of that stage axis (independent of the travel error);
  the two directions form the image->stage matrix (rotation and mirroring are measured, not assumed).
- Elongated queries (aspect minimum >= 2, rods): a rod is a dark bar. Candidate bodies are pixels darker than
  4 sigma (robust noise of the flattened, 1-px smoothed image); each candidate is then re-thresholded at 15 % of its own
  depth so that the contour follows the body edge and not the noise level. Second moments of that mask give the
  projected length Lp = sqrt(12 var_major) and width W = sqrt(12 var_minor) (exact for a uniform bar). The rod diameter
  is d = W / 0.866 (the contour of a cylinder seen side-on lies at the chord of half thickness, 0.866 d; checked on the
  twin: the measured contour is 0.84-0.86 d). The length is the projected length (a rod tilted out of the plane looks
  shorter; the tilt is unknown, so no correction is applied and the aspect is a lower bound). The volume-equivalent
  diameter of a cylinder is (1.5 d^2 L)^(1/3). Objects touching the tile border are skipped (truncated).
- Round queries (aspect minimum < 2): fringe outlines |deviation| > 3 sigma, closing + hole filling give particle areas;
  outline pieces of one weak cube are merged by a coarser closing. The fringe-inflated area is converted to a
  volume-equivalent diameter with empirical factors (see _classify; they were set on the twin and cannot be re-measured
  in the skill: on another instrument with another voltage / defocus the fringe width, and so the factors, change).
- Positions = start readback + image->stage matrix x (pixel offset from the first tile's centre) x pixel size.
  Limitation: the readback is the commanded position; the true start position differs by the stage travel error
  of earlier moves (tens to hundreds of nm), which no image can reveal.
- Ignored on purpose: drift (0.2 nm over the whole run on the twin; on a real instrument 0.1-1 nm/min, negligible
  against a 30-60 nm match tolerance and handled by registration between tiles), image rotation (measured), Cs (a
  few nm of delocalisation at 3 um defocus, below the pixel size of 2.9 nm x tolerance).
"""
import math
import time

import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Find particles of a given equivalent-diameter range and aspect-ratio range within +-3 um of "
                        "the start; returns their stage positions in nm.",
         "parameters": {"size_nm": "[min, max] volume-equivalent diameter in nm",
                        "aspect": "[min, max] length / width"}}

CAM = CameraType.BM_CETA


def _grab(m, n, exp):
    im = m.acquisition.acquire_camera_image(CAM, n, exp)
    d = np.asarray(im.data, dtype=np.float64)
    px = float(im.metadata.binary_result.pixel_size.x)
    return d, px


def _ncc_overlap(a, b, s):
    """normalised correlation of a and b on their overlap for integer shift s (feature at p in a is at p+s in b)."""
    n0, n1 = a.shape
    i, j = int(round(s[0])), int(round(s[1]))
    if abs(i) >= n0 - 32 or abs(j) >= n1 - 32:
        return -1.0
    A = a[max(0, -i):n0 - max(0, i), max(0, -j):n1 - max(0, j)]
    B = b[max(0, i):n0 - max(0, -i), max(0, j):n1 - max(0, -j)]
    A = A - A.mean(); B = B - B.mean()
    return float((A * B).sum() / math.sqrt((A * A).sum() * (B * B).sum() + 1e-12))


def _shift(a, b):
    """displacement (drow, dcol) of image b relative to image a (feature at p in a is at p + shift in b).
    Phase correlation; the shift is only known modulo the image size, so the aliases are tested on the overlap."""
    fa = np.fft.fft2(a - a.mean()); fb = np.fft.fft2(b - b.mean())
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9
    c = np.real(np.fft.ifft2(r))
    c = ndi.gaussian_filter(c, 1.0, mode="wrap")
    i, j = np.unravel_index(np.argmax(c), c.shape)
    n0, n1 = c.shape

    def sub(cm, c0, cp):
        den = cm - 2 * c0 + cp
        return 0.5 * (cm - cp) / den if den < 0 else 0.0
    di = sub(c[(i - 1) % n0, j], c[i, j], c[(i + 1) % n0, j])
    dj = sub(c[i, (j - 1) % n1], c[i, j], c[i, (j + 1) % n1])
    fi, fj = i + di, j + dj
    peak = c.max() / (c.std() + 1e-12)
    best, bs = -2.0, np.array([0.0, 0.0])
    for ci in (fi, fi - n0):
        for cj in (fj, fj - n1):
            v = _ncc_overlap(a, b, (ci, cj))
            if v > best:
                best, bs = v, np.array([ci, cj])
    return bs, peak, best


def _prep(d):
    """normalised, flattened image for correlation / detection"""
    bg = ndi.gaussian_filter(d, 40)
    x = d / np.maximum(bg, 1e-9) - 1.0
    return x


def _measure(sub_mask, sl, r, sig, pxn):
    rr, cc = np.nonzero(sub_mask)
    rr = rr + sl[0].start; cc = cc + sl[1].start
    area = len(rr)
    r0, c0 = rr.mean(), cc.mean()
    cov = np.cov(np.vstack([rr - r0, cc - c0])) if area > 2 else np.eye(2)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    L = 4.0 * math.sqrt(max(ev[0], 1e-6)) * pxn
    W = 4.0 * math.sqrt(max(ev[1], 1e-6)) * pxn
    dA = math.sqrt(4 * area * pxn ** 2 / math.pi)
    dark = float(r[rr, cc].mean() / sig)
    return r0, c0, area, L, W, dA, dark


# ---- round particles (cubes, spheres): empirical conversion of fringe-inflated outlines (twin-specific) ----
RULE = dict(rod_asp=1.6, f_au=0.48, f_round=0.72, au_dark=-1.5, au_max=36.0, f_rodk=0.9, l_max=300.0)


def _classify(dA, L, W, dark, rule=RULE):
    """(volume-equivalent diameter nm, aspect L/d) from the fringe-inflated measurements, or None (not a particle).
    - elongated (moment L/W > rod_asp): rod-like outline; eqd of a cylinder = (1.5 d^2 L)^(1/3).
    - compact and very dark and small: dense metal sphere, strong halo: eqd ~ f_au * dA.
    - other compact ones (cubes): eqd ~ f_round * dA.
    - very long objects (> l_max) are hole edges of the support film, not particles.
    The factors are empirical for the fringe width of this setup (not re-measured here)."""
    if L > rule["l_max"]:
        return None
    asp = L / max(W, 1e-6)
    if asp > rule["rod_asp"]:
        dr = max((W - 1.85) / 2.16, 2.0)
        lr = max((L + 8.5) / 1.16, dr)
        return rule["f_rodk"] * (1.5 * dr * dr * lr) ** (1.0 / 3.0), max(lr / dr, asp)
    if dark < rule["au_dark"] and dA < rule["au_max"]:
        return rule["f_au"] * dA, 1.0
    return rule["f_round"] * dA, 1.0


def _detect(x, px, k=3.0, close_fine=4, close_coarse=9, dark_au=-2.5, rod_asp=1.9):
    """Round-particle candidates in one tile. Returns (row, col, dA, L, W, dark) (nm; dark = mean deviation / noise).
    Under-focus makes every particle edge a Fresnel fringe: |local deviation| > k sigma marks the edges, closing +
    hole filling turns them into particle areas. Large weak (light-element) cubes often show only their outline;
    their pieces are merged with a coarser closing."""
    pxn = px * 1e9
    s = ndi.gaussian_filter(x, 1.0)
    r = s - ndi.gaussian_filter(s, 12)
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    dev = ndi.gaussian_filter(np.abs(r), 1.0)
    edge = dev > k * sig
    fine = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(edge, iterations=close_fine)), iterations=1)
    yy, xx = np.mgrid[-close_coarse:close_coarse + 1, -close_coarse:close_coarse + 1]
    disk = (yy * yy + xx * xx) <= close_coarse * close_coarse
    pad = close_coarse + 1
    cf = ndi.binary_closing(np.pad(fine, pad), structure=disk)[pad:-pad, pad:-pad]
    coarse = ndi.binary_opening(ndi.binary_fill_holes(cf), iterations=2)
    fl, nf = ndi.label(fine)
    cl, nc = ndi.label(coarse)
    out = []
    if nf == 0:
        return out
    fsl = ndi.find_objects(fl)
    csl = ndi.find_objects(cl)
    members = {}
    for kk, sl in enumerate(fsl, start=1):
        if sl is None:
            continue
        sub = fl[sl] == kk
        c_ids = cl[sl][sub]
        c_id = int(np.bincount(c_ids).argmax()) if c_ids.size else 0
        members.setdefault(c_id, []).append(kk)
    for c_id, ks in members.items():
        if c_id > 0 and len(ks) >= 2:
            sl = csl[c_id - 1]
            sub = cl[sl] == c_id
            r0, c0, area, L, W, dA, dark = _measure(sub, sl, r, sig, pxn)
            if dark > dark_au and dA < 150:
                asp = L / max(W, 1e-6)
                if asp < rod_asp:
                    out.append((r0, c0, dA, L, W, dark))
                    continue
        for kk in ks:
            sl = fsl[kk - 1]
            sub = fl[sl] == kk
            if sub.sum() < 6:
                continue
            r0, c0, area, L, W, dA, dark = _measure(sub, sl, r, sig, pxn)
            out.append((r0, c0, dA, L, W, dark))
    return out


# ---- rods: dark bars measured directly ----
ROD_K = 4.0             # seed threshold (sigma of the flattened, smoothed image)
ROD_DEPTH = 0.15        # contour level as a fraction of the body's own depth
ROD_MIN_PX = 8          # smallest body (pixels)
ROD_WIDTH_FACTOR = 0.866  # contour width / diameter of a cylinder seen side-on (half-thickness chord)
ROD_MIN_PROJ_ASPECT = 2.0  # projected L / W of a rod candidate (a tilted rod looks shorter than it is)


def _detect_rods(x, px):
    """Dark elongated bodies in one tile. Returns (row, col, L_proj, W, depth_sigma) with L, W in nm."""
    pxn = px * 1e9
    n0, n1 = x.shape
    s = ndi.gaussian_filter(x, 1.0)
    r = s - ndi.gaussian_filter(s, 15)
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    lab, nl = ndi.label(ndi.binary_closing(r < -ROD_K * sig, iterations=1))
    out = []
    for i, ss in enumerate(ndi.find_objects(lab), start=1):
        if ss is None:
            continue
        ra, rb = max(ss[0].start - 6, 0), min(ss[0].stop + 6, n0)
        ca, cb = max(ss[1].start - 6, 0), min(ss[1].stop + 6, n1)
        sub = lab[ra:rb, ca:cb] == i
        if sub.sum() < ROD_MIN_PX:
            continue
        rs = r[ra:rb, ca:cb]
        v = float(np.percentile(rs[sub], 20))           # depth of the body (negative)
        l2, _ = ndi.label(rs < ROD_DEPTH * v)
        ids = np.unique(l2[sub]); ids = ids[ids > 0]
        if ids.size == 0:
            continue
        m3 = np.isin(l2, ids)
        if m3.sum() < ROD_MIN_PX:
            continue
        rr, cc = np.nonzero(m3)
        rr = rr + ra; cc = cc + ca
        if rr.min() <= 1 or cc.min() <= 1 or rr.max() >= n0 - 2 or cc.max() >= n1 - 2:
            continue                                      # truncated by the tile border
        r0, c0 = rr.mean(), cc.mean()
        ev = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([rr - r0, cc - c0]))))[::-1]
        L = math.sqrt(12.0 * max(ev[0], 1e-6)) * pxn       # uniform bar: variance = length^2 / 12
        W = math.sqrt(12.0 * max(ev[1], 1e-6)) * pxn
        out.append((r0, c0, L, W, v / sig))
    return out


def _rod_size(L, W):
    """(volume-equivalent diameter, aspect, diameter) of a cylinder from the projected length and contour width."""
    d = max(W / ROD_WIDTH_FACTOR, 1e-6)
    L = max(L, d)
    return (1.5 * d * d * L) ** (1.0 / 3.0), L / d, d


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), step_nm=2000.0, n=1024, exposure=4.0,
        defocus_um=-3.0, mag=20000, debug=False):
    m = microscope
    t0 = time.time()
    p0 = m.specimen.stage.position
    x0, y0 = p0.x, p0.y
    o = m.optics
    saved = {}
    try:
        saved["mag"] = o.magnification.value
    except Exception:
        pass
    try:
        saved["intensity"] = o.intensity
    except Exception:
        pass
    try:
        saved["defocus"] = o.focusing.tem.defocus
    except Exception:
        pass
    try:
        mags = list(o.magnification.available_values)
        o.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    except Exception:
        pass
    try:
        o.focusing.tem.defocus = saved.get("defocus", 0.0) + defocus_um * 1e-6
    except Exception:
        pass
    # spread the beam so that the whole field is lit
    try:
        d, px = _grab(m, 256, 0.05)
        lit = (d > 0.3 * np.percentile(d, 99)).mean()
        if lit < 0.97:
            for it in (0.6, 0.65, 0.55, 0.7, 0.3):
                o.intensity = it
                d, px = _grab(m, 256, 0.05)
                if (d > 0.3 * np.percentile(d, 99)).mean() > 0.97:
                    break
    except Exception:
        pass

    # 3 x 3 raster as a spiral: every step is a pure stage-x or pure stage-y move, so the image displacement
    # of each step gives the exact direction of that stage axis on the camera (the travel length is not exact)
    grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    tiles = []
    px = 0.0
    for (i, j) in grid:
        try:
            m.specimen.stage.absolute_move(StagePosition(x=x0 + i * step_nm * 1e-9, y=y0 + j * step_nm * 1e-9))
        except Exception:
            continue
        try:
            d, px = _grab(m, n, exposure)
        except Exception:
            continue
        tiles.append(dict(ij=(i, j), x=_prep(d)))
    # restore the instrument: stage, condenser, magnification, defocus
    restored = {}
    try:
        m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
        restored["stage"] = True
    except Exception:
        restored["stage"] = False
    restored["intensity"] = False
    restored["mag"] = False
    restored["defocus"] = False
    try:
        if "intensity" in saved:
            o.intensity = saved["intensity"]
            restored["intensity"] = True
    except Exception:
        pass
    try:
        if "mag" in saved:
            o.magnification.value = saved["mag"]
            restored["mag"] = True
    except Exception:
        pass
    try:
        if "defocus" in saved:
            o.focusing.tem.defocus = saved["defocus"]
            restored["defocus"] = True
    except Exception:
        pass
    try:
        if "defocus" in saved:
            restored["defocus_residual_nm"] = float((o.focusing.tem.defocus - saved["defocus"]) * 1e9)
    except Exception:
        pass
    if px <= 0 or len(tiles) == 0:
        return {"positions_nm": [], "error": "no images", "n_images": len(tiles), "restored": restored,
                "seconds": time.time() - t0}
    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug)
    res["restored"] = restored
    res["n_images"] = len(tiles) + 1
    res["pixel_size_nm"] = px * 1e9
    res["seconds"] = time.time() - t0
    if debug:
        res["tiles"] = [(t["ij"], t["x"].astype(np.float32)) for t in tiles]
        res["px"] = px; res["x0y0"] = (x0, y0)
    return res


def _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug=False, rule=None):
    """stitch the tiles, detect and classify particles; positions in stage nm."""
    rule = rule or RULE
    pxn = px * 1e9
    rod_mode = float(aspect[0]) >= 2.0

    # pairwise shifts between neighbours -> positions (least squares)
    idx = {t["ij"]: k for k, t in enumerate(tiles)}
    eqs = []
    for k, t in enumerate(tiles):
        i, j = t["ij"]
        for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
            if nb in idx:
                s, pk, ncc = _shift(t["x"], tiles[idx[nb]]["x"])
                if pk > 8 and ncc > 0.1:
                    # feature at p in tile k is at p+s in tile nb -> origin of nb = origin of k - s
                    eqs.append((k, idx[nb], -s, ncc))
    N = len(tiles)
    A = np.zeros((len(eqs) * 2 + 2, N * 2)); b = np.zeros(len(eqs) * 2 + 2)
    for e, (k, l, s, wt) in enumerate(eqs):
        for c in range(2):
            A[2 * e + c, 2 * l + c] = wt; A[2 * e + c, 2 * k + c] = -wt; b[2 * e + c] = wt * s[c]
    A[-2, 0] = 1; A[-1, 1] = 1
    off, *_ = np.linalg.lstsq(A, b, rcond=None)
    off = off.reshape(N, 2)  # (row, col) origin of each tile in tile-0 pixel frame
    linked = {0}
    for _ in range(N):
        for (k, l, s, wt) in eqs:
            if k in linked or l in linked:
                linked |= {k, l}

    # camera <-> stage axes from the pure-axis steps between consecutive tiles
    ux, uy = np.zeros(2), np.zeros(2)
    for k in range(1, N):
        if k not in linked or (k - 1) not in linked:
            continue
        di = tiles[k]["ij"][0] - tiles[k - 1]["ij"][0]
        dj = tiles[k]["ij"][1] - tiles[k - 1]["ij"][1]
        v = off[k] - off[k - 1]
        nv = np.hypot(*v)
        if nv < 1:
            continue
        if di != 0 and dj == 0:
            ux += np.sign(di) * v / nv
        elif dj != 0 and di == 0:
            uy += np.sign(dj) * v / nv
    axes_ok = bool(np.hypot(*ux) > 0 and np.hypot(*uy) > 0)
    if axes_ok:
        B = np.vstack([ux / np.hypot(*ux), uy / np.hypot(*uy)])  # rows: camera (row, col) direction of stage +x, +y
    else:
        B = np.eye(2)
    U, _, Vt = np.linalg.svd(B)
    Rimg = U @ Vt  # stage vector -> image vector (row, col) is v_stage @ Rimg; inverse is the transpose
    found = []
    edge = 10
    for k, t in enumerate(tiles):
        if k not in linked:
            continue
        if rod_mode:
            for (r, c, L, W, dep) in _detect_rods(t["x"], px):
                if L / max(W, 1e-6) < ROD_MIN_PROJ_ASPECT:
                    continue
                eqd, a, dd = _rod_size(L, W)
                de = min(r, c, n - 1 - r, n - 1 - c)
                if de < edge:
                    continue
                pr = off[k, 0] + r - (n - 1) / 2.0
                pc = off[k, 1] + c - (n - 1) / 2.0
                v = np.array([pr, pc]) * pxn @ Rimg.T
                found.append((v[0], v[1], eqd, a, de, dd, L, dep))
            continue
        for det in _detect(t["x"], px):
            r, c = det[:2]
            ca = _classify(*det[2:], rule=rule)
            if ca is None:
                continue
            eqd, a = ca
            de = min(r, c, n - 1 - r, n - 1 - c)
            if de < edge:
                continue
            pr = off[k, 0] + r - (n - 1) / 2.0
            pc = off[k, 1] + c - (n - 1) / 2.0
            v = np.array([pr, pc]) * pxn @ Rimg.T
            found.append((v[0], v[1], eqd, a, de) + tuple(det[2:]))
    # merge duplicates from overlaps: keep the copy farthest from its tile edge
    found.sort(key=lambda f: -f[4])
    kept = []
    for f in found:
        if all(math.hypot(f[0] - g[0], f[1] - g[1]) > max(0.5 * max(f[2], g[2]), 12.0) for g in kept):
            kept.append(f)
    pos = []
    for f in kept:
        vx, vy, eqd, a = f[:4]
        if not (size_nm[0] <= eqd <= size_nm[1] and aspect[0] <= a <= aspect[1]):
            continue
        if abs(vx) > 3000 or abs(vy) > 3000:
            continue
        pos.append([x0 * 1e9 + vx, y0 * 1e9 + vy])
    res = {"positions_nm": pos, "n_tiles": len(tiles), "n_linked": len(linked), "n_detected": len(kept),
           "n_returned": len(pos), "mode": "rods" if rod_mode else "round",
           "image_to_stage": Rimg.T.tolist(), "image_rotation_deg": math.degrees(math.atan2(Rimg[0, 1], Rimg[0, 0])),
           "axes_measured": axes_ok, "links": len(eqs),
           "link_ncc_median": float(np.median([e[3] for e in eqs])) if eqs else None,
           "rod_width_factor": ROD_WIDTH_FACTOR if rod_mode else None}
    if not axes_ok or len(linked) < len(tiles):
        res["warning"] = "axes not measured or tiles not linked: positions may be unreliable"
    if debug:
        res["detections"] = [[x0 * 1e9 + f[0], y0 * 1e9 + f[1]] + [float(v) for v in f[2:]] for f in kept]
    return res
