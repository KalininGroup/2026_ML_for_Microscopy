"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics
- Light oxide particles (MgO, ZnO) on carbon give almost no amplitude contrast in focus, so the image is taken
  under-focused: Fresnel fringes outline every particle edge (phase contrast). The fringe sits a distance w from the
  true edge, w grows with the defocus (w ~ sqrt(lambda |df|) or more, tens of percent of a nm per 0.1 um), so a blob
  outlined by the fringes is LARGER than the particle by an additive amount e = 2 w (not by a fixed factor).
  The start defocus is unknown (the readback is 0 whatever the true focus is), hence e would differ from run to run
  if the defocus were only stepped relative to the start.
- Therefore, first the true focus is found from the images: the variance of a flat-fielded image of the film is
  quadratic in defocus with its minimum at focus (weak-phase object; shot noise only adds a constant). A short
  through-focus scan of the start tile (5 images, 1024 px, 1 s; 4 more further out if the minimum is not bracketed)
  is fitted with a parabola. The working defocus is then a known step below that focus (-2 um), where the fringes
  are strong enough to see weak particles but e is only a few nm. The scan stays on the start tile: stage moves
  before the first tile would add the stage travel error to the reported frame.
- e is not taken from a table: it is measured in each run. The first tile is also imaged close to focus (-0.6 um
  from the fitted focus, where the outline is at the true edge to within ~1 nm and only the stronger particles
  show), and the same blobs are matched between the two images. e = median(area-equivalent diameter at working
  defocus - diameter near focus) over the matched blobs (separately for strongly absorbing, dark blobs when there
  are enough of them: dense particles have a stronger halo). If fewer than 8 blobs match, e falls back to the
  Fresnel estimate 2 sqrt(lambda |df|) (lambda = 2.508 pm at 200 kV) and the return value says so.
- True size = blob size - e. Compact blobs: eqd = area-equivalent diameter - e (a cube seen along an axis has a
  volume-equivalent diameter 10 % larger than its projected area-equivalent one, a randomly oriented cube 10 %
  smaller; this is within the +-0.5 px tolerance used and the 3x wide size window of the query, so no shape factor is
  applied). Elongated blobs (moment aspect > 1.6) are rods: width d = extent across - e, length L = extent along - e
  (both ends and both sides carry the fringe), eqd = (1.5 d^2 L)^(1/3), aspect = L/d. A rod tilted out of the
  image plane is seen shorter (aspect is a lower bound). Rods thinner than ~3 px are limited by the pixel size.
- Size tolerance: the edge position of a blob is known to +-0.5 px, so the window is widened by that amount.

Procedure
1. Set 20 kx, spread the beam until the camera field is evenly lit (incrementally from the start intensity).
2. Through-focus scan of the start tile -> focus (if it cannot be found, the start readback is used and the return
   value says so).
3. 3 x 3 raster (2 um step, 1024 px, ~2.9 nm/px, 4 s) at the working defocus; the first tile is the start tile.
   The stage travels only ~75-105 % of the commanded distance, so tiles are placed by phase correlation of the
   overlaps (alias chosen by the normalised correlation on the overlap), not by the stage readback. The raster is a
   spiral of pure stage-x / pure stage-y steps, so the image displacement of each step gives the camera direction of
   each stage axis (independent of the travel error): this is the image->stage matrix (rotation, mirroring).
4. Detect blobs (|local deviation| > 3 sigma, closing + hole filling; pieces of one weak cube merged by a coarser
   closing), calibrate e, classify, merge duplicates of the overlaps, return the positions.
5. Restore stage position, magnification, intensity and defocus readback.
Positions = start readback + image->stage matrix x (pixel offset from the first tile's centre) x pixel size.
Limitations (stated, not hidden): the readback is the commanded position, so the true start position differs by the
stage travel error of earlier moves (tens to hundreds of nm), which no image can reveal. Drift is ~0.2 nm in the
20 s of a run (a real instrument: ~0.1-1 nm/min after settling) and is absorbed by the tile registration. Cs and
astigmatism change fringe contrast by a few % at -2 um and are not corrected. The lens hysteresis of the defocus
changes (a few nm) cannot be read back; the defocus readback is restored to its start value and the returned
`defocus_residual_note` says that the true residual is unknown.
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
LAMBDA_M = 2.508e-12        # electron wavelength at 200 kV (only used for the fallback estimate of e)
ROD_ASP = 1.6               # moment aspect above which a blob is treated as a rod
EDGE_PX = 0.5               # edge localisation error of a blob outline (px)
MIN_PAIRS = 8               # matched blobs needed to measure e in situ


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


def _contrast(d):
    """standard deviation of the flat-fielded image (borders cut): quadratic in defocus around focus."""
    bg = ndi.gaussian_filter(d, 25)
    x = d / np.maximum(bg, 1e-9) - 1.0
    k = 20
    x = x[k:-k, k:-k]
    return float(x.std())


def _measure(sub_mask, sl, r, sig, pxn):
    rr, cc = np.nonzero(sub_mask)
    rr = rr + sl[0].start; cc = cc + sl[1].start
    area = len(rr)
    r0, c0 = rr.mean(), cc.mean()
    if area > 2:
        cov = np.cov(np.vstack([rr - r0, cc - c0]))
        w, v = np.linalg.eigh(cov)
        order = np.argsort(w)[::-1]
        ev = w[order]; vec = v[:, order]
        p1 = (rr - r0) * vec[0, 0] + (cc - c0) * vec[1, 0]
        p2 = (rr - r0) * vec[0, 1] + (cc - c0) * vec[1, 1]
        Lx = (p1.max() - p1.min() + 1.0) * pxn
        Wx = (p2.max() - p2.min() + 1.0) * pxn
    else:
        ev = np.array([1.0, 1.0]); Lx = Wx = pxn
    L = 4.0 * math.sqrt(max(ev[0], 1e-6)) * pxn
    W = 4.0 * math.sqrt(max(ev[1], 1e-6)) * pxn
    dA = math.sqrt(4 * area * pxn ** 2 / math.pi)
    dark = float(r[rr, cc].mean() / sig)
    return r0, c0, dA, L, W, dark, Lx, Wx


def _detect(x, px, k=3.0, close_fine=4, close_coarse=9, dark_au=-2.5, rod_asp=1.9):
    """Blobs in one tile: list of (row, col, dA, L, W, dark, Lext, Wext) (nm; dark = mean deviation / noise).
    Under-focus makes every particle edge a Fresnel fringe: |local deviation| > k sigma marks the edges, closing +
    hole filling turns them into blob areas. Large weak (light-element) cubes often show only their outline; their
    pieces are merged with a coarser closing."""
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
            m_ = _measure(sub, sl, r, sig, pxn)
            r0, c0, dA, L, W, dark, Lx, Wx = m_
            if dark > dark_au and dA < 150:
                asp = L / max(W, 1e-6)
                if asp < rod_asp:
                    out.append(m_)
                    continue
        for kk in ks:
            sl = fsl[kk - 1]
            sub = fl[sl] == kk
            if sub.sum() < 6:
                continue
            out.append(_measure(sub, sl, r, sig, pxn))
    return out


def _calibrate_e(work, ref, pxn):
    """e (nm) = median (blob diameter at working defocus - blob diameter near focus) over blobs found in both
    images at the same place (same stage position). Returns (e_all, e_dark, n_all, n_dark)."""
    if not work or not ref:
        return None, None, 0, 0
    W = np.array([[d[0], d[1], d[2], d[3], d[4], d[5]] for d in work])
    R = np.array([[d[0], d[1], d[2], d[3], d[4], d[5]] for d in ref])
    diffs, darks = [], []
    for q in R:
        if q[2] < 2.0 * pxn or q[3] / max(q[4], 1e-6) > ROD_ASP:
            continue
        dist = np.hypot(W[:, 0] - q[0], W[:, 1] - q[1])
        j = int(np.argmin(dist))
        if dist[j] > 1.5 or W[j, 3] / max(W[j, 4], 1e-6) > ROD_ASP:
            continue
        diffs.append(W[j, 2] - q[2]); darks.append(W[j, 5])
    diffs = np.array(diffs); darks = np.array(darks)
    if len(diffs) == 0:
        return None, None, 0, 0
    e_all = float(np.median(diffs))
    dk = darks < -1.5
    e_dark = float(np.median(diffs[dk])) if dk.sum() >= MIN_PAIRS else None
    return e_all, e_dark, int(len(diffs)), int(dk.sum())


def _estimate(det, e_all, e_dark, pxn):
    """(eqd, aspect, d_lo, d_hi-ish tolerance bundle) from one blob: returns (eqd, aspect, eqd_lo, eqd_hi, a_lo, a_hi)
    where the lo / hi values cover the +-EDGE_PX edge localisation error."""
    r0, c0, dA, L, W, dark, Lx, Wx = det
    e = e_dark if (e_dark is not None and dark < -1.5) else e_all
    t = EDGE_PX * pxn
    floor = 1.0 * pxn
    asp_blob = L / max(W, 1e-6)
    if asp_blob > ROD_ASP:
        d = max(Wx - e, floor); Ll = max(Lx - e, d)
        eq = (1.5 * d * d * Ll) ** (1.0 / 3.0)
        d_lo, d_hi = max(d - t, floor), d + t
        L_lo, L_hi = max(Ll - t, d_lo), Ll + t
        eq_lo = (1.5 * d_lo * d_lo * L_lo) ** (1.0 / 3.0)
        eq_hi = (1.5 * d_hi * d_hi * L_hi) ** (1.0 / 3.0)
        return eq, Ll / d, eq_lo, eq_hi, L_lo / d_hi, L_hi / d_lo
    D = max(dA - e, floor)
    return D, 1.0, max(D - t, floor), D + t, 1.0, 1.0


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), step_nm=2000.0, n=1024, exposure=4.0,
        work_defocus_um=-2.0, ref_defocus_um=-0.6, mag=20000, debug=False):
    m = microscope
    t0 = time.time()
    notes = []
    n_img = 0
    p0 = m.specimen.stage.position
    x0, y0 = p0.x, p0.y
    f_tem = m.optics.focusing.tem
    try:
        mag0 = m.optics.magnification.value
    except Exception:
        mag0 = None
    try:
        int0 = float(m.optics.intensity)
    except Exception:
        int0 = None
    try:
        f0 = float(f_tem.defocus)
    except Exception:
        f0 = 0.0
    try:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    except Exception:
        notes.append("magnification not set")

    # 1. spread the beam so that the whole field is lit (increase the intensity from where it is)
    lit_ok = False
    try:
        it = int0 if int0 is not None else 0.45
        for _ in range(14):
            d, px = _grab(m, 256, 0.05); n_img += 1
            if (d > 0.3 * np.percentile(d, 99)).mean() > 0.97:
                lit_ok = True
                break
            it += 0.03
            m.optics.intensity = it
    except Exception:
        pass
    if not lit_ok:
        notes.append("field not evenly lit")

    # 2. through-focus scan of the start tile (contrast^2 is quadratic in defocus, minimum at focus)
    # The scan is done on the start tile only: any stage move before the first tile would add the stage travel error
    # to the frame in which the positions are reported.
    def scan(offsets_um):
        cs = []
        for o in offsets_um:
            f_tem.defocus = f0 + o * 1e-6
            d, _ = _grab(m, 1024, 1.0)
            cs.append(_contrast(d))
        return np.array(offsets_um), np.array(cs)

    focus_um = None
    scan_info = None
    try:
        offs, cs = scan([-2.0, -1.0, 0.0, 1.0, 2.0]); n_img += 5
        a, b, c = np.polyfit(offs, cs ** 2, 2)
        if a > 0 and (cs ** 2).max() > 1.25 * (cs ** 2).min() and -2.3 <= -b / (2 * a) <= 2.3:
            focus_um = float(-b / (2 * a))
            scan_info = [float(q) for q in cs]
        else:
            # minimum not bracketed (or too flat): add points further out and fit all of them
            offs2, cs2 = scan([-4.0, -3.0, 3.0, 4.0]); n_img += 4
            offs = np.concatenate([offs, offs2]); cs = np.concatenate([cs, cs2])
            a, b, c = np.polyfit(offs, cs ** 2, 2)
            if a > 0 and (cs ** 2).max() > 1.25 * (cs ** 2).min() and -4.3 <= -b / (2 * a) <= 4.3:
                focus_um = float(-b / (2 * a))
                scan_info = [float(q) for q in cs]
    except Exception:
        pass
    if focus_um is None:
        focus_um = 0.0
        notes.append("focus not found: start readback used as focus")

    # 3. raster at the working defocus; the first tile is the start tile, then the near-focus reference of it
    f_work = f0 + (focus_um + work_defocus_um) * 1e-6
    f_ref = f0 + (focus_um + ref_defocus_um) * 1e-6
    grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    tiles = []
    ref_img = None
    px = 2.936e-9
    for (i, j) in grid:
        try:
            f_tem.defocus = f_work
            m.specimen.stage.absolute_move(StagePosition(x=x0 + i * step_nm * 1e-9, y=y0 + j * step_nm * 1e-9))
        except Exception:
            continue
        try:
            d, px = _grab(m, n, exposure); n_img += 1
        except Exception:
            continue
        tiles.append(dict(ij=(i, j), x=_prep(d)))
        if (i, j) == (0, 0):
            try:
                f_tem.defocus = f_ref
                dr, _ = _grab(m, n, exposure); n_img += 1
                ref_img = _prep(dr)
                f_tem.defocus = f_work
            except Exception:
                notes.append("reference image failed")
    # restore
    try:
        m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
    except Exception:
        notes.append("stage not restored")
    try:
        f_tem.defocus = f0
    except Exception:
        notes.append("defocus not restored")
    try:
        if int0 is not None:
            m.optics.intensity = int0
    except Exception:
        notes.append("intensity not restored")
    try:
        if mag0 is not None:
            m.optics.magnification.value = mag0
    except Exception:
        notes.append("magnification not restored")

    # 4. calibrate the fringe inflation e in situ
    pxn = px * 1e9
    e_all = e_dark = None
    n_pairs = n_dark_pairs = 0
    e_source = "none"
    if tiles and ref_img is not None and tiles[0]["ij"] == (0, 0):
        try:
            e_all, e_dark, n_pairs, n_dark_pairs = _calibrate_e(_detect(tiles[0]["x"], px), _detect(ref_img, px), pxn)
        except Exception:
            e_all = None
    if e_all is not None and n_pairs >= MIN_PAIRS:
        e_source = "measured"
        e_all = max(e_all, 0.0)
        if e_dark is not None:
            e_dark = max(e_dark, 0.0)
    else:
        e_all = 2.0 * math.sqrt(LAMBDA_M * abs(work_defocus_um) * 1e-6) * 1e9
        e_dark = None
        e_source = "optical estimate 2 sqrt(lambda |df|)"
        notes.append("e not measured (%d matched blobs)" % n_pairs)

    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, e_all, e_dark, debug)
    res.update({"focus_offset_um": focus_um, "contrast_scan": scan_info, "working_defocus_um": work_defocus_um,
                "fringe_inflation_nm": e_all, "fringe_inflation_dark_nm": e_dark, "inflation_source": e_source,
                "inflation_pairs": n_pairs, "inflation_dark_pairs": n_dark_pairs, "pixel_nm": pxn,
                "n_images": n_img, "notes": notes,
                "restored": "stage, magnification, intensity and defocus readback set back to the start values",
                "defocus_residual_note": "true residual defocus after the excursion cannot be read back (lens hysteresis)"})
    res["seconds"] = time.time() - t0
    if debug:
        res["tiles"] = [(t["ij"], t["x"].astype(np.float32)) for t in tiles]
        res["x0y0"] = (x0, y0)
    return res


def _analyse(tiles, px, n, x0, y0, size_nm, aspect, e_all, e_dark, debug=False):
    """stitch the tiles, detect and classify particles; positions in stage nm."""
    pxn = px * 1e9
    idx = {t["ij"]: k for k, t in enumerate(tiles)}
    eqs = []
    for k, t in enumerate(tiles):
        i, j = t["ij"]
        for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
            if nb in idx:
                s, pk, ncc = _shift(t["x"], tiles[idx[nb]]["x"])
                if pk > 8 and ncc > 0.1:
                    eqs.append((k, idx[nb], -s, ncc))
    N = len(tiles)
    if N == 0:
        return {"positions_nm": [], "n_tiles": 0, "n_detected": 0, "error": "no tiles acquired"}
    A = np.zeros((len(eqs) * 2 + 2, N * 2)); b = np.zeros(len(eqs) * 2 + 2)
    for e, (k, l, s, wt) in enumerate(eqs):
        for c in range(2):
            A[2 * e + c, 2 * l + c] = wt; A[2 * e + c, 2 * k + c] = -wt; b[2 * e + c] = wt * s[c]
    A[-2, 0] = 1; A[-1, 1] = 1
    off, *_ = np.linalg.lstsq(A, b, rcond=None)
    off = off.reshape(N, 2)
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
        B = np.vstack([ux / np.hypot(*ux), uy / np.hypot(*uy)])
    else:
        B = np.eye(2)
    U, _, Vt = np.linalg.svd(B)
    Rimg = U @ Vt
    found = []
    edge = 10
    for k, t in enumerate(tiles):
        if k not in linked:
            continue
        for det in _detect(t["x"], px):
            r, c = det[:2]
            est = _estimate(det, e_all, e_dark, pxn)
            de = min(r, c, n - 1 - r, n - 1 - c)
            if de < edge or det[3] > 300.0:      # very long objects are hole edges of the support film
                continue
            pr = off[k, 0] + r - (n - 1) / 2.0
            pc = off[k, 1] + c - (n - 1) / 2.0
            v = np.array([pr, pc]) * pxn @ Rimg.T
            found.append((v[0], v[1], est[0], est[1], de) + tuple(est[2:]))
    found.sort(key=lambda f: -f[4])
    kept = []
    for f in found:
        if all(math.hypot(f[0] - g[0], f[1] - g[1]) > max(0.5 * max(f[2], g[2]), 12.0) for g in kept):
            kept.append(f)
    pos = []
    for f in kept:
        vx, vy, eqd, a, de, eq_lo, eq_hi, a_lo, a_hi = f
        if eq_hi < size_nm[0] or eq_lo > size_nm[1]:
            continue
        if a_hi < aspect[0] or a_lo > aspect[1]:
            continue
        if abs(vx) > 3000 or abs(vy) > 3000:
            continue
        pos.append([x0 * 1e9 + vx, y0 * 1e9 + vy])
    res = {"positions_nm": pos, "n_tiles": len(tiles), "n_detected": len(kept),
           "image_to_stage": Rimg.T.tolist(), "links": len(eqs), "axes_measured": axes_ok,
           "tiles_linked": len(linked)}
    if debug:
        res["detections"] = [[x0 * 1e9 + f[0], y0 * 1e9 + f[1]] + [float(v) for v in f[2:]] for f in kept]
    return res
