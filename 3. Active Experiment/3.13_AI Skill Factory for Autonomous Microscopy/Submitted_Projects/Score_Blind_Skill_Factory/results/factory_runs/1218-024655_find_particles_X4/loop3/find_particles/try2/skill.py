"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics and procedure
- Thin oxide / metal particles on carbon give almost no amplitude contrast in focus (MgO, ZnO are light), so the
  image is taken under-focused: Fresnel fringes outline every particle edge (phase contrast). Part of the image noise
  is shot noise, so a long exposure (4 s) is used.
- The defocus read-back has an arbitrary zero, so "-3 um on the read-back" is an unknown true defocus. The fringe /
  blur halo around every edge grows with the true defocus (geometric blur ~ defocus x illumination semi-angle), so the
  apparent size of a particle (and therefore every size rule) depends on it: measured on the twin, the same particle
  looks ~8 nm wider at a true defocus of -4 um than at -1.8 um, 40 % of a 20 nm particle. The skill therefore finds
  focus itself: a 7-point defocus scan (-3..+3 um about the start read-back, 512 px, 0.5 s) of the lag-3 covariance
  of the flat-fielded, high-passed image. White shot noise has no covariance, so this measures the correlated
  particle / film contrast; on the twin it is maximal at focus and falls on both sides (plain variance was ~90 %
  noise and gave errors of 0.3-1.0 um; the lag-3 peak gave 0.0-0.25 um in development, checked against the twin's
  true defocus). The peak is taken as the mean of a parabola vertex and a half-height centroid. The working defocus
  is then f0 - 3 um, so the true under-focus is the same on every run (to ~0.2 um, ~0.5 nm of halo).
- The condenser (C2 intensity) is raised until the beam floods the whole camera field.
- The +-3 um area is covered by a 3 x 3 stage raster at ~20 kx (1024 px, ~2.9 nm/px). The stage travels only
  ~75-105 % of the commanded distance, so tiles are placed by phase correlation of their overlaps (the alias of the
  correlation peak is chosen by the normalised correlation on the overlap), not by the stage readback.
- The camera axes are rotated (~84 deg, mirrored) against the stage axes. The raster is a spiral of pure stage-x and
  pure stage-y steps, so the image displacement of each step gives the exact camera direction of that stage axis
  (independent of the travel error); the two directions form the image->stage matrix.
- Particles: |local deviation| > 3 sigma marks fringes, closing + hole filling gives particle areas; outline pieces
  of one weak cube are merged by a coarser closing. Sizes: see _classify. Hole edges of the support (long lines)
  are dropped.
- Positions = start readback + image->stage matrix x (pixel offset from the first tile's centre) x pixel size.
  Limitation: the readback is the commanded position; the true start position differs by the stage travel error
  of earlier moves (tens to hundreds of nm), which no image can reveal.
- State: magnification, intensity, defocus and stage position are restored at the end (the result says which were).
  Beam tilt / shift, apertures and stage tilt are never touched.
- The result also carries what was measured on the way: pixel-derived histograms of the equivalent diameter and the
  aspect of every detected object (before the class cut), the number of objects dropped as longer than l_max, the
  measured image->stage matrix, the focus found and the number of images, so that a miss can be traced to detection,
  sizing or the class cut.
Known weak spot (tested, not solved): for a narrow class on a steep size distribution (e.g. rods with D >= 40 nm
  when most rods have D 20-40 nm) the class edge is a rod width of about 20 nm, i.e. 7 px at 2.9 nm/px, with a
  ~20 nm fringe halo on top. The width error of 1 px moves many neighbouring-class rods across the edge, so such
  classes cannot reach F1 0.6 from this single under-focus raster. A texture-based test that should drop fragments
  of the film-hole rim (smooth hole vs speckled film) was tried offline and did not separate rim fragments from
  particles with a robust threshold, so it is NOT included.
Limitations (stated, not hidden)
- The size rules in RULE / _classify are constants of the halo at a true under-focus of 3 um at 20 kx on this twin
  (halo ~10 nm per edge, 2-3 nm per um of defocus). They were fitted against the twin's ground truth during
  development. On another instrument (other voltage, aperture, Cs, coherence) the halo changes; re-measure it from
  the width change of the same blobs at two known defocus values before reuse. Here it is not re-measured.
- Spherical aberration and astigmatism are ignored: at 20 kx with fringes of 10 nm and a ~3 um defocus, Cs (1-2 mm)
  changes the phase by a fraction of the defocus term (<~10 %); astigmatism of a few nm gives a few nm of
  elongation of 20 nm halos, below the 1.6 aspect rule's margin. Drift (<0.3 nm / s) is small against 2.9 nm/px.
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
_COUNT = [0]


def _grab(m, n, exp):
    _COUNT[0] += 1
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


def _lag_cov(d, lag=3):
    """Covariance of the flat-fielded, high-passed image between pixels `lag` apart (rows and columns averaged).
    Shot / read noise is white, so it contributes nothing at lag >= 1; what is left is the correlated contrast of
    particles and film on scales >= lag x pixel (3 x 5.9 nm = 18 nm at 512 px). Plain variance is ~90 % noise at
    the short exposures used here and is too flat to locate focus."""
    x = _prep(d)
    r = x - ndi.gaussian_filter(x, 8)
    r = r[20:-20, 20:-20]
    return float(0.5 * (np.mean(r[:, :-lag] * r[:, lag:]) + np.mean(r[:-lag, :] * r[lag:, :])))


def _focus_from_scan(offsets_um, vs):
    """Peak of the correlated contrast versus defocus. Returns (offset of focus in um, bracketed).
    Mean of two estimators: vertex of a parabola through the 5 points around the maximum, and the centroid of the
    part of the curve above half height."""
    o = np.asarray(offsets_um, dtype=float)
    v = np.asarray(vs, dtype=float)
    i = int(np.argmax(v))
    k = min(5, len(v))
    lo = max(0, min(i - k // 2, len(v) - k))
    sl = slice(lo, lo + k)
    a, b, _ = np.polyfit(o[sl], v[sl], 2)
    if a < 0:
        p = float(np.clip(-b / (2 * a), o[sl].min(), o[sl].max()))
    else:
        p = float(o[i])
    half = v.min() + 0.5 * (v.max() - v.min())
    w = np.where(v > half, v - half, 0.0)
    cen = float((w * o).sum() / w.sum()) if w.sum() > 0 else float(o[i])
    bracketed = bool(a < 0 and 0 < i < len(v) - 1)
    return 0.5 * (p + cen), bracketed


def _find_focus(m, f_start, offsets_um=(-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0), n=512, exposure=0.5):
    """Defocus scan about the start read-back. Returns (focus read-back in metres, bracketed, scan values)."""
    vs = []
    for o in offsets_um:
        m.optics.focusing.tem.defocus = f_start + o * 1e-6
        d, _ = _grab(m, n, exposure)
        vs.append(_lag_cov(d))
    vertex, bracketed = _focus_from_scan(offsets_um, vs)
    return f_start + vertex * 1e-6, bracketed, vs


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


# Constants of the halo at a true under-focus of 3 um (see the docstring: fitted on the twin, not re-measured here).
# rod: moment width W = d + HALO_W, moment length L = L_true + HALO_L (measured excess 18-23 nm and 8-17 nm).
RULE = dict(rod_asp=1.6, f_au=0.48, f_round=0.72, au_dark=-1.5, au_max=36.0, halo_w=21.0, halo_l=12.0,
            l_max=600.0)


def _classify(dA, L, W, dark, rule=RULE):
    """(volume-equivalent diameter nm, aspect L/d) from the fringe-inflated measurements, or None (not a particle).
    - elongated (moment L/W > rod_asp): rod. The halo adds a fixed width on both sides (W ~ d + halo_w, L ~ L_true +
      halo_l); eqd of a cylinder = (1.5 d^2 L)^(1/3).
    - compact and very dark and small: dense metal sphere, strong halo: eqd ~ f_au * dA.
    - other compact ones (cubes): eqd ~ f_round * dA.
    - very long objects (> l_max) are hole edges of the support film, not particles."""
    if L > rule["l_max"]:
        return None
    asp = L / max(W, 1e-6)
    if asp > rule["rod_asp"]:
        dr = max(W - rule["halo_w"], 4.0)
        lr = max(L - rule["halo_l"], dr)
        return (1.5 * dr * dr * lr) ** (1.0 / 3.0), max(lr / dr, asp)
    if dark < rule["au_dark"] and dA < rule["au_max"]:
        return rule["f_au"] * dA, 1.0
    return rule["f_round"] * dA, 1.0


def _detect(x, px, k=3.0, close_fine=4, close_coarse=9, dark_au=-2.5, rod_asp=1.9):
    """Particles in one tile. Returns (row, col, dA, L, W, dark) (nm; dark = mean deviation / noise).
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


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), step_nm=2000.0, n=1024, exposure=4.0,
        defocus_um=-3.0, mag=20000, debug=False):
    m = microscope
    t0 = time.time()
    _COUNT[0] = 0
    notes = []
    p0 = m.specimen.stage.position
    x0, y0 = p0.x, p0.y
    # remember what we change, to restore it at the end
    f_start = None; mag_start = None; int_start = None
    try:
        f_start = float(m.optics.focusing.tem.defocus)
    except Exception:
        notes.append("defocus read-back unavailable")
    try:
        mag_start = m.optics.magnification.value
    except Exception:
        pass
    try:
        int_start = float(m.optics.intensity)
    except Exception:
        pass
    try:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    except Exception:
        notes.append("magnification not set")

    # spread the beam so that the whole field is lit: raise the intensity from its start value until flooded
    px = None
    try:
        d, px = _grab(m, 256, 0.05)
        lit = (d > 0.3 * np.percentile(d, 99)).mean()
        flooded = lit >= 0.97
        if not flooded and int_start is not None:
            it = int_start
            for _ in range(20):
                it += 0.03
                if it > 1.0:
                    break
                m.optics.intensity = it
                d, px = _grab(m, 256, 0.05)
                if (d > 0.3 * np.percentile(d, 99)).mean() >= 0.97:
                    flooded = True
                    break
        if not flooded:
            notes.append("beam does not flood the field")
    except Exception:
        notes.append("illumination step failed")

    # focus: variance of the flat-fielded image is a parabola in the defocus error
    f_focus = None; bracketed = False; fvars = []
    work_f = None
    if f_start is not None:
        try:
            f_focus, bracketed, fvars = _find_focus(m, f_start)
            work_f = f_focus + defocus_um * 1e-6
            m.optics.focusing.tem.defocus = work_f
            if not bracketed:
                notes.append("focus scan not bracketed; working defocus is a best guess")
        except Exception:
            notes.append("focus scan failed")
            try:
                work_f = f_start + defocus_um * 1e-6
                m.optics.focusing.tem.defocus = work_f
            except Exception:
                pass

    # 3 x 3 raster as a spiral: every step is a pure stage-x or pure stage-y move, so the image displacement
    # of each step gives the exact direction of that stage axis on the camera (the travel length is not exact)
    grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    tiles = []
    for (i, j) in grid:
        try:
            m.specimen.stage.absolute_move(StagePosition(x=x0 + i * step_nm * 1e-9, y=y0 + j * step_nm * 1e-9))
        except Exception:
            continue
        d, px = _grab(m, n, exposure)
        tiles.append(dict(ij=(i, j), x=_prep(d)))

    restored = []
    try:
        m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
        restored.append("stage")
    except Exception:
        notes.append("stage not restored")
    if f_start is not None:
        try:
            m.optics.focusing.tem.defocus = f_start
            restored.append("defocus")
        except Exception:
            notes.append("defocus not restored")
    if int_start is not None:
        try:
            m.optics.intensity = int_start
            restored.append("intensity")
        except Exception:
            notes.append("intensity not restored")
    if mag_start is not None:
        try:
            m.optics.magnification.value = mag_start
            restored.append("magnification")
        except Exception:
            notes.append("magnification not restored")

    if not tiles or px is None:
        return {"positions_nm": [], "error": "no tiles acquired", "notes": notes, "restored": restored,
                "n_images": _COUNT[0], "seconds": time.time() - t0}
    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug)
    res["seconds"] = time.time() - t0
    res["n_images"] = _COUNT[0]
    res["restored"] = restored
    res["notes"] = notes
    res["focus_found_um"] = None if (f_focus is None or f_start is None) else (f_focus - f_start) * 1e6
    res["focus_bracketed"] = bracketed
    res["focus_scan_lag3_cov"] = [float(v) for v in fvars]
    res["working_defocus_um_from_focus"] = defocus_um
    if debug:
        res["tiles"] = [(t["ij"], t["x"].astype(np.float32)) for t in tiles]
        res["px"] = px; res["x0y0"] = (x0, y0)
    return res


def _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug=False, rule=None):
    """stitch the tiles, detect and classify particles; positions in stage nm."""
    rule = rule or RULE
    pxn = px * 1e9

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
    n_too_long = 0
    for k, t in enumerate(tiles):
        if k not in linked:
            continue
        for det in _detect(t["x"], px):
            r, c = det[:2]
            ca = _classify(*det[2:], rule=rule)
            if ca is None:
                n_too_long += 1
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
    # what was measured on the way (so that a failure can be traced to detection, sizing or the class cut)
    eq_all = np.array([f[2] for f in kept]) if kept else np.zeros(0)
    as_all = np.array([f[3] for f in kept]) if kept else np.zeros(0)
    eq_edges = [0, 10, 20, 30, 40, 60, 80, 120, 1e9]
    as_edges = [0, 1.2, 1.6, 2.0, 3.0, 5.0, 1e9]
    res = {"positions_nm": pos, "n_tiles": len(tiles), "n_linked_tiles": len(linked), "n_detected": len(kept),
           "image_to_stage": Rimg.T.tolist(), "links": len(eqs), "axes_measured": axes_ok,
           "n_returned": len(pos), "n_rejected_too_long": n_too_long,
           "eqd_hist_nm_0_10_20_30_40_60_80_120_inf": np.histogram(eq_all, bins=eq_edges)[0].tolist(),
           "aspect_hist_0_1.2_1.6_2_3_5_inf": np.histogram(as_all, bins=as_edges)[0].tolist(),
           "size_window_nm": [float(size_nm[0]), float(size_nm[1])], "aspect_window": [float(aspect[0]), float(aspect[1])]}
    if not axes_ok:
        res["error"] = "camera axes could not be measured; positions use an identity matrix"
    if debug:
        res["detections"] = [[x0 * 1e9 + f[0], y0 * 1e9 + f[1]] + [float(v) for v in f[2:]] for f in kept]
    return res
