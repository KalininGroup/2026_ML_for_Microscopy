"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics and procedure
- Thin oxide / metal particles on carbon give almost no amplitude contrast in focus (MgO, ZnO are light), so the
  image is taken strongly under-focused: Fresnel fringes outline every particle edge (phase contrast). The fringe
  halo widens every edge by about (under-focus x illumination semi-angle), so the TRUE under-focus must be known.
  The defocus read-back has an arbitrary zero (it was seen to start anywhere within about +-1.3 um of the true
  focus), so the focus is MEASURED first: the RMS contrast of a flat-fielded 512 px image is smallest at focus for
  weak-phase specimens, and a 5-point scan over +-3 um with a parabola fit gives its position (0.3 s per image).
  The working defocus is then 3.3 um below that minimum, the same in every run.
  Part of the image noise is shot noise, so a long exposure (4 s) is used.
- The condenser (C2 intensity) is raised from its start value until the whole camera field is lit (measured on a
  small 256 px image), so that the illumination is flat over a tile.
- The +-3 um area is covered by a 3 x 3 stage raster at ~20 kx (1024 px, ~2.9 nm/px). The tile step is 2/3 of the
  field of view measured from the pixel size (33 % overlap). The stage travels only ~75-105 % of the commanded
  distance, so tiles are placed by phase correlation of their overlaps (the alias of the correlation peak is chosen
  by the normalised correlation on the overlap), not by the stage readback.
- The camera axes are rotated and mirrored against the stage axes. The raster is a spiral of pure stage-x and
  pure stage-y steps, so the image displacement of each step gives the camera direction of that stage axis
  (independent of the travel error); the two directions form the image->stage matrix. If it cannot be measured the
  result says so ("axes_measured": False, "error") instead of silently assuming an orientation.
- Particles: |local deviation| > 3 sigma marks fringes, closing + hole filling gives particle areas; outline pieces
  of one weak cube are merged by a coarser closing. Sizes: see _classify. Hole edges of the support (long lines)
  are dropped.
- Positions = start readback + image->stage matrix x (pixel offset from the first tile's centre) x pixel size.
  Limitation: the readback is the commanded position; the true start position differs by the stage travel error
  of earlier moves (tens to hundreds of nm), which no image can reveal.
- At the end the stage position, defocus, condenser intensity and magnification are put back to their start
  values; "restored" lists only the items that really went back.

Known limitations (reported in the result, not hidden)
- The sizing factors in RULE were calibrated on the twin (area-equivalent diameter of the fringe-inflated blob ->
  volume-equivalent diameter, at an under-focus of about 3 um). They depend on the fringe halo (voltage,
  illumination semi-angle, true under-focus) and would have to be re-measured on another instrument; the halo is NOT
  measured here. A scan with two defocus values would measure it, at the cost of one more tile-sized image.
- The focus is a 5-point contrast-minimum scan on 512 px images; its position is uncertain by a few tens of nm
  (flat curve, image noise), i.e. well below 0.5 nm of halo per edge at a few mrad. If the minimum is not
  bracketed inside +-3 um the lowest-contrast point is used and "focus_measured": False is returned with a note.
- Narrow classes on a steep size distribution (for example 40-120 nm rods among about 1000 objects) are weak:
  most returned objects can be of a neighbouring class. "low_confidence" is set for elongated queries of large size.
- Dense neighbours that touch are not separated, and the defocus-dependent halo is ignored for the aspect ratio
  of compact blobs (they get aspect 1.0).
- Tiny movements of the beam with the condenser (intensity walk) are ignored: the measured frame is the image
  itself, and matches were far above chance in development (the shift of the whole image cancels in the
  start-readback + image-position frame).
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
_N_GRABS = [0]


def _grab(m, n, exp):
    im = m.acquisition.acquire_camera_image(CAM, n, exp)
    _N_GRABS[0] += 1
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


RULE = dict(rod_asp=1.6, f_au=0.48, f_round=0.72, au_dark=-1.5, au_max=36.0, f_rodk=0.9, l_max=300.0)


def _classify(dA, L, W, dark, rule=RULE):
    """(volume-equivalent diameter nm, aspect L/d) from the fringe-inflated measurements, or None (not a particle).
    - elongated (moment L/W > rod_asp): rod. Fringes add ~1x the width on each side (W ~ 2.16 d + 1.9 nm) and the
      projected length is a bit short (L ~ 1.16 L_true - 8.5 nm); eqd of a cylinder = (1.5 d^2 L)^(1/3).
    - compact and very dark and small: dense metal sphere, strong halo: eqd ~ f_au * dA.
    - other compact ones (cubes): eqd ~ f_round * dA.
    - very long objects (> l_max) are hole edges of the support film, not particles (the cap is reported).
    Factors were calibrated on the twin during development (see the docstring: not re-measured here)."""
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


def _find_focus(m, df0, span_um=3.0, n_pts=5):
    """Defocus (um, relative to df0) of the RMS-contrast minimum of a flat-fielded 512 px image (parabola fit of the
    contrast variance versus defocus). Returns (vertex_um, bracketed, offsets, variances)."""
    offs = np.linspace(-span_um, span_um, n_pts)
    var = []
    for o in offs:
        m.optics.focusing.tem.defocus = df0 + o * 1e-6
        d, _px = _grab(m, 512, 0.3)
        x = d / np.maximum(ndi.gaussian_filter(d, 30), 1e-9) - 1.0
        var.append(float(x.var()))
    var = np.array(var)
    a, b, c = np.polyfit(offs, var, 2)
    if a > 0:
        v = -b / (2 * a)
        if abs(v) <= span_um:
            return float(v), True, offs, var
    return float(offs[int(np.argmin(var))]), False, offs, var


def _lit_fraction(d):
    return float((d > 0.3 * np.percentile(d, 99)).mean())


def _flood_beam(m, i_start):
    """raise the condenser intensity from its start value in steps of 0.03 until the whole camera field is lit
    (256 px images, 0.05 s). Returns (intensity, lit fraction)."""
    it = float(i_start)
    lit = 0.0
    for _ in range(14):
        d, _px = _grab(m, 256, 0.05)
        lit = _lit_fraction(d)
        if lit >= 0.97 or it >= 0.95:
            break
        it = min(it + 0.03, 0.95)
        m.optics.intensity = it
    return it, lit


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), step_nm=None, n=1024, exposure=4.0,
        defocus_below_focus_um=3.3, mag=20000, debug=False):
    m = microscope
    t0 = time.time()
    _N_GRABS[0] = 0
    notes = []
    p0 = m.specimen.stage.position
    x0, y0 = p0.x, p0.y
    # remember what is changed, so that it can be put back
    mag0 = None
    try:
        mag0 = m.optics.magnification.value
    except Exception:
        notes.append("magnification readback failed")
    i0 = None
    try:
        i0 = float(m.optics.intensity)
    except Exception:
        notes.append("intensity readback failed")
    df0 = None
    try:
        df0 = float(m.optics.focusing.tem.defocus)
    except Exception:
        notes.append("defocus readback failed")
    try:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    except Exception:
        notes.append("magnification not set")

    it_used, lit = i0, 0.0
    try:
        it_used, lit = _flood_beam(m, i0 if i0 is not None else 0.5)
    except Exception:
        notes.append("flooding the beam failed")
    if lit < 0.97:
        notes.append("field not fully lit (lit fraction %.2f)" % lit)

    # focus from the contrast minimum of the lit field, then a fixed under-focus relative to it
    focus_um, focus_ok = 0.0, False
    try:
        if df0 is not None:
            focus_um, focus_ok, _o, _v = _find_focus(m, df0)
            if not focus_ok:
                notes.append("contrast minimum not bracketed; used the lowest-contrast read-back as focus")
            m.optics.focusing.tem.defocus = df0 + (focus_um - defocus_below_focus_um) * 1e-6
        else:
            m.optics.focusing.tem.defocus = -defocus_below_focus_um * 1e-6
            notes.append("defocus read-back missing; focus not measured")
    except Exception:
        notes.append("focus scan or defocus setting failed")

    # 3 x 3 raster as a spiral: every step is a pure stage-x or pure stage-y move, so the image displacement
    # of each step gives the direction of that stage axis on the camera (the travel length is not exact)
    grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    tiles = []
    px = None
    field_nm = None
    step_auto = step_nm is None
    for (i, j) in grid:
        if (i, j) != (0, 0) and step_nm is None:
            step_nm = 2000.0
            notes.append("start tile missing; tile step 2000 nm assumed")
        try:
            m.specimen.stage.absolute_move(StagePosition(x=x0 + i * (step_nm or 0.0) * 1e-9,
                                                         y=y0 + j * (step_nm or 0.0) * 1e-9))
        except Exception:
            notes.append("stage move failed for tile %s" % str((i, j)))
            continue
        try:
            d, px = _grab(m, n, exposure)
        except Exception:
            notes.append("image failed for tile %s" % str((i, j)))
            continue
        if step_nm is None:
            field_nm = px * n * 1e9
            step_nm = (2.0 / 3.0) * field_nm
        tiles.append(dict(ij=(i, j), x=_prep(d)))
    if field_nm is None and px is not None:
        field_nm = px * n * 1e9

    # put everything back and remember which items really went back
    restored = []
    try:
        m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
        restored.append("stage x,y")
    except Exception:
        notes.append("could not return the stage")
    try:
        if df0 is not None:
            m.optics.focusing.tem.defocus = df0
            restored.append("defocus")
    except Exception:
        notes.append("could not restore defocus")
    try:
        if i0 is not None:
            m.optics.intensity = i0
            restored.append("intensity")
    except Exception:
        notes.append("could not restore intensity")
    try:
        if mag0 is not None:
            m.optics.magnification.value = mag0
            restored.append("magnification")
    except Exception:
        notes.append("could not restore magnification")

    if px is None or len(tiles) < 2:
        return {"positions_nm": [], "error": "no usable tiles", "notes": notes, "n_images": _N_GRABS[0],
                "restored": ", ".join(restored), "seconds": time.time() - t0}
    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug)
    res["seconds"] = time.time() - t0
    res["n_images"] = _N_GRABS[0]
    res["notes"] = notes
    res["restored"] = ", ".join(restored) + " (start values; others not restored: none)"
    res["intensity_used"] = it_used
    res["lit_fraction"] = lit
    res["pixel_nm"] = px * 1e9
    res["field_of_view_nm"] = field_nm
    res["tile_step_nm"] = step_nm
    res["tile_step_from_measured_field"] = bool(step_auto and field_nm)
    res["focus_vertex_um_rel_start"] = focus_um
    res["working_defocus_um_rel_start"] = focus_um - defocus_below_focus_um
    res["under_focus_um"] = defocus_below_focus_um
    res["focus_measured"] = bool(focus_ok)
    res["halo_measured"] = False
    res["size_rule"] = "twin-calibrated RULE factors (see docstring); halo not measured, focus measured"
    res["l_max_nm"] = RULE["l_max"]
    big = size_nm[1] >= 100 or size_nm[0] >= 40
    elong = aspect[0] >= 3.0
    if big and elong:
        res["low_confidence"] = ("large elongated class: such rods are about 3-4 % of the detected objects and the "
                                 "returned list is expected to contain many neighbouring-class objects")
    else:
        res["low_confidence"] = ""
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
    res = {"positions_nm": pos, "n_tiles": len(tiles), "n_tiles_linked": len(linked), "n_detected": len(kept),
           "image_to_stage": Rimg.T.tolist(), "links": len(eqs), "axes_measured": axes_ok,
           "stage_x_axis_deg_in_image": float(math.degrees(math.atan2(B[0, 1], B[0, 0]))) if axes_ok else None,
           "n_rejected_too_long": n_too_long}
    if not axes_ok:
        res["error"] = "image axes could not be measured; positions use the identity matrix and are unreliable"
    if len(linked) < len(tiles):
        res["error_tiles"] = "%d of %d tiles could not be linked and were skipped" % (len(tiles) - len(linked), len(tiles))
    if debug:
        res["detections"] = [[x0 * 1e9 + f[0], y0 * 1e9 + f[1]] + [float(v) for v in f[2:]] for f in kept]
    return res
