"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics and procedure
- Thin oxide / metal particles on carbon give almost no amplitude contrast in focus (MgO, ZnO are light), so the
  image is taken strongly under-focused (-3 um relative to the start): Fresnel fringes outline every particle edge
  (phase contrast). The fringe width is ~sqrt(lambda * dz) (about 2.7 nm at 200 kV and 3 um), i.e. about one pixel
  at 20 kx, so every width measured from the fringes is inflated by about that much per side. The start focus is
  unknown (the readback zero is arbitrary, the real defocus differs by about +-1 um), which changes the fringe width
  by only ~10 %; this is ignored. Part of the image noise is shot noise, so a long exposure (4 s) is used.
- The condenser (C2 intensity) is set so that the beam floods the whole camera field.
- The +-3 um area is covered by a 3 x 3 stage raster at ~20 kx (1024 px, ~2.9 nm/px). The stage travels only
  ~75-105 % of the commanded distance, so tiles are placed by phase correlation of their overlaps (the alias of the
  correlation peak is chosen by the normalised correlation on the overlap), not by the stage readback.
- Coverage check (new in this version): because the travel factor is direction and history dependent (0.6 - 1.0 seen),
  the 3 x 3 raster can leave strips of the +-3 um box unseen (up to ~2.6 um^2 of 36 um^2). After registering the grid
  the skill maps the box onto the registered tile footprints, picks the centre of a new tile that covers most of the
  uncovered area while keeping >= 35 % overlap with registered tiles, and commands it with the travel factor measured
  from the raster itself (actual / commanded centre per axis and direction). At most 3 extra tiles; an extra tile is
  placed after the grid is solved and is accepted only if >= 2 overlapping grid tiles agree within 4 px (NCC >= 0.4),
  so a bad extra tile can not distort the grid. Remaining hole areas are returned.
- The camera axes are rotated (~84 deg, mirrored) against the stage axes. The raster is a spiral of pure stage-x and
  pure stage-y steps, so the image displacement of each step gives the exact camera direction of that stage axis
  (independent of the travel error); the two directions form the image->stage matrix.
- Particles: |local deviation| > k sigma (k = 4.5) marks fringes, closing + hole filling gives particle areas;
  outline pieces of one weak cube are merged by a coarser closing. Sizes: see _classify. Hole edges of the support
  (long lines) are dropped. k was raised from 3 to 4.5 after an offline test on stored tiles of two rod queries
  (F1 0.59 -> 0.63): at 3 sigma noise speckle joins the fringes and fattens thin rods.
- Positions = start readback + image->stage matrix x (pixel offset from the first tile's centre) x pixel size.
  Limitation: the readback is the commanded position; the true start position differs by the stage travel error
  of earlier moves (tens to hundreds of nm), which no image can reveal.
- Restored at the end: stage x, y, condenser intensity, magnification and defocus (the -3 um is relative, undone by
  writing the start readback back). Beam shift / tilt and stage tilt are never touched.
- Reported: measured image->stage matrix, number of images, tiles / links used, detections before the size cut and
  the size / aspect list of the returned particles. If fewer than 2 tiles could be registered the result says so.
- Size factors in RULE (fringe inflation of the width, rod length shortening, spheres vs cubes) are an empirical
  measurement for this specimen and this defocus; on another instrument they must be re-measured with the same
  defocus on particles of known size (they scale with the fringe width sqrt(lambda*dz) and the pixel size).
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


def _register(tiles):
    """tile origins (row, col in tile-0 pixels). The grid tiles are solved first, by least squares over the pairwise
    shifts of grid neighbours; each extra (hole filling) tile is then placed afterwards from its shifts against every
    overlapping grid tile and is kept only if at least two of them agree (so a bad extra tile can not distort the
    grid). Returns (off, linked, eqs)."""
    grid = [k for k, t in enumerate(tiles) if not t.get("extra")]
    idx = {tiles[k]["ij"]: k for k in grid}
    eqs = []
    for k in grid:
        i, j = tiles[k]["ij"]
        for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
            if nb in idx:
                s_, pk, ncc = _shift(tiles[k]["x"], tiles[idx[nb]]["x"])
                if pk > 8 and ncc > 0.1:
                    # feature at p in tile k is at p+s in tile nb -> origin of nb = origin of k - s
                    eqs.append((k, idx[nb], -s_, ncc))
    N = len(tiles)
    A = np.zeros((len(eqs) * 2 + 2, N * 2)); bb = np.zeros(len(eqs) * 2 + 2)
    for e, (k, l, s_, wt) in enumerate(eqs):
        for c in range(2):
            A[2 * e + c, 2 * l + c] = wt; A[2 * e + c, 2 * k + c] = -wt; bb[2 * e + c] = wt * s_[c]
    A[-2, 0] = 1; A[-1, 1] = 1
    off, *_ = np.linalg.lstsq(A, bb, rcond=None)
    off = off.reshape(N, 2)  # (row, col) origin of each tile in tile-0 pixel frame
    linked = {0}
    for _ in range(N):
        for (k, l, s_, wt) in eqs:
            if k in linked or l in linked:
                linked |= {k, l}
    n_grid_links = len(eqs)
    for k in range(N):
        if not tiles[k].get("extra"):
            continue
        cands = []
        for l in grid:
            if l in linked:
                s_, pk, ncc = _shift(tiles[l]["x"], tiles[k]["x"])
                if pk > 8 and ncc >= 0.4:
                    cands.append((ncc, off[l] - s_))
        if len(cands) >= 2:
            med = np.median(np.array([c[1] for c in cands]), axis=0)
            good = [c for c in cands if np.hypot(*(c[1] - med)) < 4.0]
            if len(good) >= 2:
                w = np.array([c[0] for c in good])
                off[k] = (w[:, None] * np.array([c[1] for c in good])).sum(0) / w.sum()
                linked.add(k)
                eqs.extend([(0, k, None, c[0]) for c in good])
    return off, linked, eqs


def _axes(tiles, off, linked):
    """image (row, col) directions of stage +x and +y from the pure-axis steps of the grid raster -> Rimg or None"""
    ux, uy = np.zeros(2), np.zeros(2)
    for k in range(1, len(tiles)):
        if k not in linked or (k - 1) not in linked or tiles[k].get("extra") or tiles[k - 1].get("extra"):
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
    if not (np.hypot(*ux) > 0 and np.hypot(*uy) > 0):
        return None
    Bm = np.vstack([ux / np.hypot(*ux), uy / np.hypot(*uy)])  # rows: camera (row, col) direction of stage +x, +y
    U, _, Vt = np.linalg.svd(Bm)
    return U @ Vt


def _hole(tiles, px, n, half=3000.0, cell=100.0, margin=20):
    """Largest part of the +-half box (stage nm around tile 0's centre) that no registered tile covers.
    Returns (target stage vector nm or None, hole area um^2, {tile index: registered centre, stage nm})."""
    pxn = px * 1e9
    off, linked, _ = _register(tiles)
    Rimg = _axes(tiles, off, linked)
    if Rimg is None:
        return None, 0.0, {}
    c0 = (off[0] + (n - 1) / 2.0) * pxn @ Rimg.T
    cen = {k: (off[k] + (n - 1) / 2.0) * pxn @ Rimg.T - c0 for k in linked}
    g = np.arange(-half + cell / 2, half, cell)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    rel = np.stack([gx.ravel(), gy.ravel()], 1)
    inv = np.linalg.inv(Rimg.T)
    covered = np.zeros(len(rel), bool)
    for k, c in cen.items():
        pix = (rel - c) @ inv / pxn + (n - 1) / 2.0
        covered |= (pix[:, 0] > margin) & (pix[:, 0] < n - 1 - margin) & (pix[:, 1] > margin) & (pix[:, 1] < n - 1 - margin)
    hole = (~covered).reshape(gx.shape)
    lab, nl = ndi.label(hole)
    if nl == 0:
        return None, 0.0, cen
    sizes = ndi.sum(hole, lab, range(1, nl + 1))
    area = float(sizes.sum()) * cell * cell * 1e-6
    # target = centre of a new tile that covers the most hole cells but still overlaps the registered tiles by
    # >= 35 % of its footprint (so that it can be registered); footprint ~ inscribed square of the rotated field
    hf = 0.5 * n * pxn * 0.88
    cov2 = covered.reshape(gx.shape)
    best, tgt = 0, None
    for cx in np.arange(-half, half + 1, 250.0):
        for cy in np.arange(-half, half + 1, 250.0):
            fp = (np.abs(gx - cx) < hf) & (np.abs(gy - cy) < hf)
            nfp = (hf * 2 / cell) ** 2
            if (fp & cov2).sum() < 0.35 * nfp:
                continue
            gain_cells = int((fp & hole).sum())
            if gain_cells > best:
                best, tgt = gain_cells, np.array([cx, cy])
    if tgt is None or best * cell * cell * 1e-6 < MIN_HOLE_UM2:
        return None, area, cen
    return tgt, area, cen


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
# detection parameters (module level so that they are visible in one place)
MAX_EXTRA = 3          # extra tiles to fill holes of the +-3 um box
MIN_HOLE_UM2 = 0.15    # smallest hole worth another image (um^2)
K_SIGMA = 4.5          # fringe threshold in units of the robust noise of the flattened image


def _classify(dA, L, W, dark, rule=RULE):
    """(volume-equivalent diameter nm, aspect L/d) from the fringe-inflated measurements, or None (not a particle).
    - elongated (moment L/W > rod_asp): rod. Fringes add ~1x the width on each side (W ~ 2.16 d + 1.9 nm) and the
      projected length is a bit short (L ~ 1.16 L_true - 8.5 nm); eqd of a cylinder = (1.5 d^2 L)^(1/3).
    - compact and very dark and small: dense metal sphere, strong halo: eqd ~ f_au * dA.
    - other compact ones (cubes): eqd ~ f_round * dA.
    - very long objects (> l_max) are hole edges of the support film, not particles.
    Factors are an empirical measurement of this specimen at this defocus (see the module docstring)."""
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


def _detect(x, px, k=None, close_fine=4, close_coarse=9, dark_au=-2.5, rod_asp=1.9):
    """Particles in one tile. Returns (row, col, dA, L, W, dark) (nm; dark = mean deviation / noise).
    Under-focus makes every particle edge a Fresnel fringe: |local deviation| > k sigma marks the edges, closing +
    hole filling turns them into particle areas. A high threshold (4.5 sigma of the robust noise of the flattened
    image) keeps noise speckle and weak support texture from being closed into spurious blobs or fused to real
    fringes (which fattens a rod and loses its aspect); real fringes are several sigma strong.
    Large weak (light-element) cubes often show only their outline; their pieces are merged with a coarser
    closing. Size: projected area-equivalent diameter dA, scaled to the volume-equivalent diameter in
    _classify (dense dark particles shrink most through the strong fringe halo, weak cubes less)."""
    k = K_SIGMA if k is None else k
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
    # which fine objects lie in each coarse object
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
                # outline pieces of one weak particle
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
    p0 = m.specimen.stage.position
    x0, y0 = p0.x, p0.y
    n_img = 0
    # remember what is changed so that it can be restored at the end
    mag0 = int0 = df0 = None
    try:
        mag0 = m.optics.magnification.value
    except Exception:
        pass
    try:
        int0 = m.optics.intensity
    except Exception:
        pass
    try:
        df0 = m.optics.focusing.tem.defocus
    except Exception:
        pass
    try:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    except Exception:
        pass
    try:
        m.optics.focusing.tem.defocus = (df0 if df0 is not None else 0.0) + defocus_um * 1e-6
    except Exception:
        pass
    # spread the beam so that the whole field is lit
    try:
        d, px = _grab(m, 256, 0.05)
        n_img += 1
        lit = (d > 0.3 * np.percentile(d, 99)).mean()
        if lit < 0.97:
            for it in (0.6, 0.65, 0.55, 0.7, 0.3):
                m.optics.intensity = it
                d, px = _grab(m, 256, 0.05)
                n_img += 1
                if (d > 0.3 * np.percentile(d, 99)).mean() > 0.97:
                    break
    except Exception:
        pass

    # 3 x 3 raster as a spiral: every step is a pure stage-x or pure stage-y move, so the image displacement
    # of each step gives the exact direction of that stage axis on the camera (the travel length is not exact)
    grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    tiles = []
    px = None
    for (i, j) in grid:
        try:
            m.specimen.stage.absolute_move(StagePosition(x=x0 + i * step_nm * 1e-9, y=y0 + j * step_nm * 1e-9))
        except Exception:
            continue
        try:
            d, px = _grab(m, n, exposure)
        except Exception:
            continue
        n_img += 1
        tiles.append(dict(ij=(i, j), x=_prep(d), cmd=(i * step_nm, j * step_nm)))
    # the stage under-travels by a direction dependent, history dependent factor (0.6 - 1.0 of the command), so the
    # raster may leave strips of the +-3 um box uncovered: register, find the holes, fill them with extra tiles whose
    # command is scaled by the travel factor measured from the raster itself (actual centre / commanded step)
    n_extra = 0
    holes = []
    try:
        for _ in range(MAX_EXTRA + 1):
            if len(tiles) < 4:
                break
            tgt, area, cen = _hole(tiles, px, n)
            holes.append(round(area, 3))
            if tgt is None or area < MIN_HOLE_UM2 or n_extra >= MAX_EXTRA:
                break
            cmd_x, cmd_y, act_x, act_y = [], [], [], []
            for k, c in cen.items():
                if not tiles[k].get("extra"):
                    cmd_x.append(tiles[k]["ij"][0] * step_nm); cmd_y.append(tiles[k]["ij"][1] * step_nm)
                    act_x.append(c[0]); act_y.append(c[1])
            kk = min(cen, key=lambda q: np.hypot(*(cen[q] - tgt)))
            gain = []
            for c_, a_, ax in ((cmd_x, act_x, 0), (cmd_y, act_y, 1)):
                sgn = 1.0 if tgt[ax] >= cen[kk][ax] else -1.0
                num = [abs(av) for cv, av in zip(c_, a_) if cv * sgn > 0 and abs(cv) > 1.0]
                den = [abs(cv) for cv in c_ if cv * sgn > 0 and abs(cv) > 1.0]
                gain.append(float(np.clip(np.mean(num) / np.mean(den), 0.5, 1.1)) if den else 1.0)
            ck = cen[kk]
            base = np.array([tiles[kk]["cmd"][0], tiles[kk]["cmd"][1]])
            cmd = base + (tgt - ck) / np.array(gain)
            m.specimen.stage.absolute_move(StagePosition(x=x0 + cmd[0] * 1e-9, y=y0 + cmd[1] * 1e-9))
            d, px = _grab(m, n, exposure)
            n_img += 1
            n_extra += 1
            tiles.append(dict(ij=(99, n_extra), x=_prep(d), extra=True, cmd=(float(cmd[0]), float(cmd[1]))))
    except Exception:
        pass
    # restore stage, condenser, magnification and focus
    try:
        m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
    except Exception:
        pass
    if int0 is not None:
        try:
            m.optics.intensity = int0
        except Exception:
            pass
    if mag0 is not None:
        try:
            m.optics.magnification.value = mag0
        except Exception:
            pass
    if df0 is not None:
        try:
            m.optics.focusing.tem.defocus = df0
        except Exception:
            pass
    try:
        if not tiles or px is None:
            raise ValueError("no tile image was acquired")
        res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug)
    except Exception as e:
        res = {"positions_nm": [], "n_tiles": len(tiles), "error": "analysis failed: %s" % e}
    res["n_images"] = n_img
    res["hole_area_um2_after_each_tile"] = holes
    res["seconds"] = time.time() - t0
    if debug:
        res["tiles"] = [(t["ij"], t["x"].astype(np.float32)) for t in tiles]
        res["px"] = px; res["x0y0"] = (x0, y0)
    return res


def _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug=False, rule=None):
    """stitch the tiles, detect and classify particles; positions in stage nm."""
    rule = rule or RULE
    pxn = px * 1e9

    N = len(tiles)
    if N == 0:
        return {"positions_nm": [], "n_tiles": 0, "error": "no tile could be acquired"}
    off, linked, eqs = _register(tiles)
    Rm = _axes(tiles, off, linked)
    axes_ok = Rm is not None
    Rimg = Rm if axes_ok else np.eye(2)  # stage vector -> image vector (row, col) is v_stage @ Rimg
    found = []
    edge = 10
    for k, t in enumerate(tiles):
        if k not in linked:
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
    sizes = []
    for f in kept:
        vx, vy, eqd, a = f[:4]
        if not (size_nm[0] <= eqd <= size_nm[1] and aspect[0] <= a <= aspect[1]):
            continue
        if abs(vx) > 3000 or abs(vy) > 3000:
            continue
        pos.append([x0 * 1e9 + vx, y0 * 1e9 + vy])
        sizes.append([round(float(eqd), 1), round(float(a), 2)])
    res = {"positions_nm": pos, "n_tiles": len(tiles), "n_tiles_registered": len(linked), "n_detected": len(kept),
           "image_to_stage": Rimg.T.tolist(), "links": sum(1 for q in eqs if q[2] is not None), "axes_measured": axes_ok, "n_extra_tiles": sum(1 for t in tiles if t.get("extra")),
           "size_aspect_returned": sizes}
    if len(linked) < 2:
        res["error"] = "tiles could not be registered; only the start tile was used"
    if debug:
        res["detections"] = [[x0 * 1e9 + f[0], y0 * 1e9 + f[1]] + [float(v) for v in f[2:]] for f in kept]
    return res
