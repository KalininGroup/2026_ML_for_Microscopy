"""find_particles: find powder particles of a wanted size / aspect ratio within +-3 um of the start view.

Physics
- Bright-field TEM of a powder on a thin support: particles are thick (mass-thickness / diffraction contrast) and appear
  DARK on a bright background. At the start the beam is a small disc (near crossover) that does not light the field:
  the condenser intensity is stepped away from it until the whole camera frame is lit (corners included). The lit-field
  test uses 8x8-binned block statistics (corner blocks, fraction of lit blocks), not the global minimum, because a dark
  particle must not be mistaken for a beam edge. The intensity is restored at the end. (Measured on the twin: the image
  centre does not move with the intensity, so no position correction is needed; on a real instrument a C2 change can
  shift the beam by tens of nm, which would add a common offset of that size to all positions - not corrected here.)
- Field of view at the start magnification ~3 um, window 6 x 6 um -> 3 x 3 tiles with ~45 % overlap (needed for
  registration). The stage does not move as commanded (gain 0.7-1.5, shear, a few % non-linearity) and the image is
  rotated relative to the stage axes. Everything is therefore measured:
  * one small stage move along x and one along y (image displacement by cross-correlation) gives the 2 x 2 matrix P
    (image px per commanded nm) used only to AIM the stage;
  * the image rotation relative to the stage frame is the direction of the image shift for the stage-x move (a stage
    x move is the reference axis; the y direction is only used for the mirror sign, because a y move showed a large
    shear (up to ~20 deg) from the stage calibration error while the x direction was reproducible to ~0.1 deg);
    it is refined at the end from all long x-dominated moves. Length scale = reported pixel size (no stage scale).
  * every tile is registered (normalised cross-correlation of band-passed, flat-fielded images, wide search, peak
    quality and second-peak test) to an already registered neighbour, with fallbacks to other neighbours; P is refitted
    after every tile so the aim of later tiles improves. Positions come from the registered mosaic, not from the stage.
- Defocus of ~1 um changes Fresnel fringes by sqrt(lambda * dz) ~ 1.6 nm at 200 kV, below the 2.9 nm pixel, and the
  mass-thickness contrast hardly depends on it, so the focus is not changed (a real instrument with >> 1 um would need
  a focus step first). Drift (twin: pm/s; real: ~0.1-1 nm/s -> < 30 nm over the ~30 s series) is ignored, partly
  absorbed because tiles are registered to neighbours. Specimen charging / beam damage are ignored (dose is ~ a few
  hundred e/nm2 per tile at the spread beam). Cs does not matter for the mass-thickness contrast at 2.9 nm/px.
- Particle size: dark blobs are segmented at half of their own depth (FWHM-like, so the PSF / smoothing blur does not
  inflate them), touching blobs are split by a distance-transform watershed. Equivalent diameter is the VOLUME-
  equivalent diameter used by the task: round blobs -> projected-area diameter (cube projections average 1.5 a^2,
  i.e. d_proj = 1.11 d_eq, taken as a 0.95 factor between sphere and cube); elongated blobs -> a cylinder (length L
  from the major axis of a rectangle, width w = area / L, d_eq = (1.5 w^2 L)^(1/3)), aspect = L / w.

Procedure
1. Remember intensity and stage position. Spread the beam until the frame is lit.
2. Image the start view, do the x and y test moves, derive P and the image axes (rotation, mirror).
3. Take the 8 other tiles, register each, refit P, refine the rotation.
4. Detect in each tile, keep a particle in the tile whose centre is nearest, convert to nm in the start frame
   (stage read-out at the start + displacement from the start view centre), keep those inside the window that match
   size and aspect.
5. Restore intensity and stage position; return positions and the measured quantities.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, measure, morphology, segmentation
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Spread the beam, tile the +-3 um window (registered tiles), segment dark particles and "
                        "return the positions of those matching size_nm and aspect.",
         "parameters": {"size_nm": [20.0, 60.0], "aspect": [1.0, 1.6]}}

HALF_WINDOW_NM = 3000.0
TILE_PX = 1024
TILE_S = 2.0       # s per tile: the detectability of low-contrast particles is dose-limited (noise ~ 1/sqrt(t))


# ----------------------------------------------------------------------------------------------------- acquisition
def _grab(m, n=None, t=None):
    n = TILE_PX if n is None else n
    t = TILE_S if t is None else t
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _lit(a):
    """Is the whole frame lit? Uses 8x8-binned blocks: corner blocks and the fraction of lit blocks. A dark particle
    covers < 1 % of the blocks, a beam edge or a half-lit frame does not pass."""
    n = a.shape[0] // 8 * 8
    b = a[:n, :n].reshape(n // 8, 8, n // 8, 8).mean((1, 3))
    med = float(np.median(b))
    if med < 20.0:
        return False, 0.0, med
    k = max(2, b.shape[0] // 8)
    corners = [b[:k, :k], b[:k, -k:], b[-k:, :k], b[-k:, -k:]]
    cmin = min(float(np.median(c)) for c in corners) / med
    lit_frac = float((b > 0.6 * med).mean())
    hi = float(np.percentile(b, 98)) / med
    ok = cmin > 0.85 and lit_frac > 0.985 and hi < 1.2
    return ok, lit_frac, med


def _spread_beam(m):
    """Step the intensity away from the start value (up first, then down) until the frame is lit."""
    o = m.optics
    i0 = float(o.intensity)
    log = []
    best = (i0, -1.0)
    for sign in (1.0, -1.0):
        for k in range(0 if sign > 0 else 1, 11):
            v = i0 + sign * 0.05 * k
            if v <= 0.02 or v >= 0.98:
                break
            o.intensity = v
            a, _ = _grab(m, 256, 0.05)
            ok, frac, med = _lit(a)
            log.append((round(v, 3), round(frac, 3), round(med, 1)))
            if frac > best[1] and med >= 20.0:
                best = (v, frac)
            if ok:
                return v, True, log
    o.intensity = best[0]
    return best[0], False, log


# ---------------------------------------------------------------------------------------------------- preprocessing
def _bg(a, size=21):
    """Smooth illumination estimate: median of the 4x4-binned image, interpolated back."""
    n = a.shape[0]
    b = a[:n // 4 * 4, :n // 4 * 4].reshape(n // 4, 4, n // 4, 4).mean((1, 3))
    med = ndi.median_filter(b, size=size, mode="nearest")
    z = ndi.zoom(med, 4, order=1)
    zz = np.pad(z, ((0, n - z.shape[0]), (0, n - z.shape[1])), mode="edge")
    return np.maximum(zz, 1e-9)


def _band(a):
    """Flat-fielded band-pass image used for registration (no illumination gradient, little pixel noise)."""
    f = a / _bg(a)
    return ndi.gaussian_filter(f, 2.0) - ndi.gaussian_filter(f, 10.0)


# ---------------------------------------------------------------------------------------------------- registration
def _subpix(cc, pk):
    out = [0.0, 0.0]
    for ax in (0, 1):
        i = pk[ax]
        if 0 < i < cc.shape[ax] - 1:
            lo = cc[pk[0] - 1, pk[1]] if ax == 0 else cc[pk[0], pk[1] - 1]
            hi = cc[pk[0] + 1, pk[1]] if ax == 0 else cc[pk[0], pk[1] + 1]
            den = lo - 2 * cc[pk] + hi
            if den < 0:
                out[ax] = float(np.clip(0.5 * (lo - hi) / den, -0.5, 0.5))
    return out


def _axes_shift(ref, img, half=250):
    """Displacement (drow, dcol) of the features of img relative to ref (any direction up to +-(n/2 - half) px):
    normalised cross-correlation of the central patch of ref with the whole of img. Returns (d, quality)."""
    n = ref.shape[0]
    c = n // 2
    tpl = ref[c - half:c + half, c - half:c + half]
    cc = feature.match_template(img, tpl)
    pk = np.unravel_index(int(np.argmax(cc)), cc.shape)
    sp = _subpix(cc, pk)
    d = np.array([pk[0] - (c - half) + sp[0], pk[1] - (c - half) + sp[1]], dtype=float)
    return d, float(cc[pk])


def _local_shift(ref, img, guess, search):
    """Displacement d with img[r + d] ~ ref[r], searched within +-search px around guess.
    Returns (d, quality, peak ratio to the best value farther than 30 px, i.e. outside the correlation width of the
    band-passed images)."""
    n = ref.shape[0]
    g = np.rint(guess).astype(int)
    r0, r1 = max(0, search - g[0]), min(n, n - search - g[0])
    c0, c1 = max(0, search - g[1]), min(n, n - search - g[1])
    if r1 - r0 < 64 or c1 - c0 < 64:
        return np.asarray(guess, dtype=float), 0.0, 0.0
    tpl = ref[r0:r1, c0:c1]
    win = img[r0 + g[0] - search:r1 + g[0] + search, c0 + g[1] - search:c1 + g[1] + search]
    cc = feature.match_template(win, tpl)
    pk = np.unravel_index(int(np.argmax(cc)), cc.shape)
    sp = _subpix(cc, pk)
    rr, qq = np.ogrid[:cc.shape[0], :cc.shape[1]]
    far = (rr - pk[0]) ** 2 + (qq - pk[1]) ** 2 > 900
    second = float(cc[far].max()) if far.any() else 0.0
    d = g + np.array([pk[0] - search + sp[0], pk[1] - search + sp[1]])
    q = float(cc[pk])
    return d, q, q / max(second, 1e-3)


# ------------------------------------------------------------------------------------------------- segmentation
def _detect(a, k_lo=3.0, k_hi=5.0, smooth=1.5, frac=0.25, pct=100, close=0):
    """Dark blobs in a flat-fielded tile -> list of dicts (row, col, area_px, major_px, minor_px, border, depth).
    Blobs are cut at `frac` of their own depth (a fixed fraction, not the half maximum: the projected thickness of a
    sphere / cylinder falls off towards its rim, so a half-maximum contour is smaller than the object). Pixels outside
    the lit part of the frame (the rim of the spread beam when it just fills the camera) are ignored, with a margin
    for the illumination estimate."""
    n = a.shape[0]
    lit0 = ndi.gaussian_filter(a, 3.0) > 0.8 * float(np.median(a))
    lit = ndi.binary_erosion(lit0, iterations=45, border_value=1)
    f = np.where(lit0, a / _bg(a), 1.0)
    dev = 1.0 - ndi.gaussian_filter(f, smooth)
    sig = max(1.4826 * float(np.median(np.abs(dev - np.median(dev)))), 1e-4)
    lo, hi = k_lo * sig, k_hi * sig
    mask = filters.apply_hysteresis_threshold(dev, lo, hi)
    mask = morphology.remove_small_objects(mask, 5)
    if close > 0:
        mask = ndi.binary_closing(np.pad(mask, close + 1), morphology.disk(close))[close + 1:-close - 1, close + 1:-close - 1]
    lab0 = measure.label(mask)
    core = np.zeros(mask.shape, dtype=bool)
    for r in measure.regionprops(lab0):
        r0, c0, r1, c1 = r.bbox
        sub = lab0[r0:r1, c0:c1] == r.label
        d = dev[r0:r1, c0:c1]
        depth = float(d[sub].max())
        ref_level = float(np.percentile(d[sub], pct)) if pct < 100 else depth
        core[r0:r1, c0:c1] |= sub & (d > max(frac * ref_level, lo))
    core = ndi.binary_fill_holes(core)
    dist = ndi.gaussian_filter(ndi.distance_transform_edt(core), 0.7)
    mk = measure.label(morphology.h_maxima(dist, 0.8))
    lab = segmentation.watershed(-dist, mk, mask=core)
    out = []
    for r in measure.regionprops(lab):
        if r.area < 4:
            continue
        r0, c0, r1, c1 = r.bbox
        border = (r0 <= 2 or c0 <= 2 or r1 >= n - 2 or c1 >= n - 2
                  or not bool(lit[int(round(r.centroid[0])), int(round(r.centroid[1]))]))
        out.append(dict(row=float(r.centroid[0]), col=float(r.centroid[1]), area=float(r.area),
                        major=float(r.major_axis_length), minor=float(max(r.minor_axis_length, 1e-3)), border=border,
                        depth=float(dev[lab == r.label].max())))
    return out, float(sig)


def _size_aspect(det, px):
    """Volume-equivalent diameter (nm) and aspect from the projected blob (see module docstring)."""
    asp_blob = det["major"] / det["minor"]
    if asp_blob >= 2.0:
        L = det["major"] / 1.08 * px
        w = det["area"] * px * px / max(L, 1e-9)
        return (1.5 * w * w * L) ** (1.0 / 3.0), L / max(w, 1e-9)
    d_proj = px * math.sqrt(4.0 * det["area"] / math.pi)
    return 0.95 * d_proj, asp_blob


# ----------------------------------------------------------------------------------------------------------- axes
def _axes_matrix(Px, Py):
    """Mosaic-pixel coordinates of a feature = M @ (world nm) / px. First column from the image shift of the stage-x
    move (features move opposite to the view), second column perpendicular; its sign (mirror) from the y move."""
    e1 = -np.asarray(Px, dtype=float)
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-12)
    p = np.array([-e1[1], e1[0]])
    sgn = 1.0 if float(np.dot(-np.asarray(Py, dtype=float), p)) >= 0 else -1.0
    return np.stack([e1, sgn * p], axis=1)


# -------------------------------------------------------------------------------------------------------- the skill
def _acquire(m, move, bg_info):
    """Take the tiles. Returns tiles (raw), C (tile centres in tile-0 pixels), px, M (axes), info."""
    ref_raw, px = _grab(m)
    n = ref_raw.shape[0]
    ref = _band(ref_raw)
    fov = n * px
    info = {"pixel_nm": px, "fov_nm": fov}
    cal = 0.15 * fov                                            # test move (nm commanded)
    P = np.zeros((2, 2))                                        # image displacement (row, col) per commanded nm
    cal_q, tile_imgs, tile_bands = [], [], []
    for j, (dx, dy) in enumerate(((cal, 0.0), (0.0, cal))):
        move(dx, dy)
        a, _ = _grab(m)
        b = _band(a)
        d, q = _axes_shift(ref, b)
        P[:, j] = d / cal
        cal_q.append(round(q, 2))
        tile_imgs.append(a)
        tile_bands.append(b)
    info["axes_quality"] = cal_q
    info["axes_px_per_nm_first"] = P.tolist()
    if abs(np.linalg.det(P)) < 1e-9 or min(cal_q) < 0.08:
        info["calibration_failed"] = True
    M = _axes_matrix(P[:, 0], P[:, 1])
    info["axes_angle_deg_first"] = float(math.degrees(math.atan2(M[1, 0], M[0, 0])))
    step = 0.55 * n                                             # 45 % overlap between neighbouring targets
    order = sorted([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)],
                   key=lambda ab: (abs(ab[0]) + abs(ab[1]), ab))
    # Registered tiles: raw image, band image, centre C in tile-0 pixels, commanded stage position S (nm from start).
    # The two test-move images are tiles as well (registered by the cross-correlation above).
    tiles, bands = [ref_raw], [ref]
    C, S, valid, quals = [np.zeros(2)], [np.zeros(2)], [True], []
    dS, dD = [np.array([cal, 0.0]), np.array([0.0, cal])], [P[:, 0] * cal, P[:, 1] * cal]   # incremental pairs
    for j, (vec, q) in enumerate(((np.array([cal, 0.0]), cal_q[0]), (np.array([0.0, cal]), cal_q[1]))):
        tiles.append(tile_imgs[j])
        bands.append(tile_bands[j])
        C.append(-P[:, j] * cal)
        S.append(vec)
        valid.append(q >= 0.4)
        quals.append(q)
    n_failed, n_max = 0, 22
    for a_i, b_i in order:
        aim = np.array([a_i * step, b_i * step])                # wanted centre (tile-0 px)
        if any(valid[k] and max(abs(aim[0] - C[k][0]), abs(aim[1] - C[k][1])) <= 0.12 * n for k in range(len(C))):
            continue
        shrink = 1.0
        for attempt in range(4):
            if len(tiles) + n_failed >= n_max:
                break
            reg = [k for k in range(len(C)) if valid[k]]
            kref = min(reg, key=lambda k: float(np.hypot(*(aim - C[k]))))
            delta = (aim - C[kref]) * shrink                    # wanted displacement of the view centre (tile-0 px)
            Pf = P
            if len(dS) >= 3:
                Pl = np.linalg.lstsq(np.array(dS), np.array(dD), rcond=None)[0].T
                if np.all(np.isfinite(Pl)) and abs(np.linalg.det(Pl)) > 1e-9:
                    Pf = Pl
            ds = np.linalg.solve(Pf, -delta)                    # commanded step: features shift by -delta
            s = np.clip(S[kref] + ds, -4500.0, 4500.0)
            move(float(s[0]), float(s[1]))
            a, _ = _grab(m)
            bnd = _band(a)
            expected = C[kref] + delta
            cand = sorted(reg, key=lambda k: float(np.hypot(*(expected - C[k]))))
            done, bestq, Cn, q = False, 0.0, None, 0.0
            for search in (150, 300):                           # landing errors of 30-100 % of a step were seen
                for kn in cand[:3]:
                    guess = C[kn] - expected                    # feature displacement of the new tile vs tile kn
                    if max(abs(guess[0]), abs(guess[1])) > 0.85 * n:
                        continue
                    d, q, ratio = _local_shift(bands[kn], bnd, guess, search)
                    bestq = max(bestq, q)
                    if q >= 0.4:                                # a real match (false peaks stay below ~0.4)
                        Cn, done = C[kn] - d, True
                        break
                if done:
                    break
            if not done:                                        # not registered: drop the image, take a shorter step
                n_failed += 1
                shrink *= 0.5
                continue
            tiles.append(a)
            bands.append(bnd)
            C.append(Cn)
            S.append(s)
            valid.append(True)
            quals.append(round(float(q), 2))
            dS.append(s - S[kref])
            dD.append(-(Cn - C[kref]))
            shrink = 1.0
            if max(abs(aim[0] - Cn[0]), abs(aim[1] - Cn[1])) <= 0.12 * n:
                break                                           # landed close enough to the aim
    move(0.0, 0.0)
    info["reg_quality"] = [float(q) for q in quals]
    info["reg_ok"] = [bool(v) for v in valid[1:]]
    info["n_images_failed"] = n_failed
    if len(dS) >= 4:                                            # diagnostic only: fit of the axes from all steps
        Pfit = np.linalg.lstsq(np.array(dS), np.array(dD), rcond=None)[0].T
        if np.all(np.isfinite(Pfit)) and abs(np.linalg.det(Pfit)) > 1e-9:
            Mf = _axes_matrix(Pfit[:, 0], Pfit[:, 1])
            info["axes_fit_px_per_nm"] = Pfit.tolist()
            info["axes_angle_deg_longfit"] = float(math.degrees(math.atan2(Mf[1, 0], Mf[0, 0])))
    info["axes_angle_deg"] = float(math.degrees(math.atan2(M[1, 0], M[0, 0])))
    info["axes_mirror"] = bool(np.linalg.det(M) < 0)
    info["stage_gain_x"] = float(np.linalg.norm(P[:, 0]) * px)
    info["stage_gain_y"] = float(np.linalg.norm(P[:, 1]) * px)
    info["n_tiles"] = len(tiles)
    info["tile_centres_px"] = [[round(float(v), 1) for v in c] for c in C]
    return tiles, C, px, M, n, info


def _collect(tiles, C, valid, px, M, n):
    """Detect in every registered tile, keep each particle in the registered tile whose centre is nearest to it,
    convert to nm in the start frame. Returns (all detections, noise sigmas)."""
    Minv = np.linalg.inv(M)
    ctr = (n - 1) / 2.0
    found, sigs = [], []
    for k, a in enumerate(tiles):
        if not valid[k]:
            continue
        dets, sig = _detect(a)
        sigs.append(sig)
        for det in dets:
            if det["border"]:
                continue
            q = np.array([det["row"] - ctr, det["col"] - ctr]) + C[k]       # tile-0 pixels
            dk = [max(abs(q[0] - c[0]), abs(q[1] - c[1])) if valid[j] else 1e9 for j, c in enumerate(C)]
            if int(np.argmin(dk)) != k:
                continue
            w = px * (Minv @ q)
            deq, asp = _size_aspect(det, px)
            found.append(dict(x=float(w[0]), y=float(w[1]), k=k, deq=deq, asp=asp, area=det["area"],
                              depth=det["depth"]))
    return found, sigs


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), **kw):
    m = microscope
    o = m.optics
    st = m.specimen.stage
    p0 = st.position
    x0, y0 = float(p0.x), float(p0.y)
    i_start = float(o.intensity)
    info = {"ok": False}
    positions = []

    def move(dx_nm, dy_nm):
        st.absolute_move(StagePosition(x=x0 + dx_nm * 1e-9, y=y0 + dy_nm * 1e-9))

    try:
        i_used, lit_ok, ilog = _spread_beam(m)                  # 1. lit, flat illumination
        info.update(intensity_start=i_start, intensity_used=i_used, field_lit=lit_ok, intensity_scan=ilog)
        if not lit_ok:
            info["error"] = "no intensity step gave a fully lit frame; nothing measured"
        else:
            tiles, C, px, M, n, ainfo = _acquire(m, move, info)     # 2./3. tiles registered to each other
            info.update(ainfo)
            info["n_images"] = len(ilog) + len(tiles) + int(ainfo.get("n_images_failed", 0))
            valid = [True] + [bool(v) for v in ainfo["reg_ok"]]
            found, sigs = _collect(tiles, C, valid, px, M, n)       # 4. detection, ownership
            # Margins widen the requested ranges by the bias of a blob measured through blur and noise: a thin rod's
            # ends and rim are lost below the noise (volume-equivalent size comes out low, aspect high), so the
            # lower size limit is relaxed more for elongated requests; round blobs are measured nearly unbiased.
            elongated = float(aspect[0]) >= 2.0
            lo_d = (0.65 if elongated else 0.85) * float(size_nm[0])
            hi_d = (1.5 if elongated else 1.15) * float(size_nm[1])
            lo_a, hi_a = 0.7 * float(aspect[0]), 1.3 * float(aspect[1])
            n_in = 0
            for f in found:
                if abs(f["x"]) > HALF_WINDOW_NM or abs(f["y"]) > HALF_WINDOW_NM:
                    continue
                n_in += 1
                if lo_d <= f["deq"] <= hi_d and lo_a <= f["asp"] <= hi_a:
                    positions.append([x0 * 1e9 + f["x"], y0 * 1e9 + f["y"]])
            info.update(ok=bool(all(valid)), n_detected=len(found), n_in_window=n_in, n_tiles_used=int(sum(valid)),
                        n_returned=len(positions), noise_sigma=[round(s, 4) for s in sigs])
            if not info["ok"]:
                info["warning"] = "some tiles could not be registered and were NOT used: part of the window is unsearched"
    except Exception as ex:                                     # never stop: report what failed
        info["error"] = repr(ex)
    finally:
        try:
            move(0.0, 0.0)
        except Exception:
            pass
        try:
            o.intensity = i_start
        except Exception:
            pass
    info["restored"] = ["intensity", "stage x,y"]
    info["unchanged"] = ["magnification", "beam tilt", "beam shift", "image shift", "stage tilt", "focus"]
    out = {"positions_nm": positions}
    out.update(info)
    return out
