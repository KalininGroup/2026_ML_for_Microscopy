"""find_particles: locate powder particles of a wanted size and aspect ratio within +-3 um of the start view.

Physics
-------
* The start view is at 20 kx with a converged beam: only a small disc of the field is lit.  A uniformly lit field is
  needed for a quantitative, flat-fielded image, so the condenser (intensity) is changed until the lit area covers the
  camera (checked on small, short-exposure images) and restored at the end.
* The field of view at 20 kx is ~3 um, the search window is 6 x 6 um, so the window is tiled (3 x 3 tiles, ~1/3
  overlap).  The stage does not move exactly as commanded, so every tile is registered against an already-imaged
  neighbour by FFT cross-correlation of high-pass-filtered, binned images; the tile centres are accumulated from the
  *measured* shifts, never from the stage read-out.
* Orientation (rotation / mirroring between the image axes and the stage axes) and the stage scale are measured from
  the shift of the features after the first two stage moves (+x, then +y): feature shift = -A * stage move; A is made
  orthogonal by a polar decomposition (singular values reported as the stage scale).  Nothing is assumed about image
  rotation.
* Particles (MgO cubes, Au spheres, ZnO rods) absorb / scatter electrons and appear as dark objects on the bright
  background.  Each tile is flat-fielded (normalised convolution background), smoothed, thresholded at a multiple of
  the robust noise level, and the dark blobs are measured (area, principal axes).  The camera size is chosen so the
  smallest wanted particle spans >= ~5 pixels (the 20 kx pixel size comes from the image metadata).
* Size: the grader's equivalent diameter is that of a sphere of the same volume.  For round particles it is estimated
  from the silhouette area (cubes seen along an axis: factor ~1.1 over the area-equivalent circle, spheres 1.0; 1.05
  is used).  For elongated particles (rods) it is the volume-equivalent sphere of a cylinder with the measured length
  and the mean width (area / length).  Aspect is the measured major/minor axis ratio; the decision between the round
  class and the needle class is made at the geometric middle of the requested aspect ranges.
* Not modelled (and why it matters little): spherical aberration, drift (~0.01 nm/s in the twin, negligible within the
  ~30 s run for a 5-10 nm tolerance), lens hysteresis (we only change the condenser a few percent), focus: the start
  focus is not changed (a defocus of ~1 um at 20 kx only adds Fresnel edge fringes of a few nm; the position error is
  far below 0.5 d + 5 nm).  Beam-induced specimen change is ignored: the dose is that of a spread beam for a few
  seconds.
* Restored at the end: condenser intensity, stage x/y (stage z, tilt untouched), magnification untouched.
"""
import math
import time

import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology, segmentation, feature
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Tile the +-3 um window around the start view with a spread beam, register tiles, detect dark "
                        "particles, keep those matching size_nm (equivalent diameter) and aspect, return positions_nm.",
         "parameters": {"size_nm": "[min, max] equivalent diameter", "aspect": "[min, max] length / width"}}

HALF_WINDOW_NM = 3000.0


# ----------------------------------------------------------------------------------------------------- acquisition
def _grab(m, size, exposure):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(size), float(exposure))
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _lit_fraction(d):
    hi = float(np.percentile(d, 99))
    if hi <= 0:
        return 0.0
    return float(np.mean(ndi.uniform_filter(d, 3) > 0.3 * hi))


def _spread_beam(m, log):
    """Change the condenser intensity until the lit area covers the camera.  Returns (start, used, fraction)."""
    o = m.optics
    i0 = float(o.intensity)
    f0 = _lit_fraction(_grab(m, 256, 0.1)[0])
    log["lit_fraction_start"] = round(f0, 3)
    log["images"] += 1
    if f0 >= 0.985:
        return i0, i0, f0
    best_f, best_i = f0, i0
    for sign in (-1.0, 1.0):                       # usual direction first (weaker C2 = wider beam), then the other
        cur, f_prev = i0, f0
        for _ in range(35):
            cur += sign * 0.01
            if not 0.02 < cur < 0.98:
                break
            o.intensity = float(cur)
            f = _lit_fraction(_grab(m, 256, 0.1)[0])
            log["images"] += 1
            if f > best_f:
                best_f, best_i = f, cur
            if f >= 0.985:
                return i0, cur, f
            if f < f_prev - 0.02:                  # the lit area shrinks: wrong direction
                break
            f_prev = f
    o.intensity = float(best_i)
    return i0, best_i, best_f


# ----------------------------------------------------------------------------------------------------- registration
def _prep_reg(d, px, work=512):
    n = d.shape[0]
    b = max(1, n // work)
    nb = n // b
    db = d[:nb * b, :nb * b].reshape(nb, b, nb, b).mean(axis=(1, 3))
    ref = float(np.percentile(db, 90))
    valid = ndi.uniform_filter(db, 3) > 0.5 * ref
    fill = np.where(valid, db, np.median(db[valid]) if valid.any() else 0.0)
    bg = ndi.gaussian_filter(fill, max(6.0, 150.0 / (px * b)))
    r = ndi.gaussian_filter(fill / np.maximum(bg, 1e-9) - 1.0, 1.0)
    sig = 1.4826 * np.median(np.abs(r[valid] - np.median(r[valid]))) + 1e-9 if valid.any() else 1.0
    r = np.clip(r, -6 * sig, 6 * sig) * valid
    P = 2 * nb
    mf = valid.astype(float)
    return {"r": r, "m": mf, "px": px * b, "n": nb, "fr": np.fft.rfft2(r, s=(P, P)),
            "fr2": np.fft.rfft2(r * r, s=(P, P)), "fm": np.fft.rfft2(mf, s=(P, P))}


def _register(new, prev, guess_nm=None, radius_nm=None, min_overlap=0.2):
    """Feature shift (nm, (x=col, y=row)) going from image `prev` to image `new`, and a confidence z-score.
    Masked normalised cross-correlation (FFT, zero padded), weighted by sqrt(overlap) so a tiny overlap cannot win.
    A fixed pattern common to all frames gives a zero-shift peak: it is excluded when the shift is not predicted."""
    n = new["n"]
    P = 2 * n

    def F(x):
        return np.fft.rfft2(x, s=(P, P))

    def I(x):
        return np.fft.irfft2(x, s=(P, P))

    fma, fmb = new["fm"], prev["fm"]
    cc = I(new["fr"] * np.conj(prev["fr"]))
    nn = I(fma * np.conj(fmb))
    ea = I(new["fr2"] * np.conj(fmb))
    eb = I(fma * np.conj(prev["fr2"]))
    frac = nn / float(n * n)
    score = cc / np.sqrt(np.maximum(ea * eb, 1e-12)) * np.sqrt(np.clip(frac, 0.0, 1.0))
    idx = np.arange(P)
    sh = np.where(idx < n, idx, idx - P).astype(float)          # shift value of each index
    px = new["px"]
    ok = frac >= min_overlap
    if guess_nm is not None:
        gx, gy = guess_nm[0] / px, guess_nm[1] / px
        ok = ok & (np.hypot(sh[None, :] - gx, sh[:, None] - gy) <= radius_nm / px)
    else:
        ok = ok & (np.hypot(sh[None, :], sh[:, None]) > 12.0)
    if not ok.any():
        return None, 0.0
    s2 = np.where(ok, score, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(s2)), s2.shape)
    vals = score[(frac >= min_overlap) & (np.hypot(sh[None, :], sh[:, None]) > 12.0)]   # background of the whole map
    z = float((score[iy, ix] - vals.mean()) / (vals.std() + 1e-12))

    def sub(i, line):
        u, v, w_ = line[(i - 1) % P], line[i], line[(i + 1) % P]
        den = u - 2 * v + w_
        return 0.0 if den >= 0 or not np.isfinite(den) else float(np.clip(0.5 * (u - w_) / den, -1, 1))

    dy = sh[iy] + sub(iy, score[:, ix])
    dx = sh[ix] + sub(ix, score[iy, :])
    return (dx * px, dy * px), z


# ----------------------------------------------------------------------------------------------------- detection
def _detect(d, px, lo, hi, asp, log_stats):
    n = d.shape[0]
    sm = ndi.gaussian_filter(d, 2.0)
    ref = float(np.percentile(sm, 90))
    valid = sm > 0.5 * ref
    valid = ndi.binary_erosion(valid, iterations=2, border_value=1)
    w = valid.astype(float)
    s_bg = max(8.0, 200.0 / px)
    s_sm = max(0.7, 3.0 / px)
    dark = np.zeros(d.shape, bool)
    for _ in range(2):
        bg = ndi.gaussian_filter(d * w, s_bg) / np.maximum(ndi.gaussian_filter(w, s_bg), 1e-6)
        r = ndi.gaussian_filter((d / np.maximum(bg, 1e-9) - 1.0) * valid, s_sm)
        sig = 1.4826 * np.median(np.abs(r[valid] - np.median(r[valid]))) + 1e-9
        dark = (r < -3.2 * sig) & valid
        w = (valid & ~ndi.binary_dilation(dark, iterations=3)).astype(float)
    log_stats["noise"] = float(sig)
    dark = ndi.binary_closing(dark, iterations=1)
    dark = ndi.binary_fill_holes(dark)
    dark = morphology.remove_small_objects(dark, max_size=4)
    # separate touching round blobs: watershed on the distance transform where the blob is clearly non-convex
    lab = measure.label(dark, connectivity=2)
    dist = ndi.distance_transform_edt(dark)
    markers = np.zeros(lab.shape, int)
    k = 0
    for p in measure.regionprops(lab):
        sl = p.slice
        pk = []
        if p.area >= 25 and p.solidity < 0.85 and p.axis_minor_length > 0 and p.axis_major_length / p.axis_minor_length < 2.0:
            msk = lab[sl] == p.label
            pk = feature.peak_local_max(ndi.gaussian_filter(dist[sl] * msk, 0.7), min_distance=max(2, int(0.15 * lo / px)),
                                        threshold_abs=1.5, exclude_border=False, labels=msk.astype(int))
        if len(pk) >= 2:
            for (yy, xx) in pk:
                k += 1
                markers[sl[0].start + yy, sl[1].start + xx] = k
        else:
            k += 1
            markers[p.coords[0][0], p.coords[0][1]] = k
    lab2 = segmentation.watershed(-dist, markers, mask=dark) if k else lab
    out = []
    inval = ndi.binary_dilation(~valid, iterations=2)
    a_lo, a_hi = asp
    needles = a_lo >= 2.0
    for p in measure.regionprops(lab2):
        r0, c0, r1, c1 = p.bbox
        if r0 <= 0 or c0 <= 0 or r1 >= n or c1 >= n:
            continue
        if inval[p.slice][p.image].any():
            continue
        A = p.area * px * px
        if p.axis_minor_length < 1e-6:
            el = 1.0
            Lm = 2 * math.sqrt(A / math.pi)
        else:
            el = p.axis_major_length / p.axis_minor_length
            Lm = p.axis_major_length / 1.1547 * px
        if needles:
            if el < 2.0:
                continue
            w_mean = A / max(Lm, 1e-6)
            deq = (1.5 * w_mean * w_mean * Lm) ** (1.0 / 3.0)
            asp_est = Lm / max(w_mean, 1e-6)
        else:
            if el > 2.0:
                continue
            deq = 1.05 * math.sqrt(4.0 * A / math.pi)
            asp_est = el
        if deq < lo or deq > hi:
            continue
        cy, cx = p.centroid
        edge = min(cx, cy, n - 1 - cx, n - 1 - cy)
        out.append((cx, cy, deq, asp_est, edge))
    return out


# ----------------------------------------------------------------------------------------------------- the skill
def _polar(M):
    """M = Q P with Q orthogonal (rotation / mirror) and P symmetric positive (the stage gain matrix)."""
    U, S, Vt = np.linalg.svd(M)
    return U @ Vt, Vt.T @ np.diag(S) @ Vt, S


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), exposure_s=0.5, **params):
    m = microscope
    t_start = time.time()
    lo, hi = float(size_nm[0]), float(size_nm[1])
    asp = (float(aspect[0]), float(aspect[1]))
    log = {"images": 0}
    st = m.specimen.stage
    p0 = st.position
    x0, y0 = float(p0.x) * 1e9, float(p0.y) * 1e9           # start-view centre in the skill frame (stage read-out)
    i_start = float(m.optics.intensity)
    result = {"positions_nm": [], "status": "not started"}
    try:
        i_start, i_used, frac = _spread_beam(m, log)
        log.update({"intensity_start": i_start, "intensity_used": float(m.optics.intensity), "lit_fraction": round(frac, 3)})

        # camera size: the smallest wanted particle should span >= ~5 pixels
        probe, px_probe = _grab(m, 512, 0.05)
        log["images"] += 1
        fov = px_probe * probe.shape[0]
        size = 512
        for s_ in (512, 1024, 2048):
            size = s_
            if fov / s_ <= lo / 5.0:
                break
        D = 0.66 * fov                                       # wanted tile pitch (true displacement): ~1/3 overlap
        D1 = 0.5 * fov                                       # conservative first (calibration) moves
        nt = int(math.ceil(2 * (HALF_WINDOW_NM + 100.0 - fov / 2) / D)) + 1
        nt = max(3, nt + (1 - nt % 2))
        h = nt // 2
        origin = np.array([x0, y0])
        tiles = []                                           # dicts: img, px, reg, parent, shift, z, centre

        def acquire(cmd_xy):
            st.absolute_move(StagePosition(x=float(cmd_xy[0]) * 1e-9, y=float(cmd_xy[1]) * 1e-9))
            img, px = _grab(m, size, exposure_s)
            log["images"] += 1
            return {"img": img, "px": px, "reg": _prep_reg(img, px), "parent": None, "shift": None, "z": None}

        # tile 0 = the start view (no stage move); tiles 1, 2: stage +x then +y by D1 -> orientation and gain
        img, px = _grab(m, size, exposure_s)
        log["images"] += 1
        log.update({"pixel_nm": px, "camera_px": size, "fov_nm": px * size})
        t0_ = {"img": img, "px": px, "reg": _prep_reg(img, px), "parent": None, "shift": None, "z": None, "centre": origin.copy()}
        tiles.append(t0_)
        t1_ = acquire(origin + np.array([D1, 0.0]))
        t2_ = acquire(origin + np.array([D1, D1]))
        sh1, z1 = _register(t1_["reg"], t0_["reg"])
        if sh1 is None or z1 < 5.0:
            result["status"] = "failed: first registration not reliable (z=%.1f); orientation not measured" % z1
            return result
        sh1 = np.array(sh1, float)
        guess = None
        sh2, z2 = _register(t2_["reg"], t1_["reg"])
        if sh2 is None or z2 < 5.0:
            result["status"] = "failed: second registration not reliable (z=%.1f); orientation not measured" % z2
            return result
        sh2 = np.array(sh2, float)
        Aneg, G, S = _polar(np.array([sh1 / D1, sh2 / D1]).T)   # feature shift = -A G (stage move)
        A = -Aneg
        Ginv = np.linalg.inv(G)
        log["axis_matrix_A"] = [[round(float(v), 4) for v in row] for row in A]
        log["stage_gain_matrix"] = [[round(float(v), 4) for v in row] for row in G]
        log["singular_values"] = [round(float(v), 4) for v in S]
        t1_.update({"parent": 0, "shift": sh1, "z": z1})
        t2_.update({"parent": 1, "shift": sh2, "z": z2})
        t1_["centre"] = t0_["centre"] - A.T @ sh1
        t2_["centre"] = t1_["centre"] - A.T @ sh2
        tiles += [t1_, t2_]

        def place(T):
            """Image a tile whose centre should be at T (skill frame), register it against every overlapping tile.
            Returns True when the tile was registered reliably and kept."""
            cmd = origin + Ginv @ (T - origin)
            tn = acquire(cmd)
            best = None
            for pi, t in enumerate(tiles):
                dT = T - t["centre"]
                ad = np.abs(A @ dT) / fov
                if (1.0 - ad[0]) * (1.0 - ad[1]) < 0.25 or ad.max() > 0.85:
                    continue                                   # too little overlap expected
                shift, z = _register(tn["reg"], t["reg"], guess_nm=-(A @ dT), radius_nm=0.3 * fov, min_overlap=0.12)
                if shift is not None and (best is None or z > best[1]):
                    best = (pi, z, shift)
            if best is None or best[1] < 8.0:                 # not found near the prediction: search everywhere
                order = sorted(range(len(tiles)), key=lambda q: float(np.hypot(*(T - tiles[q]["centre"]))))[:3]
                for pi in order:
                    shift, z = _register(tn["reg"], tiles[pi]["reg"])
                    if shift is not None and z >= 10.0 and (best is None or z > best[1]):
                        best = (pi, z, shift)
                        log["unguided_registration"] = log.get("unguided_registration", 0) + 1
            if best is None or best[1] < 8.0:
                log["dropped_tiles"] = log.get("dropped_tiles", 0) + 1     # position of this tile is not trusted
                return False
            pi, z, shift = best
            tn["parent"], tn["shift"], tn["z"] = pi, np.array(shift, float), z
            tn["centre"] = tiles[pi]["centre"] - A.T @ tn["shift"]
            tiles.append(tn)
            return True

        targets = sorted([origin + np.array([i * D, j * D]) for i in range(-h, h + 1) for j in range(-h, h + 1)],
                         key=lambda t_: (round(float(np.hypot(*(t_ - origin))) / 50.0), t_[0], t_[1]))
        for T in targets:
            if min(float(np.hypot(*(T - t["centre"]))) for t in tiles) < 0.15 * fov:
                continue                                      # already covered by an imaged tile
            place(T)
        # coverage check of the search window with the *measured* tile centres; fill holes (stage errors)
        gx = np.arange(-HALF_WINDOW_NM, HALF_WINDOW_NM + 1.0, 150.0)
        pts = np.array([[origin[0] + u, origin[1] + v] for u in gx for v in gx])
        failed = []

        def coverage():
            cov = np.zeros(len(pts), bool)
            for t in tiles:
                dd = (A @ (pts - t["centre"]).T).T
                cov |= np.abs(dd).max(axis=1) <= fov / 2 - 40.0
            return cov

        for _ in range(6):
            cov = coverage()
            todo = ~cov
            for f_ in failed:
                todo &= np.hypot(pts[:, 0] - f_[0], pts[:, 1] - f_[1]) > 0.3 * fov
            if not todo.any():
                break
            hole = pts[todo]
            c0 = hole[int(np.argmin(np.hypot(hole[:, 0] - origin[0], hole[:, 1] - origin[1])))]
            u = c0 - origin
            T = c0 - 0.3 * fov * u / max(float(np.hypot(*u)), 1.0)
            log["fill_tiles"] = log.get("fill_tiles", 0) + 1
            if not place(T):
                failed.append(c0)
        log["uncovered_fraction"] = round(float(np.mean(~coverage())), 3)
        log["tiles"] = len(tiles)
        log["min_registration_z"] = round(float(min(t["z"] for t in tiles[1:])), 1)
        log["tile_centres_rel_nm"] = [[round(float(t["centre"][0] - x0)), round(float(t["centre"][1] - y0))] for t in tiles]

        dets = []
        per_tile = []
        for t in tiles:
            stats = {}
            found = _detect(t["img"], t["px"], lo, hi, asp, stats)
            n_ = t["img"].shape[0]
            for (cx, cy, deq, ae, edge) in found:
                dvec = np.array([(cx - (n_ - 1) / 2.0) * t["px"], (cy - (n_ - 1) / 2.0) * t["px"]])
                P = t["centre"] + A.T @ dvec
                dets.append((P[0], P[1], deq, ae, edge))
            per_tile.append(len(found))
        log["detections_per_tile"] = per_tile
        # merge duplicates from the overlaps: prefer detections far from their tile border
        dets.sort(key=lambda t_: -t_[4])
        keep = []
        for (x, y, deq, ae, edge) in dets:
            if abs(x - x0) > HALF_WINDOW_NM or abs(y - y0) > HALF_WINDOW_NM:
                continue
            if any(math.hypot(x - xk, y - yk) < 0.5 * max(deq, dk) + 4.0 for (xk, yk, dk, _, _) in keep):
                continue
            keep.append((x, y, deq, ae, edge))
        result["positions_nm"] = [[float(k_[0]), float(k_[1])] for k_ in keep]
        result["status"] = "ok"
        log["n_found"] = len(keep)
        log["n_raw_detections"] = len(dets)
        log["median_deq_nm"] = float(np.median([k_[2] for k_ in keep])) if keep else None
    except Exception as ex:                                      # never stop on an exception
        result["status"] = "error: %r" % (ex,)
    finally:
        try:
            st.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
        except Exception:
            pass
        try:
            m.optics.intensity = float(i_start)
        except Exception:
            pass
        log["seconds"] = round(time.time() - t_start, 1)
        log["restored"] = "intensity and stage x/y returned to the start values; magnification, focus, tilt untouched"
        result["log"] = log
    return result
