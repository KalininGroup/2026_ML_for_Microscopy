"""find_particles: locate powder particles of a wanted size and aspect ratio in a 6 x 6 um region around the start view.

Physics
- The powder (MgO cubes, Au spheres, ZnO rods) sits on an amorphous carbon film.  At the start focus a 20-60 nm MgO/ZnO
  particle changes the intensity by well under 1 % (the shot noise of one frame is ~0.7-1.4 %), so it is invisible.  The
  contrast of a thin object is phase contrast: it grows roughly linearly with defocus because the Fresnel fringes along the
  particle edge get stronger (CTF ~ sin(pi * lambda * df * k^2)).  So the objective is moved by a RELATIVE -4 um (the
  readback zero is arbitrary) and put back at the end.  At that defocus every particle is an outlined shape: a pair of bright
  and dark fringes of a few pixels around its edge, interior near the background.  The carbon-film grain is also amplified,
  but it is a stationary, fine-grained texture, while the particle fringes are coherent, larger and much stronger.
  The delocalisation of the fringes is about lambda * df / d (200 kV: 2.5 pm * 4 um / 30 nm = 0.3 nm), far below the
  tolerance of 0.5 x diameter + 5 nm.  Larger defocus (-8 um) gave no better contrast-to-texture ratio than -4 um.
- The specimen is imaged with a spread beam (intensity raised until the whole camera is lit) at the unchanged 20 kx, one
  1024 px frame is ~3 um wide, so the 6 x 6 um region is a 3 x 3 mosaic.  Exposure is 3 s per frame: the spread-beam dose rate
  is small (the beam current is shared by a ~3.5 um disc), and beyond ~1-2 s the noise is dominated by the static film texture
  (which does not average away), not by shot noise, so more dose would not help.
- Frames are placed by registering overlapping images (FFT cross-correlation of flat-fielded, band-passed frames).  At -4 um
  the static film texture is ~3 x stronger than at -1.5 um, which makes registration reliable.  The stage readback is not
  trusted for more than a first guess: the first two stage moves (+x, +y; about half a field) measure the 2 x 2 map from stage
  nm to image px (rotation, mirroring, scale), the remaining tiles are aimed with it and registered with a wide search, and
  the coverage of the 6 x 6 um square is checked from the registered positions (a tile is added over a hole).
- Positions are returned in the frame the skill can see: stage readout at the start + image position (nm), using the pixel
  size the camera reports and the measured orientation of the axes (orthonormalised, so a stage-scale error does not scale
  particle positions).
- Detection: flat-field, high-pass, local RMS of the fringe signal; threshold on its own robust noise level (median + k MAD of
  the RMS map, so it adapts to the film texture and the dose); closing and hole filling turn the outline into a filled
  footprint, touching particles are split by a distance-transform watershed.  Size comes from the footprint area (the filter
  blur widening is removed), a rod is a footprint with a high elongation; the volume-equivalent diameter of a rod is computed
  from its measured width and length ((1.5 d^2 L)^(1/3)), a cube/sphere from its projected area.  Particles cut by a frame
  edge are dropped (the neighbouring tile has them whole), duplicates from overlaps are merged.
- Ignored on purpose: drift and thermal motion (a few nm per frame at most, below the 0.5 x diameter + 5 nm tolerance), lens
  hysteresis (no lens is cycled); Cs only adds fringes of ~1 nm at this defocus.  The twin's specimen has a hole in the film; it
  needs no special handling.
- Restored at the end: intensity, defocus and stage x/y (magnification, tilt, beam shift and tilt are never touched).  The
  return value reports what was measured (pixel size, axes, scale, registration quality, counts, number of images).
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage import measure, segmentation, feature
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Spread the beam, strongly underfocus for Fresnel-fringe contrast, tile a 6 x 6 um region, register "
                        "the tiles, detect outlined particles and return those matching the requested size (equivalent "
                        "diameter, nm) and aspect ratio.",
         "parameters": {"size_nm": [20.0, 60.0], "aspect": [1.0, 1.6]}}

N_PX = 1024
EXPOSURE_S = 3.0
DEFOCUS_SHIFT_NM = -4000.0         # relative underfocus: phase (Fresnel fringe) contrast of thin particles
HALF_REGION_NM = 3000.0
HP_SIGMA_PX = 4.0                  # high-pass scale (removes thickness / illumination gradients)
ENERGY_SIGMA_PX = 2.0              # smoothing of the squared fringe signal
K_THRESHOLD = 6.0                  # detection level in robust sigmas of the RMS map
PEAK_FRACTION = 0.5                # footprint level as a fraction of the blob's own rim RMS above the background level
SHRINK_PX = 1.2 * ENERGY_SIGMA_PX  # per-side widening of the footprint by the energy window (about 1.2 sigma of its blur)
EDGE_MARGIN_PX = 6


def _acq(m, n, t):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return img.data.astype(float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _spread_beam(m):
    """Raise the intensity until the corners of the camera are as bright as the centre."""
    o = m.optics
    i0 = float(o.intensity)
    inten = i0
    flat = False
    for _ in range(14):
        d, _px = _acq(m, 256, 0.1)
        ref = float(np.percentile(ndi.uniform_filter(d, 9), 98))
        k = 32
        patches = min(d[:k, :k].mean(), d[:k, -k:].mean(), d[-k:, :k].mean(), d[-k:, -k:].mean(), d[96:160, 96:160].mean())
        if ref > 0 and patches > 0.8 * ref:
            flat = True
            break
        inten = min(inten + 0.03, 1.0)
        o.intensity = inten
    if flat:
        inten = min(inten + 0.02, 1.0)
        o.intensity = inten
    return i0, inten, flat


def _flat(d):
    n = d.shape[0]
    f = 8
    small = d[:n // f * f, :n // f * f].reshape(n // f, f, n // f, f).mean(axis=(1, 3))
    bg = ndi.median_filter(small, size=9, mode="nearest")
    bg = ndi.zoom(bg, f, order=1)
    bg = np.maximum(bg, 1e-3 * max(float(bg.max()), 1e-9))
    return d[:bg.shape[0], :bg.shape[1]] / bg - 1.0


def _prep(rel, sigma):
    a = ndi.gaussian_filter(rel, sigma)
    a = a - np.median(a)
    s = 1.4826 * np.median(np.abs(a))
    a = np.clip(a / max(s, 1e-9), -6.0, 6.0)
    return a - a.mean()


def _xcorr(ref, mov, maxlag=None, min_overlap=0.2):
    """Shift t=(tx, ty) (pixels, x = column) with mov(p) = ref(p + t); also a peak z-score."""
    h, w = ref.shape
    win = np.outer(np.hanning(h), np.hanning(w)) ** 0.5
    a, b = ref * win, mov * win
    s = (2 * h, 2 * w)
    c = np.fft.irfft2(np.fft.rfft2(a, s) * np.conj(np.fft.rfft2(b, s)), s)
    ly = np.fft.fftfreq(s[0], 1.0 / s[0]).astype(int)
    lx = np.fft.fftfreq(s[1], 1.0 / s[1]).astype(int)
    ovy = np.clip((h - np.abs(ly)) / h, 0, 1)[:, None]
    ovx = np.clip((w - np.abs(lx)) / w, 0, 1)[None, :]
    ov = ovy * ovx
    valid = ov >= min_overlap
    if maxlag is not None:
        valid &= (np.abs(ly)[:, None] <= maxlag) & (np.abs(lx)[None, :] <= maxlag)
    cn = c / np.maximum(ov, 1e-3)
    vals = cn[valid]
    if vals.size < 10:
        return None
    cm = np.where(valid, cn, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(cm)), cm.shape)
    peak = cm[iy, ix]
    z = (peak - vals.mean()) / max(vals.std(), 1e-9)

    def sub(arr, i, axis_len):
        am, a0, ap = arr[(i - 1) % axis_len], arr[i], arr[(i + 1) % axis_len]
        den = am - 2 * a0 + ap
        if not (np.isfinite(am) and np.isfinite(ap)) or den >= 0:
            return 0.0
        return float(np.clip(0.5 * (am - ap) / den, -0.5, 0.5))

    dy = sub(cn[:, ix], iy, s[0])
    dx = sub(cn[iy, :], ix, s[1])
    return float(lx[ix] + dx), float(ly[iy] + dy), float(z)


def _register(ref, mov, t0, radius):
    """Refine a first guess t0 (px) of the shift between full-size prepared frames, using only their overlap."""
    h, w = ref.shape
    tx0, ty0 = int(round(t0[0])), int(round(t0[1]))
    x0, x1 = max(0, -tx0), min(w, w - tx0)
    y0, y1 = max(0, -ty0), min(h, h - ty0)
    if x1 - x0 < 96 or y1 - y0 < 96:
        return None
    rc = ref[y0 + ty0:y1 + ty0, x0 + tx0:x1 + tx0]
    mc = mov[y0:y1, x0:x1]
    r = _xcorr(rc - rc.mean(), mc - mc.mean(), maxlag=radius, min_overlap=0.5)
    if r is None:
        return None
    return tx0 + r[0], ty0 + r[1], r[2]


def _detect(rel, px_nm, split):
    """Outlined (Fresnel-fringe) particles -> list of blobs with pixel centroid and sizes in nm.

    The fringe signal is the high-passed frame; its local RMS is high along particle edges and at the film-grain level
    elsewhere.  The level is taken from the frame itself (median + K MAD of the RMS map)."""
    h, w = rel.shape
    hp = rel - ndi.gaussian_filter(rel, HP_SIGMA_PX)
    rms = np.sqrt(ndi.gaussian_filter(hp ** 2, ENERGY_SIGMA_PX))
    med = float(np.median(rms))
    sg = 1.4826 * float(np.median(np.abs(rms - med)))
    mask = rms > med + K_THRESHOLD * sg
    mask = ndi.binary_closing(mask, iterations=2)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_opening(mask, iterations=1)
    if split:
        dist = ndi.gaussian_filter(ndi.distance_transform_edt(mask), 1.0)
        cl, _n = ndi.label(mask)
        pk = feature.peak_local_max(dist, min_distance=4, threshold_abs=2.0, labels=cl, exclude_border=False)
        mk = np.zeros(mask.shape, int)
        for j, (yy, xx) in enumerate(pk, start=1):
            mk[yy, xx] = j
        lab = segmentation.watershed(-dist, mk, mask=mask)
        lab = np.where((lab == 0) & mask, cl + int(mk.max()), lab)
    else:
        lab, _n = ndi.label(mask)
    shrink = SHRINK_PX                           # blur of the energy window that still widens the half-peak footprint
    out = []
    for rp in measure.regionprops(lab):
        if rp.area < 6:
            continue
        minr, minc, maxr, maxc = rp.bbox
        y0, y1, x0, x1 = max(minr - 2, 0), min(maxr + 2, h), max(minc - 2, 0), min(maxc + 2, w)
        own = lab[y0:y1, x0:x1] == rp.label
        loc = rms[y0:y1, x0:x1]
        pk = float(np.percentile(loc[own], 90))
        tight = own & (loc > med + PEAK_FRACTION * (pk - med))          # footprint at a fraction of the particle's own rim level
        tight = ndi.binary_fill_holes(ndi.binary_closing(tight, iterations=1))
        lt, nt = ndi.label(tight)
        if nt == 0:
            continue
        if nt > 1:
            sz = ndi.sum(tight, lt, index=np.arange(1, nt + 1))
            tight = lt == (int(np.argmax(sz)) + 1)
        rp2 = measure.regionprops(tight.astype(int))[0]
        if rp2.area < 6:
            continue
        cy, cx = rp2.centroid
        cy, cx = cy + y0, cx + x0
        major, minor = rp2.axis_major_length, max(rp2.axis_minor_length, 1e-3)
        rp = rp2
        d_area = max(2.0 * math.sqrt(rp.area / math.pi) - 2.0 * shrink, 0.5) * px_nm
        if major / minor >= 2.0:                 # elongated: a rectangle of length L has a moment ellipse of 1.155 L
            l_raw = major / 1.155
            w_raw = rp.area / max(l_raw, 1e-3)
        else:                                    # round: the moment ellipse axes are the diameters
            l_raw, w_raw = major, minor
        length = max(l_raw - 2.0 * shrink, 0.5) * px_nm
        width = max(w_raw - 2.0 * shrink, 0.5) * px_nm
        out.append({"x": cx, "y": cy, "d_area_nm": d_area, "len_nm": length, "width_nm": width,
                    "elong": length / max(width, 1.0), "edge": float(min(minr, minc, h - maxr, w - maxc)),
                    "strength": float((pk - med) / max(sg, 1e-12))})
    return out


def _wanted(b, size, aspect):
    lo, hi = float(size[0]), float(size[1])
    a_lo, a_hi = float(aspect[0]), float(aspect[1])
    L, d = b["len_nm"], max(b["width_nm"], 1.0)
    ar = max(L / d, 1.0)
    if ar >= 2.0:                                           # rod: volume-equivalent diameter of a cylinder
        eqd = (1.5 * d * d * L) ** (1.0 / 3.0)
    else:                                                   # cube / sphere: from the projected area
        eqd = 1.05 * b["d_area_nm"]
        ar = 1.0
    return lo <= eqd <= hi and a_lo <= ar <= a_hi


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), **params):
    m = microscope
    st = m.specimen.stage
    notes = []
    p0 = st.position
    sx0, sy0 = float(p0.x) * 1e9, float(p0.y) * 1e9
    inten0 = float(m.optics.intensity)
    foc = m.optics.focusing.tem
    def0 = float(foc.defocus)
    result = {"positions_nm": [], "success": False}
    try:
        i0, i1, flat = _spread_beam(m)
        if not flat:
            notes.append("beam did not become flat: intensity limit reached")
        foc.defocus = def0 + DEFOCUS_SHIFT_NM * 1e-9
        d0, px = _acq(m, N_PX, EXPOSURE_S)
        n_img = 1
        fov = N_PX * px
        cen = (N_PX - 1) / 2.0
        rel0 = _flat(d0)
        reg = {0: _prep(rel0, 1.5)}
        rels = {0: rel0}
        shifts = {0: (0.0, 0.0)}                 # tile k in tile-0 pixels: p0 = p_k + shift
        qual = {0: 99.0}

        def move(dx, dy):
            st.absolute_move(StagePosition(x=(sx0 + dx) * 1e-9, y=(sy0 + dy) * 1e-9))

        def grab(k):
            nonlocal n_img
            d, _p = _acq(m, N_PX, EXPOSURE_S)
            n_img += 1
            rel = _flat(d)
            rels[k] = rel
            reg[k] = _prep(rel, 1.5)

        def place(k, guess_px, radius):
            """Register tile k against the registered tile whose guessed position is nearest; best peak wins."""
            best = None
            cands = sorted(shifts.keys(), key=lambda q: math.hypot(shifts[q][0] - guess_px[0], shifts[q][1] - guess_px[1]))
            for jj in cands[:3]:
                g = (guess_px[0] - shifts[jj][0], guess_px[1] - shifts[jj][1])
                for rad in (radius, 2 * radius):
                    r = _register(reg[jj], reg[k], g, rad)
                    if r is not None and (best is None or r[2] > best[2]):
                        best = (shifts[jj][0] + r[0], shifts[jj][1] + r[1], r[2])
                    if r is not None and r[2] > 9.0:
                        break
                if best is not None and best[2] > 9.0:
                    break
            if best is None or best[2] < 6.0:
                best = (float(guess_px[0]), float(guess_px[1]), best[2] if best else 0.0)
                notes.append("tile %d registered poorly (using the aimed position)" % k)
            shifts[k] = (best[0], best[1])
            qual[k] = best[2]

        # axes: stage +x and +y moves of half a field, registered over the whole overlap (no prior guess)
        step = 0.5 * fov
        A = np.zeros((2, 2))
        for col, k, (dx, dy) in ((0, 1, (step, 0.0)), (1, 2, (0.0, step))):
            move(dx, dy)
            grab(k)
            r = _xcorr(reg[0], reg[k], maxlag=None, min_overlap=0.2)
            if r is None:
                raise RuntimeError("axis calibration failed")
            shifts[k] = (r[0], r[1])
            qual[k] = r[2]
            A[:, col] = np.array([r[0], r[1]]) / (dx + dy)           # image px per stage nm (tile shift = A @ stage move)
        if abs(np.linalg.det(A)) < 1e-12:
            raise RuntimeError("axis calibration is singular")
        B = np.linalg.inv(A)                                         # stage nm per image px
        u, _s, vt = np.linalg.svd(B)
        rot = u @ vt                                                 # orthonormal image(px) -> stage(nm) map
        scale_stage = float(np.sqrt(abs(np.linalg.det(B)))) / px     # stage nm moved per image nm (1 = perfect)
        # grid of the remaining tiles aimed in image space with the measured map; registration decides the final place
        stage_xy = {1: (step, 0.0), 2: (0.0, step)}
        nxt = 3
        grid = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) not in ((0, 0),)]
        # tile 1 / 2 sit at +1 along image-x of the measured shift: find which grid cell each one covers
        s_px = step / px * 1.0
        for (i, j) in sorted(grid, key=lambda q: (abs(q[0]) + abs(q[1]), q)):
            tgt = np.array([i * s_px * px, j * s_px * px]) / px * 1.0            # target shift of the tile in px
            tgt = np.array([i * 0.5 * N_PX, j * 0.5 * N_PX])
            if any(math.hypot(shifts[q][0] - tgt[0], shifts[q][1] - tgt[1]) < 0.25 * N_PX for q in (1, 2)):
                continue
            stage = B @ tgt
            move(float(stage[0]), float(stage[1]))
            stage_xy[nxt] = (float(stage[0]), float(stage[1]))
            grab(nxt)
            place(nxt, (float(tgt[0]), float(tgt[1])), 90)
            nxt += 1
        # coverage of the +-3 um square (in image nm, tile-0 frame) by the registered tiles; fill the largest hole
        for _extra in range(3):
            cell = 150.0
            g = np.arange(-HALF_REGION_NM + cell / 2, HALF_REGION_NM, cell)
            # the square is defined in stage space: image-space cells of the region corners through rot^-1
            cov = np.zeros((len(g), len(g)), bool)
            gx, gy = np.meshgrid(g, g)
            pts_stage = np.stack([gx.ravel(), gy.ravel()])
            pts_img = (np.linalg.inv(rot) @ pts_stage) / px + cen                     # px in the tile-0 frame
            for k2, (tx, ty) in shifts.items():
                inside = ((pts_img[0] - tx) > EDGE_MARGIN_PX) & ((pts_img[0] - tx) < N_PX - EDGE_MARGIN_PX) & \
                         ((pts_img[1] - ty) > EDGE_MARGIN_PX) & ((pts_img[1] - ty) < N_PX - EDGE_MARGIN_PX)
                cov |= inside.reshape(cov.shape)
            if cov.mean() > 0.985 or len(shifts) >= 12:
                break
            lab_h, nh = ndi.label(~cov)
            sizes = ndi.sum(~cov, lab_h, index=np.arange(1, nh + 1))
            big = int(np.argmax(sizes)) + 1
            hy, hx = ndi.center_of_mass(lab_h == big)
            tgt_stage = np.array([g[int(round(hx))], g[int(round(hy))]])
            tgt = (np.linalg.inv(rot) @ tgt_stage) / px + cen - cen              # px, tile-0 frame centre
            tgt = tgt - 0.0
            stage = B @ tgt
            move(float(stage[0]), float(stage[1]))
            stage_xy[nxt] = (float(stage[0]), float(stage[1]))
            grab(nxt)
            place(nxt, (float(tgt[0]), float(tgt[1])), 90)
            nxt += 1
            notes.append("added tile %d over a coverage hole" % (nxt - 1))
        cov_frac = float(cov.mean())
        # refit the stage -> image map on ALL registered moves: each move has a random stage error of tens of nm, so the
        # axes (rotation, mirror, scale) from two moves are good to ~1 deg, which is 50 nm at 3 um from the centre
        ks = [k for k in stage_xy if k in shifts and qual.get(k, 0.0) >= 6.0]
        axes_fit = {"n_moves_used": len(ks), "angle_change_deg": 0.0}
        if len(ks) >= 4:
            try:
                cmd = np.array([stage_xy[k] for k in ks], float)
                img = np.array([shifts[k] for k in ks], float)
                at, _res, _rk, _sv = np.linalg.lstsq(cmd, img, rcond=None)         # img = cmd @ A^T
                a_fit = at.T
                if np.all(np.isfinite(a_fit)) and abs(np.linalg.det(a_fit)) > 1e-12:
                    b_fit = np.linalg.inv(a_fit)
                    u2, _s2, vt2 = np.linalg.svd(b_fit)
                    rot2 = u2 @ vt2
                    dmat = np.linalg.inv(rot) @ rot2
                    dtheta = math.degrees(math.atan2(float(dmat[1, 0]), float(dmat[0, 0])))
                    if np.sign(np.linalg.det(rot2)) == np.sign(np.linalg.det(rot)) and abs(dtheta) < 6.0:
                        axes_fit["angle_change_deg"] = dtheta
                        A, B, rot = a_fit, b_fit, rot2
                        scale_stage = float(np.sqrt(abs(np.linalg.det(B)))) / px
            except Exception as ex_fit:                       # keep the two-move axes if the refit fails
                notes.append("axes refit failed: %r" % (ex_fit,))
        # detection
        round_like = float(aspect[0]) < 2.0
        found = []
        for k, rel in rels.items():
            blobs = _detect(rel, px, round_like)
            tx, ty = shifts[k]
            for b in blobs:
                if b["edge"] < EDGE_MARGIN_PX or not _wanted(b, size_nm, aspect):
                    continue
                vx, vy = (b["x"] + tx - cen) * px, (b["y"] + ty - cen) * px      # nm in the start frame (image axes)
                sx, sy = rot @ np.array([vx, vy])
                found.append({"x": sx0 + float(sx), "y": sy0 + float(sy), "edge": b["edge"], "d": b["d_area_nm"],
                              "s": b["strength"]})
        found.sort(key=lambda q: -q["edge"])
        acc = []
        for f in found:
            if abs(f["x"] - sx0) > HALF_REGION_NM or abs(f["y"] - sy0) > HALF_REGION_NM:
                continue
            tol = 0.5 * f["d"] + 4.0
            if all(math.hypot(f["x"] - a["x"], f["y"] - a["y"]) > tol for a in acc):
                acc.append(f)
        result = {"positions_nm": [[a["x"], a["y"]] for a in acc], "success": True, "n_found": len(acc),
                  "n_images": n_img, "pixel_nm": px, "fov_nm": fov, "intensity_start": i0, "intensity_used": i1,
                  "beam_flat": flat, "defocus_shift_nm": DEFOCUS_SHIFT_NM, "exposure_s": EXPOSURE_S,
                  "n_found_before_dedupe": len(found), "stage_to_image_px_per_nm": A.tolist(),
                  "image_to_stage_rotation": rot.tolist(), "stage_scale_vs_image": scale_stage,
                  "tile_registration_z": {str(k): v for k, v in qual.items()},
                  "tile_shifts_px": {str(k): v for k, v in shifts.items()}, "coverage_fraction": cov_frac,
                  "axes_refit": axes_fit,
                  "notes": notes,
                  "restored": "intensity, defocus and stage x/y; magnification, tilt, beam shift/tilt untouched"}
    except Exception as ex:                                  # leave the instrument in a safe state and say what happened
        result["error"] = repr(ex)
        result["notes"] = notes
    finally:
        try:
            st.absolute_move(StagePosition(x=sx0 * 1e-9, y=sy0 * 1e-9))
        except Exception as ex:
            result["restore_stage_error"] = repr(ex)
        try:
            m.optics.intensity = inten0
        except Exception as ex:
            result["restore_intensity_error"] = repr(ex)
        try:
            foc.defocus = def0
        except Exception as ex:
            result["restore_defocus_error"] = repr(ex)
    return result
