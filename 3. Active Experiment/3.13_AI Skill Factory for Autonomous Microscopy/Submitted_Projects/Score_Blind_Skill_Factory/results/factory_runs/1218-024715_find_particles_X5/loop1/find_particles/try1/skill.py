"""find_particles: locate powder particles of a wanted size and aspect ratio in a 6 x 6 um region around the start view.

Physics
- Particles (MgO cubes, Au/ZnO spheres, ZnO rods) are thick compared with the carbon support: they scatter electrons out of
  the objective aperture and appear DARK on a bright field (mass-thickness contrast).  The start beam is converged to a
  small disc, so the intensity (C2, "brightness") is raised until the whole camera is evenly lit; it is put back at the end.
- At the working magnification (unchanged, 20 kx) one 1024 px frame is ~3 um wide, so a 6 um region needs a 3 x 3 mosaic.
  The stage readout is not exact, so tiles are placed by registering overlapping images (FFT cross-correlation of flat-fielded,
  band-passed frames) and not from the readout.  The stage-to-image axes (rotation, mirroring, scale) are measured with two
  small stage moves (+x, +y) before the mosaic; they only give the first guess of every tile shift, the registration decides.
- Positions are returned in the frame the skill can see: stage readout at the start + image position (nm), using the pixel
  size the camera reports and the measured orientation of the axes (orthonormalised, so a stage-scale error does not scale
  the particle positions).
- Detection: flat-field (median of a block-averaged copy), light Gaussian smoothing, noise sigma from the median absolute
  deviation, seeds below -3 sigma with a depth of at least -4.5 sigma, area measured at half of each particle's own depth
  (blur-independent size), touching round particles split by a distance-transform watershed.  Particles cut by a frame edge are dropped
  (the neighbouring tile has them whole), duplicates from overlaps are merged.
- Selection: a rod (ZnO) has a projected width equal to its diameter d and, with L/d fixed, an equivalent (volume) diameter of
  about 1.96 d; a round particle (sphere or cube) has an equivalent diameter of about 1.05 x its projected area diameter.
  Elongated blobs are rods: they are returned if the requested aspect range is needle-like (min >= 2) and the size fits;
  compact blobs are returned if the aspect range is round-like.
- Contrast: at the start focus MgO and ZnO particles are only ~1 % darker than the film (about the pixel noise); gold is
  stronger.  Weak-phase contrast grows with underfocus (measured on the twin: contrast z of MgO 0.8 -> 2.3 and of Au
  2.6 -> 7.7 from 0 to -1.5 um relative to the start focus, overfocus inverts it), so the objective is moved by a RELATIVE
  -1.5 um (the readback zero is arbitrary) and restored at the end.  The Fresnel fringe delocalisation at 200 kV is
  lambda x defocus / feature size, a few nm for these particles, below the tolerance (0.5 x diameter + 5 nm).  At this
  underfocus the particles show up as OUTLINES (dark/bright fringes, interior near background), so besides the dark-blob
  detector a band-pass edge-energy detector (filled outlines) is used.  Exposure is 1 s per tile (spread beam, low dose rate).
- Ignored on purpose: drift and thermal motion (a few nm per frame at most, below the 0.5 x diameter + 5 nm tolerance), lens
  hysteresis (no lens is cycled); Cs only adds fringes of a few nm at this defocus.
- Restored at the end: intensity, defocus and stage x/y (magnification, tilt, beam shift and tilt are never touched).
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage import measure, segmentation, feature
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Spread the beam, tile a 6 x 6 um region, register the tiles, segment dark particles and return "
                        "those matching the requested size (equivalent diameter, nm) and aspect ratio.",
         "parameters": {"size_nm": [20.0, 60.0], "aspect": [1.0, 1.6]}}

N_PX = 1024
EXPOSURE_S = 1.0                  # 1 s per tile: the edge-energy threshold was validated on 1 s frames (3 s over-triggered on film texture)
DEFOCUS_SHIFT_NM = -1500.0         # underfocus: Fresnel (phase) contrast makes the weakly absorbing particles visible
HALF_REGION_NM = 3000.0
ROD_EQD_PER_WIDTH = 1.957          # (1.5 * L/d)^(1/3) with L/d = 5 for a rod; only the shape class, not a fitted offset
ROUND_EQD_PER_AREA_D = 1.05        # cube (1.24 a vs 1.13 a for the area) and sphere (1) averaged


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
        ref = float(np.percentile(ndi.uniform_filter(d, 9), 98))          # brightest part of the lit area
        k = 32
        patches = min(d[:k, :k].mean(), d[:k, -k:].mean(), d[-k:, :k].mean(), d[-k:, -k:].mean(),
                      d[96:160, 96:160].mean())                           # four corners and the centre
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
    a = np.clip(a / max(s, 1e-9), -8.0, 8.0)
    return a - a.mean()


def _xcorr(ref, mov, maxlag=None, min_overlap=0.3):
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


def _segment(rel, px_nm, split, lo_nm):
    """Multi-scale dark-blob detection on a flat-fielded frame -> list of dicts (pixel coordinates, nm sizes).

    Most particles are only ~1 % darker than the background, about the pixel noise, so they are found by smoothing with
    Gaussians of growing width (matched filtering).  A particle is taken at the smallest scale where it is significant
    (>= 4.5 sigma of that scale), so strong particles keep their sharp outline; larger scales only add what the smaller
    ones did not claim.  The area is taken at half of the particle's own depth."""
    h, w = rel.shape
    min_area = max(4.0, 0.4 * math.pi * (0.5 * lo_nm / px_nm) ** 2)
    claimed = np.zeros(rel.shape, bool)
    out = []
    for s in (1.0, 1.8, 3.2, 5.6, 9.0):
        sm = ndi.gaussian_filter(rel, s)
        sm = sm - float(np.median(sm))
        sig = 1.4826 * float(np.median(np.abs(sm)))
        lab, nl = ndi.label(sm < -3.0 * sig)
        if nl == 0:
            continue
        mins = ndi.minimum(sm, lab, index=np.arange(1, nl + 1))
        cl_d = ndi.binary_dilation(claimed, iterations=max(1, int(round(1.5 * s)))) if claimed.any() else claimed
        reg = np.zeros(rel.shape, bool)
        for i, sl in enumerate(ndi.find_objects(lab), start=1):
            if sl is None or mins[i - 1] > -4.5 * sig:
                continue
            y0, y1 = max(sl[0].start - 1, 0), min(sl[0].stop + 1, h)
            x0, x1 = max(sl[1].start - 1, 0), min(sl[1].stop + 1, w)
            thr = max(0.5 * (-float(mins[i - 1])), 3.0 * sig)
            m = (sm[y0:y1, x0:x1] < -thr) & (lab[y0:y1, x0:x1] == i)
            if m.sum() < 4 or (m & cl_d[y0:y1, x0:x1]).any():
                continue
            reg[y0:y1, x0:x1] |= m
        if not reg.any():
            continue
        if split and s <= 3.2:
            dist = ndi.gaussian_filter(ndi.distance_transform_edt(reg), 0.8)
            cl, _n = ndi.label(reg)
            pk = feature.peak_local_max(dist, min_distance=3, threshold_abs=1.5, labels=cl, exclude_border=False)
            mk = np.zeros(reg.shape, int)
            for j, (yy, xx) in enumerate(pk, start=1):
                mk[yy, xx] = j
            lab2 = segmentation.watershed(-dist, mk, mask=reg)
            lab2 = np.where((lab2 == 0) & reg, cl + int(mk.max()), lab2)
        else:
            lab2, _n = ndi.label(reg)
        for rp in measure.regionprops(lab2, intensity_image=sm):
            if rp.area < min_area:
                continue
            minr, minc, maxr, maxc = rp.bbox
            cy, cx = rp.centroid
            major, minor = rp.axis_major_length, max(rp.axis_minor_length, 1e-3)
            length = major / 1.155
            out.append({"x": cx, "y": cy, "area_px": float(rp.area),
                        "d_area_nm": 2.0 * math.sqrt(rp.area / math.pi) * px_nm,
                        "elong": major / minor, "len_nm": length * px_nm,
                        "width_nm": rp.area / max(length, 1e-3) * px_nm,
                        "edge": float(min(minr, minc, h - maxr, w - maxc)), "scale_px": s,
                        "z": float(-rp.intensity_min / max(sig, 1e-12))})
        claimed |= reg
    return out, 0.0


def _segment_edges(rel, px_nm, lo_nm):
    """Outlined particles (underfocus Fresnel fringes): band-pass edge energy, thresholded against its own noise floor.

    The interior of a weakly absorbing particle stays near the background, only its rim carries contrast, so the squared
    band-passed image (energy) is smoothed, thresholded at 4 robust sigma above the median, closed and filled.  The mask
    is wider than the particle by about the smoothing lengths (~1 px per side), which is subtracted from sizes."""
    h, w = rel.shape
    bp = ndi.gaussian_filter(rel, 1.0) - ndi.gaussian_filter(rel, 2.5)
    en = ndi.gaussian_filter(bp ** 2, 1.5)
    med = float(np.median(en))
    sg = 1.4826 * float(np.median(np.abs(en - med)))
    mask = en > med + 4.0 * sg
    mask = ndi.binary_closing(mask, iterations=2)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_opening(mask, iterations=1)
    lab, _n = ndi.label(mask)
    out = []
    for rp in measure.regionprops(lab):
        d_blob = 2.0 * math.sqrt(rp.area / math.pi) * px_nm
        if d_blob < 0.6 * lo_nm:
            continue
        minr, minc, maxr, maxc = rp.bbox
        cy, cx = rp.centroid
        major, minor = rp.axis_major_length, max(rp.axis_minor_length, 1e-3)
        length = major / 1.155
        out.append({"x": cx, "y": cy, "area_px": float(rp.area), "d_area_nm": max(d_blob - 2.0 * px_nm, 0.5 * px_nm),
                    "elong": major / minor, "len_nm": length * px_nm,
                    "width_nm": max(rp.area / max(length, 1e-3) * px_nm - 2.0 * px_nm, 0.5 * px_nm),
                    "edge": float(min(minr, minc, h - maxr, w - maxc)), "scale_px": 0.0, "z": 0.0})
    return out


def _wanted(b, size, aspect):
    lo, hi = float(size[0]), float(size[1])
    needle = float(aspect[0]) >= 2.0
    if needle:
        if b["elong"] < 2.0 or b["len_nm"] < 2.2 * max(b["width_nm"], 1.0):
            return False
        return lo <= ROD_EQD_PER_WIDTH * b["width_nm"] <= hi
    if b["elong"] > 1.8:
        return False
    return lo <= ROUND_EQD_PER_AREA_D * b["d_area_nm"] <= hi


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

        def move(dx, dy):
            st.absolute_move(StagePosition(x=(sx0 + dx) * 1e-9, y=(sy0 + dy) * 1e-9))

        # axes: two small stage moves, registered against the start frame over the whole field
        cal = 0.27 * fov
        A = np.zeros((2, 2))
        zs = []
        for col, (dx, dy) in enumerate([(cal, 0.0), (0.0, cal)]):
            move(dx, dy)
            d, _p = _acq(m, 512, EXPOSURE_S * 0.5)       # half-size frame: same field, coarser pixels
            n_img += 1
            rel = _flat(d)
            a_prep = _prep(rel, 1.0)
            ref_small = _prep(ndi.zoom(rels[0], 0.5, order=1), 1.0)
            r = _xcorr(ref_small, a_prep, maxlag=None, min_overlap=0.3)
            if r is None:
                raise RuntimeError("axis calibration failed")
            A[:, col] = np.array([r[0] * 2.0, r[1] * 2.0]) / (dx + dy)     # image px per stage nm
            zs.append(r[2])
        if abs(np.linalg.det(A)) < 1e-12:
            raise RuntimeError("axis calibration is singular")
        B = np.linalg.inv(A)                                # stage nm per image px
        u, s_, vt = np.linalg.svd(B)
        rot = u @ vt                                        # orthonormal image(px) -> stage(nm) map (rotation / mirror)
        scale_stage = float(np.sqrt(abs(np.linalg.det(B)))) / px     # stage nm moved per image-nm (1 = perfect)
        # tile plan (odd grid centred on the start view)
        need = HALF_REGION_NM - 0.45 * fov
        nh = max(1, int(math.ceil(need / (0.65 * fov)))) if need > 0 else 1
        step = max(need / nh, 0.5 * fov) if need > 0 else 0.5 * fov
        step = min(step, 0.7 * fov)
        plan = [(0, 0)]
        order = sorted([(i, j) for i in range(-nh, nh + 1) for j in range(-nh, nh + 1) if (i, j) != (0, 0)],
                       key=lambda q: (max(abs(q[0]), abs(q[1])), abs(q[0]) + abs(q[1])))
        plan += order
        shifts = {0: (0.0, 0.0)}
        dstage = {0: (0.0, 0.0)}
        qual = {0: 99.0}
        tiles = {0: 0}
        for k, (i, j) in enumerate(plan[1:], start=1):
            dx, dy = i * step, j * step
            move(dx, dy)
            d, _p = _acq(m, N_PX, EXPOSURE_S)
            n_img += 1
            rel = _flat(d)
            rels[k] = rel
            mp = _prep(rel, 1.5)
            reg[k] = mp
            dstage[k] = (dx, dy)
            best = None
            cands = sorted(shifts.keys(), key=lambda q: math.hypot(dstage[q][0] - dx, dstage[q][1] - dy))
            for jj in cands[:4]:
                guess = A @ np.array([dx - dstage[jj][0], dy - dstage[jj][1]])      # shift of tile k relative to tile jj
                for radius in (40, 110):
                    r = _register(reg[jj], mp, guess, radius)
                    if r is not None and (best is None or r[2] > best[2]):
                        best = (shifts[jj][0] + r[0], shifts[jj][1] + r[1], r[2], jj)
                    if r is not None and r[2] > 8.0:
                        break
                if best is not None and best[2] > 8.0:
                    break
            if best is None or best[2] < 5.0:
                jj = cands[0]
                guess = np.array(shifts[jj]) + A @ np.array([dx - dstage[jj][0], dy - dstage[jj][1]])
                best = (float(guess[0]), float(guess[1]), best[2] if best else 0.0, jj)
                notes.append("tile %d registered poorly (using the stage prediction)" % k)
            shifts[k] = (best[0], best[1])
            qual[k] = best[2]
        # detection
        split = float(aspect[0]) < 2.0
        found = []
        sig_all = []
        for k, rel in rels.items():
            blobs, _sg = _segment(rel, px, split, float(size_nm[0]))
            blobs = blobs + _segment_edges(rel, px, float(size_nm[0]))      # sharp dark blobs first, outlines after
            sig_all.append(1.4826 * float(np.median(np.abs(rel - np.median(rel)))))
            tx, ty = shifts[k]
            for b in blobs:
                if b["edge"] < 6 or not _wanted(b, size_nm, aspect):
                    continue
                vx, vy = (b["x"] + tx - cen) * px, (b["y"] + ty - cen) * px      # nm in the start frame (image axes)
                sx, sy = rot @ np.array([vx, vy])
                found.append({"x": sx0 + float(sx), "y": sy0 + float(sy), "edge": b["edge"], "d": b["d_area_nm"]})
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
                  "n_blobs_wanted_before_dedupe": len(found), "stage_to_image_px_per_nm": A.tolist(), "image_to_stage_rotation": rot.tolist(),
                  "stage_scale_vs_image": scale_stage, "calibration_z": zs, "tile_step_nm": step,
                  "tile_registration_z": {str(k): v for k, v in qual.items()}, "tile_shifts_px": {str(k): v for k, v in shifts.items()},
                  "noise_sigma": float(np.mean(sig_all)) if sig_all else None, "notes": notes,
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
