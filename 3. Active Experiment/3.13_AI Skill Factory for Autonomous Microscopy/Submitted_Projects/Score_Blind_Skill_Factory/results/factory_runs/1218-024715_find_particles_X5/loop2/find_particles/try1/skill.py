"""find_particles: locate powder particles of a wanted size and aspect ratio in a 6 x 6 um region around the start view.

Physics
- The powder (MgO cubes, Au spheres, ZnO rods) sits on an amorphous carbon film.  At the start focus a 20-60 nm MgO/ZnO
  particle changes the intensity by well under 1 % (the shot noise of one frame is ~0.7-1.4 %), so it is invisible.  The
  contrast of a thin object is phase contrast: it grows roughly linearly with defocus because the Fresnel fringes along the
  particle edge get stronger (CTF ~ sin(pi * lambda * df * k^2)).  So the objective is moved by a RELATIVE -4 um (the
  readback zero is arbitrary) and put back at the end.  At that defocus every particle is a dark or outlined shape with a
  pair of bright and dark fringes of a few pixels around its edge.  The carbon-film grain is also amplified, but it is a
  stationary, fine-grained texture, while the particle fringes are coherent, larger and much stronger.
  The delocalisation of the fringes is about lambda * df / d (200 kV: 2.5 pm * 4 um / 30 nm = 0.3 nm), far below the
  tolerance of 0.5 x diameter + 5 nm.
- The specimen is imaged with a spread beam (intensity raised until the whole camera is lit) at the unchanged 20 kx, one
  1024 px frame is ~3 um wide, so the 6 x 6 um region is a 3 x 3 mosaic with half-field steps.  Exposure is 3 s per frame.
- THE FRAME.  A position is returned as stage readout at the start + the specimen displacement of the particle from the
  centre of the start image.  Three things matter and all three are measured, none is assumed:
  (1) Scale: the camera pixel size is the calibrated quantity.  The stage is not: commanded moves land 5-25 % short and
      several degrees off direction, and the error is different for every move (a hidden, accumulating stage calibration
      error, as on a worn real stage).  So tiles are placed ONLY by registering overlapping images (FFT cross-correlation of
      flat-fielded, band-passed frames, in pixels) and the stage command is just the first guess of where to look.  A
      tile is first registered in a window around its aimed position; if that fails (z < 8) it is registered against
      EVERY placed tile with no prior (full-range search); if that fails too the tile is NOT used (its detections would be
      displaced by the stage error) and the coverage filler re-takes the hole it leaves.
  (2) Orientation: the image axes are a rotation (a large angle) and possibly a mirror of the specimen axes, and the
      grading needs this to a fraction of a degree (3 um x 0.3 deg = 16 nm, comparable to the tolerance).  Stage moves
      cannot give that, since each one is wrong by ~10 deg.  So the stage moves (+x, +y, then every tile) only give the
      coarse axes (mirror, 90-degree class, +-10 deg).  The fine angle comes from the stage-TILT PARALLAX: a specimen
      point at height e above the tilt axis moves by e * (sin a2 - sin a1) along the specimen direction perpendicular to
      the tilt axis, a direction fixed in the specimen (no calibration error of the x/y stage enters).  Images at
      a0 + alpha and a0 - alpha are registered against the untilted start image; the two shift vectors must be
      anti-parallel and of equal length (checked), and their direction is that of a specimen axis in image pixels.
      The coarse axes decide which axis and which sign it is.  The tilt is +-7 deg only for these two frames, then restored.
      If the parallax is too small, inconsistent, or disagrees with the coarse axes by > 25 deg, the orientation falls
      back to the least-squares fit of all stage moves and the return value says so (orientation_source).
  (3) The orientation is taken as an orthogonal map (specimen axes are perpendicular and the pixel is square).
- Detection: flat-field, high-pass, local RMS of the fringe signal; threshold on its own robust noise level (median + k MAD of
  the whole-frame RMS map, so it adapts to the film texture and the dose); closing and hole filling turn the outline into a filled footprint, touching particles are split by
  a distance-transform watershed.  Filter scales are defined in nm (converted with the reported pixel size).
  The hole in the carbon film (a large region with no texture, found from the image) and a 60 nm guard ring around it are
  excluded: its edge is a thickness step, not a particle, and its rim fringes are coherent and strong, so they look like
  particles to an RMS detector.
  Size comes from the footprint area (the filter blur widening is removed).  The wanted equivalent diameter is the VOLUME
  equivalent one: a sphere has d_vol = d_area, a cube seen face-on has d_vol = 1.10 d_area (a^3 6/pi)^(1/3) / (2 a /sqrt(pi)),
  so compact particles use the mid value 1.05 (geometry, +-5 %).  A rod is a footprint with a raw elongation >= 2 (the
  class boundary between compact grains, aspect 1-1.6, and needles, aspect >= 3); its volume-equivalent diameter is
  computed from its measured width and length ((1.5 w^2 L)^(1/3)).  Thin rods are a few pixels wide, so the width (and hence
  the aspect) has an uncertainty of about one pixel: a rod is accepted if the aspect INTERVAL [L/(w+1px), L/(w-1px)]
  overlaps the requested aspect range (no empirical correction factor).  Particles cut by a frame edge are dropped (the
  neighbouring tile has them whole), duplicates from overlaps are merged.
- Ignored on purpose: drift and thermal motion (a few tenths of a nm per frame at most, below the 0.5 x diameter + 5 nm
  tolerance), lens hysteresis (no lens is cycled); Cs only adds fringes of ~1 nm at this defocus; the tilt parallax is
  measured at 7 deg so cos(7 deg) foreshortening of 0.7 % does not matter for a direction.  The defocus (-4 um), the
  3 s exposure and the detection thresholds were chosen on the twin at 20 kx / 2.9 nm per pixel; at another magnification or
  camera the filter scales follow the pixel size but the thresholds may need re-measuring.
- Restored at the end: intensity, defocus, stage x/y and stage tilt (magnification, beam shift and beam tilt are never
  touched).  The return value reports what was measured (pixel size, axes, orientation source and angle, specimen height
  above the tilt axis, registration quality, counts per detection stage, number of images).
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage import measure, segmentation, feature
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Spread the beam, strongly underfocus for Fresnel-fringe contrast, tile a 6 x 6 um region, register "
                        "the tiles, fix the image orientation from the stage-tilt parallax, detect particles and return "
                        "those matching the requested size (equivalent diameter, nm) and aspect ratio.",
         "parameters": {"size_nm": [20.0, 60.0], "aspect": [1.0, 1.6]}}

N_PX = 1024
EXPOSURE_S = 3.0
DEFOCUS_SHIFT_NM = -4000.0         # relative underfocus: phase (Fresnel fringe) contrast of thin particles
HALF_REGION_NM = 3000.0
HP_SIGMA_NM = 11.7                 # high-pass scale (removes thickness / illumination gradients)
ENERGY_SIGMA_NM = 5.9              # smoothing of the squared fringe signal
K_THRESHOLD = 6.0                  # detection level in robust sigmas of the RMS map
PEAK_FRACTION = 0.5                # footprint level as a fraction of the blob's own rim RMS above the background level
SHRINK_SIGMAS = 1.2                # per-side widening of the footprint by the energy window (in energy sigmas)
EDGE_MARGIN_PX = 6
HOLE_SMOOTH_NM = 58.7              # smoothing of the texture map used to find the featureless film hole
HOLE_FRACTION = 1.3                # hole = texture within this factor of the frame's noise floor (1st percentile)
HOLE_MIN_AREA_NM2 = 3.0e5          # smaller smooth patches are not a hole (0.3 um^2, ~600 nm across)
HOLE_GUARD_NM = 60.0               # no particle is accepted within this distance of the hole
ROD_ELONG_RAW = 2.0                # raw footprint elongation separating needles from compact grains
CUBE_SPHERE_FACTOR = 1.05          # d_vol / d_area: 1.00 (sphere) .. 1.10 (cube face-on), mid value
TILT_PROBE_DEG = 7.0               # +- tilt for the parallax orientation probe
PROBE_MIN_PX = 12.0                # smallest parallax (px) that gives the direction to better than ~1 deg
PROBE_MAX_ANGLE_DEG = 2.5          # the two parallax vectors must be anti-parallel within this
PROBE_COARSE_DEG = 25.0            # probe direction vs the coarse stage axes
REG_Z_OK = 8.0                     # registration peak z-score accepted (noise peaks are ~5-6)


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


def _unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.hypot(v[0], v[1])), 1e-12)


def _angle_deg(u, v):
    c = float(np.clip(_unit(u) @ _unit(v), -1.0, 1.0))
    return math.degrees(math.acos(c))


def _tilt_probe(m, st, ref, a0):
    """Parallax of the specimen for tilts a0 +- alpha, registered against the untilted reference (prepared frame).

    Returns (v, info): v = parallax in image px per unit (sin a - sin a0), averaged over the two tilts, or None."""
    alpha = math.radians(TILT_PROBE_DEG)
    vecs, info = [], {"tilt_deg": TILT_PROBE_DEG}
    for name, sgn in (("plus", 1.0), ("minus", -1.0)):
        st.absolute_move(StagePosition(a=float(a0 + sgn * alpha)))
        a_read = float(st.position.a)
        d, _p = _acq(m, N_PX, EXPOSURE_S)
        r = _register(ref, _prep(_flat(d), 1.5), (0.0, 0.0), 300)
        ds = math.sin(a_read) - math.sin(a0)
        if r is None or abs(ds) < 1e-4:
            info[name] = "registration failed"
            vecs.append(None)
            continue
        vecs.append((np.array([r[0], r[1]]) / ds, r[2], math.hypot(r[0], r[1])))
        info[name] = {"shift_px": [r[0], r[1]], "z": r[2], "tilt_read_deg": math.degrees(a_read - a0)}
    st.absolute_move(StagePosition(a=float(a0)))
    if vecs[0] is None or vecs[1] is None:
        info["verdict"] = "a tilt image could not be registered"
        return None, info
    (v1, z1, n1), (v2, z2, n2) = vecs
    ang = _angle_deg(v1, v2)
    ratio = float(np.hypot(*v1) / max(np.hypot(*v2), 1e-9))
    info.update({"vector_angle_between_deg": ang, "length_ratio": ratio})
    if min(n1, n2) < PROBE_MIN_PX:
        info["verdict"] = "parallax too small (%.1f px)" % min(n1, n2)
        return None, info
    if min(z1, z2) < 8.0 or ang > PROBE_MAX_ANGLE_DEG or not (0.8 <= ratio <= 1.25):
        info["verdict"] = "the two tilt shifts are not consistent"
        return None, info
    v = 0.5 * (v1 * (np.hypot(*v1)) + v2 * (np.hypot(*v2))) / (0.5 * (np.hypot(*v1) + np.hypot(*v2)))
    info["verdict"] = "ok"
    return v, info


def _orient_from_probe(v, a_x, a_y):
    """Orthogonal axes (columns = image directions of specimen +x, +y) from the parallax direction v and the coarse axes."""
    vh = _unit(v)
    cx, cy = float(vh @ _unit(a_x)), float(vh @ _unit(a_y))
    if abs(cy) >= abs(cx):
        axis, sep = "y", math.degrees(math.acos(min(1.0, abs(cy))))
        e_y = math.copysign(1.0, cy) * vh
        perp = np.array([-e_y[1], e_y[0]])
        e_x = math.copysign(1.0, float(perp @ a_x)) * perp
    else:
        axis, sep = "x", math.degrees(math.acos(min(1.0, abs(cx))))
        e_x = math.copysign(1.0, cx) * vh
        perp = np.array([-e_x[1], e_x[0]])
        e_y = math.copysign(1.0, float(perp @ a_y)) * perp
    return np.stack([e_x, e_y], axis=1), axis, sep


def _hole_zone(rel, px_nm):
    """Featureless hole of the carbon film (low texture over a large area) and a guard ring around it.

    Returns (hole mask, guard zone mask incl. the hole)."""
    hp = rel - ndi.gaussian_filter(rel, HP_SIGMA_NM / px_nm)
    e = np.sqrt(ndi.gaussian_filter(hp ** 2, HOLE_SMOOTH_NM / px_nm))
    floor = float(np.percentile(e, 1))                 # shot-noise floor of the texture map (nothing but noise there)
    smooth = ndi.binary_opening(e < HOLE_FRACTION * floor, iterations=2)
    lab, n = ndi.label(smooth)
    hole = np.zeros(rel.shape, bool)
    if n:
        sizes = ndi.sum(smooth, lab, index=np.arange(1, n + 1))
        for j, sz in enumerate(sizes, start=1):
            if sz * px_nm * px_nm >= HOLE_MIN_AREA_NM2:
                hole |= lab == j
    zone = hole
    if hole.any():
        zone = ndi.distance_transform_edt(~hole) <= HOLE_GUARD_NM / px_nm
    return hole, zone


def _detect(rel, px_nm, split):
    """Outlined (Fresnel-fringe) particles -> list of blobs with pixel centroid and sizes in nm.

    The fringe signal is the high-passed frame; its local RMS is high along particle edges and at the film-grain level
    elsewhere.  The level is taken from the frame itself (median + K MAD of the RMS map)."""
    h, w = rel.shape
    s_hp, s_en = HP_SIGMA_NM / px_nm, ENERGY_SIGMA_NM / px_nm
    hp = rel - ndi.gaussian_filter(rel, s_hp)
    rms = np.sqrt(ndi.gaussian_filter(hp ** 2, s_en))
    hole, zone = _hole_zone(rel, px_nm)
    film = rms.ravel()      # whole-frame statistics (film-only statistics lowered the level and let in grain: tested worse)
    med = float(np.median(film))
    sg = 1.4826 * float(np.median(np.abs(film - med)))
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
    shrink = SHRINK_SIGMAS * s_en                # blur of the energy window that still widens the half-peak footprint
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
        elong_raw = major / minor
        if elong_raw >= ROD_ELONG_RAW:           # elongated: a rectangle of length L has a moment ellipse of 1.155 L
            l_raw = major / 1.155
            w_raw = rp.area / max(l_raw, 1e-3)
        else:                                    # round: the moment ellipse axes are the diameters
            l_raw, w_raw = major, minor
        length = max(l_raw - 2.0 * shrink, 0.5) * px_nm
        width = max(w_raw - 2.0 * shrink, 0.5) * px_nm
        out.append({"x": cx, "y": cy, "d_area_nm": d_area, "len_nm": length, "width_nm": width,
                    "elong": length / max(width, 1.0), "elong_raw": float(elong_raw),
                    "edge": float(min(minr, minc, h - maxr, w - maxc)),
                    "strength": float((pk - med) / max(sg, 1e-12)), "solidity": float(rp.solidity),
                    "area_px": float(rp.area),
                    "in_zone": bool(zone[min(max(int(round(cy)), 0), h - 1), min(max(int(round(cx)), 0), w - 1)])})
    return out, float(hole.mean())


def _wanted(b, size, aspect, px_nm):
    lo, hi = float(size[0]), float(size[1])
    a_lo, a_hi = float(aspect[0]), float(aspect[1])
    L, d = b["len_nm"], max(b["width_nm"], 1.0)
    rod_shape = b["elong_raw"] >= ROD_ELONG_RAW
    if a_lo >= 2.0:                                         # needle request: rods only
        if not rod_shape:
            return False
        # the width of a rod a few pixels wide is uncertain by about one pixel: accept if the aspect interval overlaps
        ar_min = L / (d + px_nm)
        ar_max = L / max(d - px_nm, 0.5 * px_nm)
        if ar_max < a_lo or ar_min > a_hi:
            return False
        eqd = (1.5 * d * d * L) ** (1.0 / 3.0)              # volume-equivalent diameter of a cylinder
        return lo <= eqd <= hi
    if rod_shape:                                           # compact particles wanted: needles are not
        return False
    eqd = CUBE_SPHERE_FACTOR * b["d_area_nm"]
    return lo <= eqd <= hi and a_lo <= 1.0 <= a_hi


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), debug=False, **params):
    m = microscope
    st = m.specimen.stage
    notes = []
    p0 = st.position
    sx0, sy0 = float(p0.x) * 1e9, float(p0.y) * 1e9
    a_start = float(p0.a)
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
        failed = []

        # orientation probe first, at the start position, against the untilted start frame
        probe_v, probe_info = None, {"verdict": "not run"}
        try:
            probe_v, probe_info = _tilt_probe(m, st, reg[0], a_start)
            n_img += 2
        except Exception as ex_probe:
            probe_info = {"verdict": "probe error %r" % (ex_probe,)}
            try:
                st.absolute_move(StagePosition(a=float(a_start)))
            except Exception:
                pass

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
            """Register tile k: windowed around the aim first, then full-range against every placed tile."""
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
            if best is None or best[2] < REG_Z_OK:
                for jj in list(shifts.keys()):               # no prior: the stage error may exceed the search window
                    r = _xcorr(reg[jj], reg[k], maxlag=None, min_overlap=0.2)
                    if r is not None and (best is None or r[2] > best[2]):
                        best = (shifts[jj][0] + r[0], shifts[jj][1] + r[1], r[2])
                        notes.append("tile %d: full-range search against tile %d, z=%.1f" % (k, jj, r[2]))
            if best is None or best[2] < REG_Z_OK:
                notes.append("tile %d could not be registered (z=%.1f): not used" % (k, best[2] if best else 0.0))
                failed.append(k)
                rels.pop(k, None)
                reg.pop(k, None)
                return False
            shifts[k] = (best[0], best[1])
            qual[k] = best[2]
            return True

        # coarse axes: stage +x and +y moves of half a field, registered over the whole overlap (no prior guess)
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
        rot = u @ vt                                                 # orthonormal image(px) -> stage(nm) map (coarse)
        scale_stage = float(np.sqrt(abs(np.linalg.det(B)))) / px     # stage nm moved per image nm (1 = perfect)
        coarse_angle = math.degrees(math.atan2(float(rot[1, 0]), float(rot[0, 0])))
        orient_src, orient_info = "stage_moves_fit", {}
        a_x_coarse, a_y_coarse = A[:, 0].copy(), A[:, 1].copy()
        if probe_v is not None:
            try:
                E, axis, sep = _orient_from_probe(probe_v, a_x_coarse, a_y_coarse)
                orient_info = {"probe_axis": axis, "probe_vs_coarse_deg": sep}
                if sep <= PROBE_COARSE_DEG:
                    rot = E.T                                        # specimen nm = E^T @ image nm
                    orient_src = "tilt_parallax"
                else:
                    notes.append("tilt-parallax direction disagrees with the stage axes by %.0f deg: not used" % sep)
            except Exception as ex_or:
                notes.append("orientation from the probe failed: %r" % (ex_or,))
        # grid of the remaining tiles aimed in image space with the measured map; registration decides the final place
        stage_xy = {1: (step, 0.0), 2: (0.0, step)}
        nxt = 3
        grid = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) not in ((0, 0),)]
        for (i, j) in sorted(grid, key=lambda q: (abs(q[0]) + abs(q[1]), q)):
            tgt = np.array([i * 0.5 * N_PX, j * 0.5 * N_PX])                    # target shift of the tile in px
            if any(math.hypot(shifts[q][0] - tgt[0], shifts[q][1] - tgt[1]) < 0.25 * N_PX for q in (1, 2)):
                continue
            stage = B @ tgt
            move(float(stage[0]), float(stage[1]))
            stage_xy[nxt] = (float(stage[0]), float(stage[1]))
            grab(nxt)
            place(nxt, (float(tgt[0]), float(tgt[1])), 90)
            nxt += 1
        # coverage of the +-3 um square (in image nm, tile-0 frame) by the registered tiles; fill the largest hole
        cov_frac = 0.0
        for _extra in range(4):
            cell = 150.0
            g = np.arange(-HALF_REGION_NM + cell / 2, HALF_REGION_NM, cell)
            cov = np.zeros((len(g), len(g)), bool)
            gx, gy = np.meshgrid(g, g)
            pts_stage = np.stack([gx.ravel(), gy.ravel()])
            pts_img = (np.linalg.inv(rot) @ pts_stage) / px + cen                     # px in the tile-0 frame
            for k2, (tx, ty) in shifts.items():
                inside = ((pts_img[0] - tx) > EDGE_MARGIN_PX) & ((pts_img[0] - tx) < N_PX - EDGE_MARGIN_PX) & \
                         ((pts_img[1] - ty) > EDGE_MARGIN_PX) & ((pts_img[1] - ty) < N_PX - EDGE_MARGIN_PX)
                cov |= inside.reshape(cov.shape)
            cov_frac = float(cov.mean())
            if cov.mean() > 0.985:
                break
            lab_h, nh = ndi.label(~cov)
            sizes = ndi.sum(~cov, lab_h, index=np.arange(1, nh + 1))
            big = int(np.argmax(sizes)) + 1
            hy, hx = ndi.center_of_mass(lab_h == big)
            tgt_stage = np.array([g[int(round(hx))], g[int(round(hy))]])
            tgt = (np.linalg.inv(rot) @ tgt_stage) / px                          # px, tile-0 frame centre
            stage = B @ tgt
            move(float(stage[0]), float(stage[1]))
            stage_xy[nxt] = (float(stage[0]), float(stage[1]))
            grab(nxt)
            ok_tile = place(nxt, (float(tgt[0]), float(tgt[1])), 90)
            nxt += 1
            notes.append("added tile %d over a coverage hole (%s)" % (nxt - 1, "registered" if ok_tile else "failed"))
        # refit the stage -> image map on ALL registered moves (used for the orientation only when the tilt probe failed)
        ks = [k for k in stage_xy if k in shifts and qual.get(k, 0.0) >= REG_Z_OK]
        axes_fit = {"n_moves_used": len(ks), "angle_change_deg": 0.0}
        if len(ks) >= 4 and orient_src != "tilt_parallax":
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
        counts = {"blobs": 0, "edge_ok": 0, "outside_hole_zone": 0, "wanted": 0}
        hole_frac = {}
        dbg = []
        for k, rel in rels.items():
            blobs, hf = _detect(rel, px, round_like)
            hole_frac[str(k)] = hf
            tx, ty = shifts[k]
            for b in blobs:
                counts["blobs"] += 1
                edge_ok = b["edge"] >= EDGE_MARGIN_PX
                want = _wanted(b, size_nm, aspect, px)
                vx, vy = (b["x"] + tx - cen) * px, (b["y"] + ty - cen) * px      # nm in the start frame (image axes)
                sx, sy = rot @ np.array([vx, vy])
                if debug:
                    dbg.append({"x": sx0 + float(sx), "y": sy0 + float(sy), "tile": k, "edge_ok": edge_ok,
                                "wanted": bool(want), "in_zone": b["in_zone"], "d_area": b["d_area_nm"],
                                "len": b["len_nm"], "width": b["width_nm"], "elong_raw": b["elong_raw"],
                                "strength": b["strength"], "solidity": b["solidity"], "area_px": b["area_px"]})
                if not edge_ok:
                    continue
                counts["edge_ok"] += 1
                if b["in_zone"]:
                    continue
                counts["outside_hole_zone"] += 1
                if not want:
                    continue
                counts["wanted"] += 1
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
        counts["after_dedupe_in_region"] = len(acc)
        final_angle = math.degrees(math.atan2(float(rot[1, 0]), float(rot[0, 0])))
        result = {"positions_nm": [[a["x"], a["y"]] for a in acc], "success": True, "n_found": len(acc),
                  "n_images": n_img, "pixel_nm": px, "fov_nm": fov, "intensity_start": i0, "intensity_used": i1,
                  "beam_flat": flat, "defocus_shift_nm": DEFOCUS_SHIFT_NM, "exposure_s": EXPOSURE_S,
                  "n_found_before_dedupe": len(found), "counts": counts, "stage_to_image_px_per_nm": A.tolist(),
                  "image_to_stage_rotation": rot.tolist(), "stage_scale_vs_image": scale_stage,
                  "orientation_source": orient_src, "orientation_angle_deg": final_angle,
                  "coarse_stage_angle_deg": coarse_angle, "orientation_det": float(np.linalg.det(rot)),
                  "orientation_info": orient_info, "tilt_probe": probe_info,
                  "specimen_height_above_tilt_axis_nm": (float(np.hypot(*probe_v)) * px if probe_v is not None else None),
                  "tile_registration_z": {str(k): v for k, v in qual.items() if k in shifts},
                  "tiles_not_registered": failed, "hole_fraction_per_tile": hole_frac,
                  "tile_shifts_px": {str(k): v for k, v in shifts.items()}, "coverage_fraction": cov_frac,
                  "axes_refit": axes_fit,
                  "notes": notes,
                  "restored": "intensity, defocus, stage x/y and tilt; magnification, beam shift/tilt untouched"}
        if debug:
            result["debug_blobs"] = dbg
    except Exception as ex:                                  # leave the instrument in a safe state and say what happened
        result["error"] = repr(ex)
        result["notes"] = notes
    finally:
        try:
            st.absolute_move(StagePosition(x=sx0 * 1e-9, y=sy0 * 1e-9, a=a_start))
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
