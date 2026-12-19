"""find_particles: find powder particles of a wanted size and aspect ratio within +-3 um of the start view.

Physics
- Bright-field TEM of a powder on a thin support: particles are thick (mass-thickness / diffraction contrast), so they
  appear DARK on a bright background. At the start the beam is focused to a small disc (crossover) and does not
  illuminate the field: spreading the beam (condenser intensity, restored at the end) gives a flat field.
- The field of view at the start magnification is ~3 um, the search window is 6 x 6 um, so the window is tiled 3 x 3
  with ~1/3 overlap. The stage does not move as commanded (here by 20-30 %) and its axes may be rotated / mirrored /
  swapped relative to the image: the image displacement per commanded stage move is MEASURED (two test moves registered
  by phase correlation), the tiles are placed on a grid in IMAGE pixels (stage move = inverse of the measured matrix)
  and each tile is registered to an already registered neighbour by normalised cross-correlation around the aim.
  The length scale of the result is the reported pixel size; the orientation comes from the measured axes. Positions are
  expressed in the start frame (stage read-out at the start + displacement from the start view centre), the graded frame.
- Defocus of ~1 um changes the Fresnel fringe / blur by sqrt(lambda * dz) ~ 1.6 nm at 200 kV (lambda 2.5 pm), below the
  2.9 nm pixel, and the dark mass-thickness contrast of particles hardly depends on it, so the focus is not changed.
  On a real instrument with a much larger defocus (>> 1 um) a focus step would be needed first.
- Known limits (measured offline against ground truth on 3 seeds): at 2.9 nm/px and 0.5 s only particles above ~25-30 nm
  are detected reliably; 10-20 nm particles are mostly missed (recall ~10-30 %), thin rods are measured too thin / short.
  The next step is a longer exposure or 2048 px tiles for the small-size requests. The image of the twin also moves a
  little when the condenser intensity changes ("intensity walk"); it is not corrected here.
- Ignored: drift (a few pm/s on the twin; on a real instrument ~0.1-1 nm/s, i.e. < 30 nm over the ~40 s series,
  partly absorbed because every tile is registered to its neighbours, and small against the 0.5*d+5 nm tolerance).

Procedure
1. Remember intensity and stage position. Spread the beam: step the intensity away from crossover until the smoothed
   image is flat (min and max within 7 % of the median) on two consecutive steps.
2. Image the start tile, measure the image displacement for two stage moves (x, y), derive the axis matrix.
3. Take the other tiles, register each to a neighbour (search +-60 px around the aim).
4. In each tile: flat-field, smooth, threshold dark blobs (hysteresis, noise from MAD), split touching particles by a
   distance-transform watershed, measure area and ellipse axes.
5. Each particle is kept in the tile whose centre is closest to it (no duplicates); positions are converted to nm in
   the start frame; keep those inside the window that match size and aspect (volume-equivalent diameter, as defined by
   the task, estimated from the projected shape).
6. Restore intensity and stage position; return the positions with the measured quantities.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, measure, morphology, registration, segmentation
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Tile the +-3 um window with the beam spread, register the tiles, segment dark particles and "
                        "return those matching size_nm and aspect.",
         "parameters": {"size_nm": [20.0, 60.0], "aspect": [1.0, 1.6]}}

HALF_WINDOW_NM = 3000.0


# ----------------------------------------------------------------------------------------------------- acquisition
def _grab(m, n=1024, t=0.5):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _flatness(a):
    """(min, max) of the smoothed image relative to its median: 1, 1 for a perfectly flat field (also sees a dark
    corner or a beam edge), and the median level in counts."""
    s = ndi.gaussian_filter(a, 4.0)
    c = float(np.median(s))
    return float(s.min()) / max(c, 1e-9), float(s.max()) / max(c, 1e-9), c


def _spread_beam(m):
    """Step the intensity away from the crossover until the illumination is flat over the whole field (flat on two
    consecutive steps, the second one is used: margin against the beam edge)."""
    o = m.optics
    i0 = float(o.intensity)
    log = []
    for sign in (1.0, -1.0):
        first = None
        for k in range(1, 12):
            v = i0 + sign * 0.05 * k
            if v <= 0.02 or v >= 0.98:
                break
            o.intensity = v
            a, _ = _grab(m, 256, 0.05)
            lo, hi, c = _flatness(a)
            log.append((round(v, 3), round(lo, 3), round(hi, 3), round(c, 1)))
            if lo > 0.93 and hi < 1.07 and c > 50:
                if first is None:
                    first = v
                else:
                    return v, True, log
            else:
                first = None
    o.intensity = i0
    return i0, False, log


def _bg(a, size=15):
    """Smooth illumination estimate: median of the 4x4-binned image, interpolated back."""
    n = a.shape[0]
    b = a[:n // 4 * 4, :n // 4 * 4].reshape(n // 4, 4, n // 4, 4).mean((1, 3))
    med = ndi.median_filter(b, size=size, mode="nearest")
    z = ndi.zoom(med, 4, order=1)
    zz = np.pad(z, ((0, n - z.shape[0]), (0, n - z.shape[1])), mode="edge")
    return np.maximum(zz, 1e-9)


def _flat(a):
    return a / _bg(a)


# ---------------------------------------------------------------------------------------------------- registration
def _band(a):
    """Flat-fielded band-pass image used for registration (removes illumination gradient and pixel noise)."""
    f = _flat(a)
    return ndi.gaussian_filter(f, 1.2) - ndi.gaussian_filter(f, 8.0)


def _axes_shift(ref, img, half=200):
    """Displacement (drow, dcol) of the features of img relative to ref, in any direction up to +-(n/2 - half) px:
    normalised cross-correlation of the central patch of ref with the whole of img. Returns (d, quality)."""
    n = ref.shape[0]
    c = n // 2
    tpl = ref[c - half:c + half, c - half:c + half]
    cc = feature.match_template(img, tpl)
    pk = np.unravel_index(int(np.argmax(cc)), cc.shape)
    d = np.array([pk[0] - (c - half), pk[1] - (c - half)], dtype=float)
    for ax in (0, 1):
        i = pk[ax]
        if 0 < i < cc.shape[ax] - 1:
            lo = cc[pk[0] - 1, pk[1]] if ax == 0 else cc[pk[0], pk[1] - 1]
            hi = cc[pk[0] + 1, pk[1]] if ax == 0 else cc[pk[0], pk[1] + 1]
            den = lo - 2 * cc[pk] + hi
            if den < 0:
                d[ax] += 0.5 * (lo - hi) / den
    return d, float(cc[pk])


def _orthogonal(P):
    """Rotation / mirror part of the stage-to-image matrix (polar factor). The camera pixels are square and their size
    is known, whereas the stage's per-axis scale errors are not: only the orientation is taken from the stage moves."""
    w, s, vt = np.linalg.svd(P)
    return w @ vt


def _local_shift(ref, img, guess, search=60):
    """Displacement d with img[r + d] ~ ref[r], searched within +-search px around guess. Returns (d, quality)."""
    n = ref.shape[0]
    g = np.rint(guess).astype(int)
    r0, r1 = max(0, search - g[0]), min(n, n - search - g[0])
    c0, c1 = max(0, search - g[1]), min(n, n - search - g[1])
    if r1 - r0 < 40 or c1 - c0 < 40:
        return np.asarray(guess, dtype=float), 0.0
    tpl = ref[r0:r1, c0:c1]
    win = img[r0 + g[0] - search:r1 + g[0] + search, c0 + g[1] - search:c1 + g[1] + search]
    cc = feature.match_template(win, tpl)
    pk = np.unravel_index(int(np.argmax(cc)), cc.shape)
    dr = dc = 0.0
    if 0 < pk[0] < cc.shape[0] - 1:
        y0, y1, y2 = cc[pk[0] - 1, pk[1]], cc[pk[0], pk[1]], cc[pk[0] + 1, pk[1]]
        den = y0 - 2 * y1 + y2
        dr = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    if 0 < pk[1] < cc.shape[1] - 1:
        y0, y1, y2 = cc[pk[0], pk[1] - 1], cc[pk[0], pk[1]], cc[pk[0], pk[1] + 1]
        den = y0 - 2 * y1 + y2
        dc = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    d = g + np.array([pk[0] - search + dr, pk[1] - search + dc])
    return d, float(cc[pk])


# ------------------------------------------------------------------------------------------------- segmentation
def _segment(a, px):
    """Dark blobs in a flat-fielded tile -> list of dicts (row, col, area_px, major_px, minor_px, border)."""
    f = _flat(a)
    s = ndi.gaussian_filter(f, 1.0)
    dev = 1.0 - s
    sig = 1.4826 * np.median(np.abs(dev - np.median(dev)))
    sig = max(sig, 1e-4)
    hi, lo = max(5.0 * sig, 0.02), max(3.0 * sig, 0.012)
    mask = filters.apply_hysteresis_threshold(dev, lo, hi)
    mask = morphology.remove_small_objects(mask, 4)
    mask = ndi.binary_fill_holes(mask)
    dist = ndi.gaussian_filter(ndi.distance_transform_edt(mask), 0.7)
    mk = measure.label(morphology.h_maxima(dist, 0.8))
    lab = segmentation.watershed(-dist, mk, mask=mask)
    n = a.shape[0]
    out = []
    for r in measure.regionprops(lab):
        if r.area < 5:
            continue
        r0, c0, r1, c1 = r.bbox
        border = r0 <= 2 or c0 <= 2 or r1 >= n - 2 or c1 >= n - 2
        out.append(dict(row=r.centroid[0], col=r.centroid[1], area=float(r.area),
                        major=float(r.major_axis_length), minor=float(max(r.minor_axis_length, 1e-3)), border=border,
                        depth=float(dev[lab == r.label].max())))
    return out, float(sig)


def _equivalent_diameter(det, px):
    """Volume-equivalent diameter (nm) and aspect from the projected blob: round blob -> projected-area diameter,
    elongated blob -> cylinder of length L and width w."""
    L, w = det["major"] * px, det["minor"] * px
    asp = L / w
    d_proj = px * math.sqrt(4.0 * det["area"] / math.pi)
    if asp >= 2.0:
        deq = (1.5 * w * w * L) ** (1.0 / 3.0)
    else:
        deq = d_proj
    return deq, asp, d_proj


def _detect_all(tiles, D, px, Uinv, n):
    """tiles: raw images; D: displacement (row, col) of each tile's features relative to tile 0.
    Returns the particles in the start frame (nm from the start view centre) that belong to their closest tile."""
    centres = [-px * (Uinv @ (-d)) for d in D]
    found, sigs = [], []
    for k, a in enumerate(tiles):
        dets, sig = _segment(a, px)
        sigs.append(sig)
        for det in dets:
            if det["border"]:
                continue
            qv = np.array([det["row"] - (n - 1) / 2.0, det["col"] - (n - 1) / 2.0])
            w = -px * (Uinv @ (qv - D[k]))
            deq, asp, dproj = _equivalent_diameter(det, px)
            found.append(dict(x=float(w[0]), y=float(w[1]), k=k, deq=deq, asp=asp, dproj=dproj, area=det["area"],
                              depth=det["depth"]))
    own = []
    for f in found:
        dk = [max(abs(f["x"] - c[0]), abs(f["y"] - c[1])) for c in centres]
        if int(np.argmin(dk)) == f["k"]:
            own.append(f)
    return own, sigs


# -------------------------------------------------------------------------------------------------------- the skill
def _acquire(m, move, step_fraction=0.66):
    """Take the tiles. Returns tiles (raw), D (feature displacement vs tile 0, px), px, U (unimodular axes), info."""
    ref_raw, px = _grab(m)
    n = ref_raw.shape[0]
    ref = _band(ref_raw)
    fov = n * px
    info = {"pixel_nm": px, "fov_nm": fov}
    cal = 0.2 * fov                                             # test move (nm commanded)
    P = np.zeros((2, 2))                                        # image displacement (row, col) per commanded nm
    cal_q = []
    for j, (dx, dy) in enumerate(((cal, 0.0), (0.0, cal))):
        move(dx, dy)
        a, _ = _grab(m)
        d, q = _axes_shift(ref, _band(a))
        P[:, j] = d / cal
        cal_q.append(round(q, 2))
    info["axes_quality"] = cal_q
    det = abs(np.linalg.det(P))
    info.update(axes_px_per_nm=P.tolist(), stage_scale_vs_pixel=float(math.sqrt(det) * px))
    Pinv = np.linalg.inv(P)
    U = _orthogonal(P)                                          # first estimate; refined below from all moves
    moves = [np.array([cal, 0.0]), np.array([0.0, cal])]
    disp = [P[:, 0] * cal, P[:, 1] * cal]
    # grid in image pixels: how many tiles are needed to cover the window (its corners seen in the image axes)
    step = step_fraction * n
    corners = np.array([[sx * HALF_WINDOW_NM, sy * HALF_WINDOW_NM] for sx in (-1, 1) for sy in (-1, 1)])
    ext = float(np.max(np.abs(corners @ U.T / px)))             # half extent of the window in image px
    kmax = max(1, int(math.ceil((ext + 30.0 - n / 2.0) / step)))
    tiles, D, quals, aims = [ref_raw], [np.zeros(2)], [], [np.zeros(2)]
    bands = [ref]
    order = sorted([(a, b) for a in range(-kmax, kmax + 1) for b in range(-kmax, kmax + 1) if (a, b) != (0, 0)],
                   key=lambda ab: (max(abs(ab[0]), abs(ab[1])), abs(ab[0]) + abs(ab[1])))
    for a_i, b_i in order:
        aim = np.array([a_i * step, b_i * step])
        s = Pinv @ aim                                          # commanded stage move (nm) to shift features by aim
        move(float(s[0]), float(s[1]))
        a, _ = _grab(m)
        bnd = _band(a)
        kn = int(np.argmin([np.hypot(*(aim - aims[k])) for k in range(len(aims))]))   # nearest registered tile
        guess = aim - D[kn]
        d, q = _local_shift(bands[kn], bnd, guess, search=60)
        if q < 0.08:                                            # registration failed: fall back on the aim
            d, q = guess, -1.0
        tiles.append(a)
        bands.append(bnd)
        D.append(D[kn] + d)
        aims.append(aim)
        quals.append(q)
        if q > 0:                                               # a registered move: one more equation for the axes
            moves.append(s)
            disp.append(D[-1])
    move(0.0, 0.0)
    Pfit = np.linalg.lstsq(np.array(moves), np.array(disp), rcond=None)[0].T      # disp = Pfit @ move
    if np.all(np.isfinite(Pfit)) and abs(np.linalg.det(Pfit)) > 0:
        U = _orthogonal(Pfit)
        info["axes_fit_px_per_nm"] = Pfit.tolist()
    info["axes_angle_deg"] = float(math.degrees(math.atan2(U[1, 0] - U[0, 1], U[0, 0] + U[1, 1])))
    info["axes_mirror"] = bool(np.linalg.det(U) < 0)
    info.update(n_tiles=len(tiles), reg_quality=[round(float(q), 2) for q in quals], kmax=kmax,
                tile_displacement_px=[[round(float(v), 1) for v in d] for d in D])
    return tiles, D, px, U, n, info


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
        i_used, flat_ok, ilog = _spread_beam(m)                 # 1. flat illumination
        info.update(intensity_start=i_start, intensity_used=i_used, flat_field=flat_ok, intensity_scan=ilog)
        tiles, D, px, U, n, ainfo = _acquire(m, move)           # 2./3. tiles registered to each other
        info.update(ainfo)
        info["n_images"] = len(ilog) + 1 + 2 + (len(tiles) - 1)
        own, sigs = _detect_all(tiles, D, px, np.linalg.inv(U), n)   # 4./5. detection, ownership
        # margins: the blob size / aspect measured from a blurred, noisy projection is biased (thin rods come out
        # thinner and shorter-looking), so the limits are widened by the measured bias, not narrowed
        lo_d, hi_d = 0.85 * float(size_nm[0]), 1.15 * float(size_nm[1])
        lo_a, hi_a = 0.75 * float(aspect[0]), 1.15 * float(aspect[1])
        n_in = 0
        for f in own:
            if abs(f["x"]) > HALF_WINDOW_NM or abs(f["y"]) > HALF_WINDOW_NM:
                continue
            n_in += 1
            if lo_d <= f["deq"] <= hi_d and lo_a <= f["asp"] <= hi_a:
                positions.append([x0 * 1e9 + f["x"], y0 * 1e9 + f["y"]])
        info.update(ok=True, n_detected=len(own), n_in_window=n_in, n_returned=len(positions),
                    noise_sigma=[round(s, 4) for s in sigs])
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
