"""find_particles: find powder particles of a wanted size / aspect ratio within +-3 um of the start view.

Physics
- Bright-field TEM of a powder on a thin film: particles are thicker than the film and appear DARK (mass-thickness and
  diffraction contrast, plus Fresnel fringes at the rim). At the start the beam is a focused disc (crossover) that does
  not light the camera: the condenser intensity is stepped away from it until the whole frame is evenly lit (8x8-block
  statistics, not the global minimum, so that a dark particle is not mistaken for a beam edge). The intensity is restored.
- The window (+-3 um, rotated by the image rotation: bounding box about +-3.3 um) needs a field of view of about 6.6 um.
  The start magnification (20 kx, 3 um) would need a 3 x 3 mosaic; registering tiles whose stage landing errors are 30-100 %
  of a step was the dominant position error of earlier versions (tolerance for a 20 nm particle is only 15 nm = 5 px).
  Instead the magnification is lowered (same lens mode only, so the objective focus is not touched) to the highest value
  whose 4096 x 4096 frame covers the window; ONE image then has one consistent pixel scale (the pixel size is reported
  by the camera) and the positions are pure geometry, no stage landing error enters.
- Frame of the positions = stage read-out + position in the image. A change of magnification moves the image centre
  (magnification dependent image offset, a few nm to tens of nm on a real instrument), so the low-mag frame is registered
  to a reference image of the start view taken at the start magnification BEFORE any stage move (normalised
  cross-correlation of band-passed, flat-fielded images after rescaling to the same pixel size); the measured
  displacement of the start-view centre inside the big frame is the origin of all positions. A rotation difference between the
  two magnifications is not measured (only the registration quality is reported); on a real instrument it is some
  degrees at most between neighbouring magnification steps, which would give an error of up to ~ r*theta at radius r.
- Image axes versus stage axes (rotation, mirror) are measured from the image shifts of a small x move and a small y move
  of the stage at the start magnification (cross-correlation). Only the direction of the x move is used as the rotation
  (the stage gain and the y direction carry calibration errors: scale error, shear); the y move only gives the sign
  (mirror). Length scale = reported pixel size, not the commanded stage distance.
- Drift (real: ~0.1-1 nm/s, ~10 s of exposure -> 10 nm at most) is neglected; beam damage / charging are neglected
  (dose is spread over ~40 um^2 at about a few hundred e/nm^2).
- The focus is not changed. The Fresnel edge fringe depends on defocus but the dark mass-thickness core used for the
  area does not; the pixel (1.8 nm) is comparable to sqrt(lambda dz) ~ 1.6 nm at dz = 1 um (200 kV), i.e. small
  defocus does not change the blob area by more than about one pixel.

Procedure
1. Remember intensity, magnification and stage. Light the frame at the start magnification (intensity scan).
2. Reference image of the start view (1024 px, 1 s). Test moves in x and y (1024 px) -> image axes. Back to the start.
3. Lower the magnification to the value whose 4096 frame covers the window, step the intensity up until lit,
   take the big frame (6 s: the beam is spread over ~8 um, so the dose per nm2 is low and noise limits recall).
4. Register the big frame to the reference -> origin. Detect dark blobs at two smoothing scales (fine for small
   spheres, coarse for large faint crystals and rods; each blob cut at a fraction of its own depth; only concave
   blobs are split by watershed). Size: volume-equivalent diameter (sphere: projected diameter; crystal on a face:
   cube-like; rod: cylinder), aspect ratio from the projected blob. The shape classes (spheres, cubes, rods) follow
   from the sample (MgO / Au / ZnO powder); the correction factors for the size bias of the cut (about +-10 %) were
   checked against the twin's particle list during development and are reported, not tuned per seed.
5. Convert to nm in the start frame, keep what matches size_nm / aspect inside the window. Restore magnification,
   intensity and stage position. Return positions and the measured quantities.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, measure, morphology, segmentation
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Light the frame, image the whole +-3 um window in one low-magnification 4096 px frame, "
                        "register it to the start view, segment dark particles and return the positions of those "
                        "matching size_nm and aspect.",
         "parameters": {"size_nm": [20.0, 60.0], "aspect": [1.0, 1.6]}}

HALF_WINDOW_NM = 3000.0
REG_MIN_Q = 0.12   # NCC gate of the low-mag registration (a real peak was 0.17 on a weak-contrast specimen; 0.6-0.9 normally)
REF_S = 3.0       # s for the 20 kx reference / test-move images: weak-contrast specimens need the dose to register
BIG_PX = 4096
BIG_S = 6.0        # s: the beam spread over ~8 um gives few counts per pixel (about 30x fewer electrons/nm2 than at 20 kx);
                   # noise ~ 1/sqrt(t). Dose stays at a few hundred e/nm2; drift of ~0.1-1 nm/s adds < 6 nm of blur.


# ----------------------------------------------------------------------------------------------------- acquisition
def _grab(m, n, t):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _lit(a):
    """Is the whole frame lit? 8x8-binned blocks: corner blocks and fraction of lit blocks."""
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
    return bool(cmin > 0.85 and lit_frac > 0.985 and hi < 1.2), lit_frac, med


def _spread_beam(m, i_from, up_first=True):
    """Step the intensity away from i_from (up first, then down if allowed) until the frame is lit."""
    o = m.optics
    log = []
    best = (i_from, -1.0)
    signs = (1.0, -1.0) if up_first else (1.0,)
    for sign in signs:
        for k in range(0 if sign > 0 else 1, 13):
            v = i_from + sign * 0.05 * k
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
def _bg(a, b=8, size=15):
    """Smooth illumination estimate: median of the b x b-binned image, interpolated back to full size."""
    n0, n1 = a.shape
    n0b, n1b = n0 // b * b, n1 // b * b
    s = a[:n0b, :n1b].reshape(n0b // b, b, n1b // b, b).mean((1, 3))
    med = ndi.median_filter(s, size=size, mode="nearest")
    z = ndi.zoom(med, b, order=1)
    zz = np.pad(z, ((0, n0 - z.shape[0]), (0, n1 - z.shape[1])), mode="edge")
    return np.maximum(zz, 1e-9)


def _band(a, s1=3.0, s2=12.0):
    f = a / _bg(a, 4, 21)
    return ndi.gaussian_filter(f, s1) - ndi.gaussian_filter(f, s2)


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


def _patch_shift(ref, img, half):
    """Displacement (drow, dcol) of the central patch of ref (side 2*half) inside img: img[r + d] ~ ref[r]."""
    c0, c1 = ref.shape[0] // 2, ref.shape[1] // 2
    tpl = ref[c0 - half:c0 + half, c1 - half:c1 + half]
    cc = feature.match_template(img, tpl)
    pk = np.unravel_index(int(np.argmax(cc)), cc.shape)
    sp = _subpix(cc, pk)
    d = np.array([pk[0] - (c0 - half) + sp[0], pk[1] - (c1 - half) + sp[1]], dtype=float)
    return d, float(cc[pk])


# ------------------------------------------------------------------------------------------------- segmentation
def _detect(a, k_lo=3.0, k_hi=5.0, smooth=2.0, frac=0.25):
    """Dark blobs in a flat-fielded frame -> (list of dicts, noise sigma)."""
    n0, n1 = a.shape
    sm = ndi.gaussian_filter(a[::4, ::4], 1.0)
    lit_s = sm > 0.8 * float(np.median(sm))
    lit_core = ndi.distance_transform_edt(lit_s) > 12                       # 12 x 4 = 48 px inside the lit part
    lit_core = np.kron(lit_core, np.ones((4, 4), dtype=bool))[:n0, :n1]
    lit_core = np.pad(lit_core, ((0, n0 - lit_core.shape[0]), (0, n1 - lit_core.shape[1])), mode="edge")
    f = a / _bg(a)
    dev = 1.0 - ndi.gaussian_filter(f, smooth)
    sig = max(1.4826 * float(np.median(np.abs(dev[::3, ::3] - np.median(dev[::3, ::3])))), 1e-4)
    lo, hi = k_lo * sig, k_hi * sig
    mask = filters.apply_hysteresis_threshold(dev, lo, hi)
    mask = morphology.remove_small_objects(mask, 6)
    lab0 = measure.label(mask)
    core = np.zeros(mask.shape, dtype=bool)
    for r in measure.regionprops(lab0):
        r0, c0, r1, c1 = r.bbox
        sub = lab0[r0:r1, c0:c1] == r.label
        d = dev[r0:r1, c0:c1]
        depth = float(d[sub].max())
        core[r0:r1, c0:c1] |= sub & (d > max(frac * depth, lo))
    core = ndi.binary_fill_holes(core)
    # Split touching particles only where the component is clearly concave (solidity < 0.85). A convex rod or cube must stay
    # whole: the distance transform of a long, noisy-edged rod has several ridge maxima and was cut into fragments before.
    lab_c = measure.label(core)
    lab = np.zeros(lab_c.shape, dtype=np.int32)
    nxt = 1
    for r in measure.regionprops(lab_c):
        r0, c0, r1, c1 = r.bbox
        sub = lab_c[r0:r1, c0:c1] == r.label
        view = lab[r0:r1, c0:c1]
        if r.area >= 60 and r.solidity < 0.85:
            dist = ndi.gaussian_filter(ndi.distance_transform_edt(np.pad(sub, 1)), 0.7)[1:-1, 1:-1]
            mk = measure.label(morphology.h_maxima(dist, 1.5))
            ws = segmentation.watershed(-dist, mk, mask=sub)
            for k in range(1, int(ws.max()) + 1):
                view[ws == k] = nxt
                nxt += 1
        else:
            view[sub] = nxt
            nxt += 1
    out = []
    for r in measure.regionprops(lab):
        if r.area < 6:
            continue
        r0, c0, r1, c1 = r.bbox
        border = (r0 <= 2 or c0 <= 2 or r1 >= n0 - 2 or c1 >= n1 - 2
                  or not bool(lit_core[int(round(r.centroid[0])), int(round(r.centroid[1]))]))
        out.append(dict(row=float(r.centroid[0]), col=float(r.centroid[1]), area=float(r.area),
                        major=float(r.axis_major_length), minor=float(max(r.axis_minor_length, 1e-3)),
                        border=border))
    return out, float(sig)


def _size_aspect(det, px):
    """Volume-equivalent diameter (nm) and aspect from the projected blob.
    Elongated blob (a rod lying on the film): a cylinder, length L from the major axis of a rectangle
    (major = L / sqrt(3) * 2), width w = area / L, d_eq = (1.5 w^2 L)^(1/3).
    Round blob: small ones are spheres (d_eq = projected diameter); larger ones are faceted crystals lying on a face
    (a cube of side a has d_eq = (6/pi)^(1/3) a = 1.10 d_proj)."""
    asp_blob = det["major"] / det["minor"]
    if asp_blob >= 2.0:
        L = det["major"] / 1.155 * px
        w = det["area"] * px * px / max(L, 1e-9)
        return (1.5 * w * w * L) ** (1.0 / 3.0), L / max(w, 1e-9)
    d_proj = px * math.sqrt(4.0 * det["area"] / math.pi)
    # The cut at 25 % of the blob depth under-sizes the smallest blobs (a few pixels across, blurred by the PSF and the
    # smoothing) by about 10 %, and a face-on cube gives 1.10 d_proj minus the same small effect: correction factors
    # 1.12 (blobs below 15 nm: spheres) and 1.05 (larger: crystals lying on a face).
    return (1.12 * d_proj if d_proj < 15.0 else 1.05 * d_proj), asp_blob


def _detect_multi(a, px):
    """Two smoothing scales. Small blobs (spheres, a few pixels) need light smoothing; large faint objects (crystals
    with a weak interior, rods) need heavy smoothing to stay in one piece against the shot noise of the spread beam.
    Large-scale detections with d_eq >= 20 nm are kept; fine-scale detections below 20 nm are added if they are not
    inside a large one. Returns (list of dict(row, col, deq, asp, border), noise sigma)."""
    ds, sig = _detect(a, k_lo=3.0, k_hi=5.0, smooth=2.0, frac=0.25)
    dl, _ = _detect(a, k_lo=2.5, k_hi=4.5, smooth=3.0, frac=0.30)
    out = []
    big_pos = []
    for d in dl:
        deq, asp = _size_aspect(d, px)
        if deq >= 20.0:
            out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"]))
            big_pos.append((d["row"], d["col"], math.sqrt(d["area"] / math.pi) + 3.0))
    bp = np.array(big_pos) if big_pos else np.zeros((0, 3))
    for d in ds:
        deq, asp = _size_aspect(d, px)
        if deq >= 20.0 or asp >= 2.0:
            continue
        if len(bp) and bool(np.any(np.hypot(bp[:, 0] - d["row"], bp[:, 1] - d["col"]) < bp[:, 2])):
            continue
        out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"]))
    return out, sig


# -------------------------------------------------------------------------------------------------------- the skill
def _axes(m, move, a_ref, px):
    """Image axes from a small x move and a small y move. Returns (M, info): image (row, col) displacement of features
    = -M-rotated stage displacement, i.e. pixel coordinates (row, col) of a feature = M @ world(nm) / px + const."""
    n = a_ref.shape[0]
    ref = _band(a_ref)
    cal = 0.15 * n * px
    info = {}
    shifts, quals = [], []
    for dx, dy in ((cal, 0.0), (0.0, cal)):
        move(dx, dy)
        a, _ = _grab(m, n, REF_S)
        d, q = _patch_shift(ref, _band(a), n // 4)
        shifts.append(d)
        quals.append(q)
    move(0.0, 0.0)
    info["axes_quality"] = [round(q, 2) for q in quals]
    info["axes_shift_px"] = [[round(float(v), 1) for v in d] for d in shifts]
    info["stage_gain_x"] = float(np.linalg.norm(shifts[0]) * px / cal)
    info["stage_gain_y"] = float(np.linalg.norm(shifts[1]) * px / cal)
    e1 = -shifts[0] / max(float(np.linalg.norm(shifts[0])), 1e-9)     # image direction of world +x (features move opposite)
    p = np.array([-e1[1], e1[0]])
    sgn = 1.0 if float(np.dot(-shifts[1], p)) >= 0 else -1.0
    M = np.stack([e1, sgn * p], axis=1)
    info["axes_angle_deg"] = float(math.degrees(math.atan2(M[1, 0], M[0, 0])))
    info["axes_mirror"] = bool(np.linalg.det(M) < 0)
    info["axes_ok"] = bool(min(quals) >= 0.3)
    return M, info


def _pick_magnification(m, fov_need_nm, px_ref, n_ref):
    """Highest magnification of the same lens mode whose 4096 px frame (estimated) covers fov_need_nm."""
    mag = m.optics.magnification
    cur = mag.value
    fov_cur = n_ref * px_ref
    best = None
    for v in mag.available_values:
        try:
            if v.magnification_sub_mode != cur.magnification_sub_mode or v.objective_lens_mode != cur.objective_lens_mode:
                continue
            fov = fov_cur * float(cur.calibrated) / float(v.calibrated)
        except Exception:
            continue
        if fov >= fov_need_nm and (best is None or fov < best[0]):
            best = (fov, v)
    return (best[1], best[0]) if best else (cur, fov_cur)


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), **kw):
    m = microscope
    o = m.optics
    st = m.specimen.stage
    p0 = st.position
    x0, y0 = float(p0.x), float(p0.y)
    i_start = float(o.intensity)
    mag_start = o.magnification.value
    info = {"ok": False}
    positions = []
    n_images = 0

    def move(dx_nm, dy_nm):
        st.absolute_move(StagePosition(x=x0 + dx_nm * 1e-9, y=y0 + dy_nm * 1e-9))

    try:
        i1, lit1, ilog = _spread_beam(m, i_start)                       # 1. lit field at the start magnification
        n_images += len(ilog)
        info.update(intensity_start=i_start, intensity_scan=ilog)
        if not lit1:
            info["error"] = "no intensity step gave a lit frame; nothing measured"
        else:
            ref, px_ref = _grab(m, 1024, REF_S)                         # 2. reference of the start view
            n_images += 1
            M, ainfo = _axes(m, move, ref, px_ref)
            n_images += 2
            info.update(ainfo)
            info["pixel_ref_nm"] = px_ref
            v_new, fov_est = _pick_magnification(m, 1.1 * 2.0 * HALF_WINDOW_NM, px_ref, 1024)
            info["fov_est_nm"] = fov_est
            o.magnification.value = v_new                               # 3. whole window in one frame
            i2, lit2, ilog2 = _spread_beam(m, i1, up_first=True)
            n_images += len(ilog2)
            info.update(intensity_used=i2, field_lit=lit2, intensity_scan_low_mag=ilog2)
            big, px = _grab(m, BIG_PX, BIG_S)
            n_images += 1
            n = big.shape[0]
            info.update(pixel_nm=px, fov_nm=px * n)
            # 4. registration of the big frame against the reference (same pixel size via zoom)
            scale = px / px_ref
            bz = ndi.zoom(ndi.gaussian_filter(big, 0.5 / scale), scale, order=1)      # big frame at the pixel size of ref
            d, q = _patch_shift(_band(ref), _band(bz), 300)
            c_ref = (ref.shape[0] - 1) / 2.0
            # start-view centre: ref pixel c_ref sits at c_ref + d in the rescaled frame, i.e. (c_ref + d) / scale in the big one
            cb = (np.array([c_ref, c_ref]) + d) / scale
            info["register_quality"] = round(q, 3)
            info["register_shift_ref_px"] = [round(float(v), 1) for v in d]
            off_nm = float(np.hypot(*(cb - (n - 1) / 2.0))) * px
            info["register_offset_from_frame_centre_nm"] = round(off_nm, 1)
            if q < REG_MIN_Q or off_nm > 600.0:                         # not found / implausible: assume the frame centre
                cb = np.array([(n - 1) / 2.0, (n - 1) / 2.0])
                info["warning"] = "registration of the low-mag frame failed; frame centre assumed for the origin"
            Minv = np.linalg.inv(M)
            dets, sig = _detect_multi(big, px)
            found = []
            for det in dets:
                if det["border"]:
                    continue
                w = px * (Minv @ (np.array([det["row"], det["col"]]) - cb))
                found.append(dict(x=float(w[0]), y=float(w[1]), deq=det["deq"], asp=det["asp"]))
            # Margins: the measured aspect of a rod is lowered by its blurred ends (the noise eats the tips) and its
            # volume-equivalent size comes out low; round blobs are measured nearly unbiased. Round and elongated are
            # separated at a measured blob aspect of 2.0 (well above any square, well below a rod).
            elongated = float(aspect[0]) >= 2.0
            lo_d = (0.6 if elongated else 0.9) * float(size_nm[0])
            hi_d = (1.5 if elongated else 1.1) * float(size_nm[1])
            lo_a = 2.0 if elongated else 0.0
            hi_a = 1e9 if elongated else min(2.0, 1.3 * float(aspect[1]))
            n_in = 0
            for f in found:
                if abs(f["x"]) > HALF_WINDOW_NM or abs(f["y"]) > HALF_WINDOW_NM:
                    continue
                n_in += 1
                if lo_d <= f["deq"] <= hi_d and lo_a <= f["asp"] <= hi_a:
                    positions.append([x0 * 1e9 + f["x"], y0 * 1e9 + f["y"]])
            info.update(ok=bool(lit2 and q >= REG_MIN_Q and off_nm <= 600.0 and info.get("axes_ok", False)),
                        n_detected=len(found),
                        n_in_window=n_in, n_returned=len(positions), noise_sigma=round(sig, 4))
    except Exception as ex:                                             # never stop: report what failed
        info["error"] = repr(ex)
    finally:
        try:
            o.magnification.value = mag_start
        except Exception:
            pass
        try:
            move(0.0, 0.0)
        except Exception:
            pass
        try:
            o.intensity = i_start
        except Exception:
            pass
    info["n_images"] = n_images
    info["restored"] = ["magnification", "intensity", "stage x,y"]
    info["unchanged"] = ["beam tilt", "beam shift", "image shift", "stage tilt", "focus"]
    out = {"positions_nm": positions}
    out.update(info)
    return out
