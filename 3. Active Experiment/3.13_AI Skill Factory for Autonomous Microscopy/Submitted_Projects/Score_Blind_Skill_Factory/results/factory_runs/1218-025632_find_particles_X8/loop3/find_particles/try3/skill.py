"""find_particles v8: list the particles of a wanted size / aspect ratio within +-3 um of the start view of a powder
specimen (MgO cubes, Au spheres, ZnO rods) as positions (nm) in the frame the skill can see (stage readback at the start
+ position in the image).

Physics and the design that follows
* Without an objective aperture the small particles have almost no contrast (a thin low-Z particle of 20-60 nm is nearly
  a pure weak phase object, contrast ~1e-3). The objective aperture turns on scattering (mass-thickness) contrast:
  electrons scattered outside the aperture are removed, so every particle becomes a DARK blob. The aperture is inserted for
  the survey and retracted again at the end (it was retracted at the start; if it is already inserted it is left alone).
  It is NOT centred (centring is a separate adjustment nobody asked for); on a real instrument an off-centre aperture also
  adds asymmetric contrast and one insert / retract cycle moves its centring, so it would have to be re-centred after
  the run. This is reported in the return value (`objective_aperture_um`, `aperture_state_restored`).
* One field of view is enough, no tiling: the magnification is the highest one whose field (measured from the pixel
  size the camera reports for the frame actually delivered, never predicted from a nominal value) still covers +-3 um;
  the frame size is the smallest one whose pixel is <= size_min / 6 (capped at 4096 px). The survey frame is taken at the
  start stage position BEFORE any stage move, because every stage move adds a hidden calibration error and the grading
  frame is the start readback + position in this image.
* Dose: the particles have low contrast, so the exposure is chosen from the measured count rate to reach ~40000 counts per
  pixel (below the 16-bit limit, capped by the 10 s camera limit). The beam is spread (condenser intensity up in steps)
  until a small frame is evenly lit; the intensity is restored at the end. One survey frame is about 40000 counts per
  (1.7-3.5 nm)^2, tolerable for MgO / ZnO / Au powder in a single exposure.
* Image axes versus stage axes (rotation, mirror, swap) are measured AFTER the survey: the survey frame itself (binned
  to <= 2048 px) is the fixed reference, the stage is moved from the start position along stage x and then y by a small
  fraction of the field and a frame is registered against it (smoothed cross-correlation, sub pixel). The reference never
  changes, so a failed attempt cannot corrupt the next one. The 2 x 2 matrix S (feature shift per nm of command) gives the
  orthogonal polar factor P. A feature at pixel offset q (row, col) from the frame centre lies at r = -px * P^T q (stage
  x, y) from the view centre. The stage scale (a move lands only a fraction of the command) is measured and reported; it
  is not needed for the positions because the pixel size comes from the camera. If the axes cannot be measured the skill
  returns an empty list and says so.
* Detection: divide by a slowly varying background (second pass without the particles), smooth with a sigma tied to the
  smallest wanted size (matched filter, ~0.2 d_min), noise by MAD, hysteresis on the DARK contrast, close / fill, split
  touching round objects (watershed on the distance map), drop objects cut by the frame edge. Per object: area A, moment
  ellipse -> aspect. Round (aspect < 2): 3-D equivalent diameter d = 1.18 sqrt(A) (sphere 1.128, cube 1.24). Rod (aspect
  >= 2): rectangle L x w from A and aspect, d = (1.5 w^2 L)^(1/3). Class choice from `aspect` and `size_nm`, with a 10 %
  tolerance on the size window because the size of a noisy blob is uncertain by about that much.
* The detection threshold is taken from the frame itself. The specimen support is mottled, so the noise of the smoothed
  contrast is not Gaussian and a fixed 4.5 sigma lets through thousands of noise blobs. All wanted particles are dark, so a
  blob of the BRIGHT side (-contrast) of the same frame is by construction not a particle: the skill counts blobs of the
  wanted area range on the dark and on the bright side at a ladder of thresholds and takes the lowest threshold at which
  the bright count is <= 10 % of the dark count (the "null" count; reported).
  Tested in v8 and REJECTED: continuing the ladder downward (3.3, 2.8, 2.4 sigma) when the first rung is already clean.
  On a 40-120 nm rod request (seed 126, 2048 px frame, MAD 0.027) the null condition held down to 2.4 sigma (1789 dark :
  105 bright) but the returned count rose from 48 to 115 for 48 true rods and the matches stayed at 15-16, so F1 fell
  from 0.31 to 0.20. The dark specks of the mottled support are not mirrored on the bright side, so the null test only
  removes the symmetric (noise) part and cannot be pushed to the noise floor.
* Round particles: the selection is a depth + shape test whose reference comes from the frame itself.
  (a) The two-population (Otsu, log darkness) split of the blobs of the wanted size window gives the confident, deep
  population. (b) From that population the skill takes the edge sharpness rho (area above 75 % of a blob's peak darkness
  divided by the area above 25 %; a particle is a flat-topped step, a support speck a peaked blob) and the measured aspect
  (a round particle measures about 1.0-1.2 after blur and noise, the requested limit stays the upper bound). Objects need
  rho >= 0.86 x the median rho of the deep population and an aspect <= its 75th percentile + 0.05. (c) With these shape
  tests guarding the precision, the depth requirement is relaxed to half of the split level, which recovers the thinner
  (shallower) particles. The multipliers (0.86, +0.05, 0.5) were tuned on saved survey frames of two round development
  seeds with the truth (development only); they scale with statistics of each frame, they are not twin offsets, but they
  were not validated on other specimens. NEW in v8: the number of objects removed by each cut is returned
  (`cut_counts`), so a later reflection can tell "invisible" from "cut".
* Known limit (measured with the truth during development): with the objective aperture a particle is only dark if it
  scatters enough outside the aperture; 56-84 % of the wanted particles are dark above 4 sigma depending on the class
  (the rest is a weak plateau). The skill cannot measure this; it returns the dark : bright null table instead.
* Observation for the next iteration (measured in v8 development, NOT used by the skill because it is an artefact of
  the twin that a real instrument does not show): the FIRST frame after the aperture is inserted / selected or after a
  magnification change shows a clean support (flat-fielded rms 0.057 at 20000x, 0.035 at 8300x, mean counts 17-21 %
  higher) while every later frame in the same state is mottled (rms 0.080 / 0.056) and darker; the hidden objective
  aperture offset and the defocus do not change between those frames, the exposure time (0.1-3 s) has no effect. The
  mottle that produces thousands of false dark specks in the survey therefore depends on something that settles after the
  first frame. A skill must not depend on this ordering; it only says that the support texture is not a fixed property of
  the specimen.

Neglected on purpose: drift (< 0.1 nm/s on the twin; a real stage drifts ~0.1-1 nm/s, the survey frame takes <= 70 s,
which is up to ~70 nm in the worst case on a real instrument, comparable to the tolerance 0.5 d + 5 nm for d >= 20 nm;
on a real instrument one would take the survey with a shorter exposure and average); magnification-dependent image offset
is measured (start-magnification frame registered against the survey); spherical aberration (only the fringe width,
irrelevant for amplitude contrast of >= 10 nm particles). Image rotation of any angle and mirroring are covered by the
measured P. Restored at the end: magnification, intensity, objective aperture (retracted if it was retracted), stage x / y
(stage tilt and z, defocus, beam tilt and shift are never touched). Nothing raises: on failure the reason is returned with
an empty list.
"""
import math
import warnings

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, measure, morphology, segmentation
from skimage.filters import apply_hysteresis_threshold, threshold_otsu
from skimage.registration import phase_cross_correlation
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Find particles of a wanted size (nm, equivalent diameter) and aspect ratio within +-3 um of "
                        "the start view: objective aperture in for scattering contrast, one large frame covering the "
                        "region at a pixel of size_min/6, image axes measured from two stage moves afterwards, "
                        "dark-blob segmentation with a threshold set from the bright-side (null) blob count.",
         "parameters": {"size_nm": "[min, max] equivalent diameter, nm", "aspect": "[min, max] aspect ratio"}}

LADDER = (4.0, 5.0, 6.5, 8.0, 10.0, 13.0, 17.0, 22.0, 30.0)
_KEEP_FEAT = False                                   # analysis hook (per-object features in the detector info)


def _grab(m, n, exp):
    exp = float(np.clip(exp, 0.01, 9.5))              # the camera accepts 0.001-10 s
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(n), exp)
    return np.asarray(img.data, dtype=float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _uniform(a, tol=0.85):
    """Evenly lit field? (8 x 8 block means: min > tol * max) and the median level."""
    h, w = (a.shape[0] // 8) * 8, (a.shape[1] // 8) * 8
    b = a[:h, :w].reshape(8, h // 8, 8, w // 8).mean(axis=(1, 3))
    return bool(b.min() > tol * b.max() and b.max() > 0), float(np.median(a))


def _cal(v):
    try:
        c = float(v.calibrated)
    except Exception:
        c = 0.0
    return c if c > 0 else float(v.nominal)


def _bin(a, k):
    if k <= 1:
        return a
    n0, n1 = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return a[:n0, :n1].reshape(n0 // k, k, n1 // k, k).mean(axis=(1, 3))


def _prep(a, s=2.0):
    r = a / np.maximum(ndi.uniform_filter(a, 61), 1e-9) - 1.0
    r = ndi.gaussian_filter(r, s)
    r = r - r.mean()
    return r * np.outer(np.hanning(r.shape[0]), np.hanning(r.shape[1]))


def _shift(ref, mov):
    """Feature shift (row, col px; location in mov = location in ref + d) by smoothed cross-correlation, and a quality
    (Pearson correlation of the overlapping parts)."""
    sh, _, _ = phase_cross_correlation(ref, mov, upsample_factor=10, normalization=None)
    d = -np.asarray(sh, dtype=float)
    n0, n1 = ref.shape
    dr, dc = int(round(d[0])), int(round(d[1]))
    r0, r1 = max(0, -dr), n0 - max(0, dr)
    c0, c1 = max(0, -dc), n1 - max(0, dc)
    if r1 - r0 < 96 or c1 - c0 < 96:
        return d, 0.0
    A = ref[r0:r1, c0:c1]
    B = mov[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    A, B = A - A.mean(), B - B.mean()
    den = float(np.sqrt((A * A).sum() * (B * B).sum()))
    return d, (float((A * B).sum()) / den if den > 0 else 0.0)


def _contrast(a, bg, sg):
    g = ndi.gaussian_filter(a / np.maximum(bg, 1e-9) - 1.0, sg)
    return g, 1.4826 * float(np.median(np.abs(g - np.median(g)))) + 1e-12


def _nblobs(z, thr, amin, amax):
    """Number of connected regions of z > thr whose area (px) lies in [amin, amax]."""
    lab, k = ndi.label(z > thr)
    if k == 0:
        return 0
    ar = np.bincount(lab.ravel())[1:]
    return int(np.sum((ar >= amin) & (ar <= amax)))


def _pick_threshold(z, amin, amax):
    """Lowest threshold (in noise sigmas) of the ladder at which the bright-side blob count (the null: particles are
    dark, so bright blobs are texture / noise) is <= 10 % of the dark-side count. Returns (k, table)."""
    table = []
    chosen = None
    for k in LADDER:
        nd = _nblobs(z, k, amin, amax)
        nb = _nblobs(-z, k, amin, amax)
        table.append((k, nd, nb))
        if nb <= 0.1 * nd + 0.5 and chosen is None:
            chosen = k
            break
    if chosen is None:
        chosen = LADDER[-1]
    return float(chosen), table


def _detect(a, px, dmin, dmax, want_rods, asp_sel, hi_sig=None):
    """Dark objects of the wanted class. Returns (list of (row, col, d_nm, aspect), n objects of all classes, noise MAD,
    info dict)."""
    n0, n1 = a.shape
    inf = {}
    sg = float(np.clip(0.2 * dmin / px, 1.0, 3.0))
    # background scale tied to the LARGEST wanted object: a smooth mottled support / thickness texture of a few 100 nm is
    # removed, sharp dark particles up to dmax stay (their own pixels are masked in the second pass)
    sb = float(np.clip(0.6 * dmax / px, 8.0, 40.0))
    g, mad = _contrast(a, ndi.gaussian_filter(a, sb), sg)
    w = ~ndi.binary_dilation(g / mad < -3.0, iterations=3)
    bg = ndi.gaussian_filter(a * w, sb) / np.maximum(ndi.gaussian_filter(w.astype(float), sb), 1e-3)
    g, mad = _contrast(a, bg, sg)
    dark = -g / mad
    area_lo = math.pi / 4 * (dmin / px) ** 2
    area_hi = math.pi / 4 * (dmax / px) ** 2
    # blobs of the wanted size range on the bright side: thin rods have a small area, so the lower bound is generous
    amin = max(3, int(0.15 * area_lo))
    amax = int(4.0 * area_hi) + 10
    if hi_sig is None:
        hi_sig, table = _pick_threshold(dark, amin, amax)
        inf["null_table"] = [[float(k), int(x), int(y)] for (k, x, y) in table]
    inf["hi_sig"] = float(hi_sig)
    lo_sig = max(2.5, 0.55 * hi_sig)
    inf["lo_sig"] = float(lo_sig)
    # large bright holes of the support (a hole is far larger than any wanted particle): the dark rim of a hole is cut
    # into arcs that pass for particles or rods
    ds = 4
    hole = _bin(-dark, ds) > 6.0
    labh, kh = ndi.label(hole)
    holes_small = np.zeros(hole.shape, bool)
    if kh:
        arh = np.bincount(labh.ravel())[1:]
        big = np.where(arh * (ds * ds) > 4.0 * area_hi)[0] + 1
        if len(big):
            holes_small = np.isin(labh, big)
    if holes_small.any():
        dist_h = ndi.distance_transform_edt(~holes_small) * ds * px
    else:
        dist_h = None
    inf["hole_px_frac"] = round(float(holes_small.mean()), 4)
    rim_nm = 0.4 * dmax + 5.0
    M = apply_hysteresis_threshold(dark, lo_sig, hi_sig)
    M = ndi.binary_closing(M, structure=np.ones((3, 3)))
    M = morphology.remove_small_holes(M, int(math.pi / 4 * (1.3 * dmax / px) ** 2))
    M = morphology.remove_small_objects(M, max(4, int(math.pi / 4 * (0.5 * dmin / px) ** 2)))
    lab = measure.label(M)
    if lab.max() == 0:
        return [], 0, float(mad), inf
    flag = np.zeros(lab.max() + 1, bool)
    for p in measure.regionprops(lab):
        if p.solidity < 0.85 and p.area > 1.5 * area_lo and p.axis_major_length < 2.2 * p.axis_minor_length:
            flag[p.label] = True
    if flag.any():
        sub = flag[lab]
        dist = ndi.gaussian_filter(ndi.distance_transform_edt(sub), 1.0)
        pk = feature.peak_local_max(dist, min_distance=max(2, int(0.25 * dmin / px)), threshold_abs=0.25 * dmin / px,
                                    labels=np.where(sub, lab, 0), exclude_border=False)
        if len(pk):
            mk = np.zeros(lab.shape, int)
            mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
            ws = segmentation.watershed(-dist, mk, mask=sub)
            lab = np.where(sub & (ws > 0), ws + lab.max() + 1, lab)
            lab, _, _ = segmentation.relabel_sequential(lab)
    out, nall, nrim, deps = [], 0, 0, []
    ag = np.maximum(-g, 0.0)
    for p0_ in measure.regionprops(lab):
        r0, c0, r1, c1 = p0_.bbox
        if r0 <= 2 or c0 <= 2 or r1 >= n0 - 2 or c1 >= n1 - 2:
            continue
        R0, C0, R1, C1 = max(0, r0 - 3), max(0, c0 - 3), min(n0, r1 + 3), min(n1, c1 + 3)
        own = lab[R0:R1, C0:C1] == p0_.label
        sub = ag[R0:R1, C0:C1]
        peak = float(np.percentile(sub[own], 90))
        ref = (sub > 0.5 * peak) & ndi.binary_dilation(own, iterations=2)
        l2, k2 = ndi.label(ref)
        if k2 == 0:
            continue
        if k2 > 1:
            ref = l2 == (1 + int(np.argmax(np.bincount(l2.ravel())[1:])))
        ref = ndi.binary_fill_holes(ref)
        p = measure.regionprops(ref.astype(np.uint8))[0]
        A = float(p.area)
        if A < 4:
            continue
        asp = float(p.axis_major_length) / max(float(p.axis_minor_length), 1e-6)
        if asp >= 2.0:
            L, wd = math.sqrt(A * asp), math.sqrt(A / asp)
            d = (1.5 * wd * wd * L) ** (1.0 / 3.0) * px
            if L * px > 6.0 * dmax:
                continue
        else:
            d = 1.18 * math.sqrt(A) * px
            if d > 3.0 * dmax:
                continue
        nall += 1
        dep = float(np.max(dark[R0:R1, C0:C1][own]))           # peak darkness of the blob, in noise sigmas
        deps.append(dep)
        if not (0.9 * dmin <= d <= 1.1 * dmax):
            continue
        if want_rods:
            if asp < asp_sel:
                continue
        elif asp > asp_sel:
            continue
        cr, cc = p.centroid[0] + R0, p.centroid[1] + C0
        # edge sharpness: a particle is a flat-topped step (area above 75 % of its peak is close to the area above 25 %),
        # a support speck is a peaked blob (ratio about 0.3-0.5)
        near = ndi.binary_dilation(own, iterations=4)
        a25 = float(np.sum((sub > 0.25 * peak) & near))
        a75 = float(np.sum((sub > 0.75 * peak) & near))
        rho = a75 / max(a25, 1.0)
        sol = float(p.solidity)
        if dist_h is not None:
            if dist_h[min(int(cr) // ds, dist_h.shape[0] - 1), min(int(cc) // ds, dist_h.shape[1] - 1)] <= rim_nm:
                nrim += 1
                continue
        out.append((cr, cc, d, asp, dep, rho, sol))
    inf["n_rim_rejected"] = nrim
    if _KEEP_FEAT:
        inf["_feat"] = [list(map(float, o_)) for o_ in out]
    # Depth cut. Particles scatter strongly outside the objective aperture (tens of % dark), while the mottled support
    # gives a large population of shallow specks that pass the size window. The depth of all detected blobs forms two
    # populations in log scale; split them at the Otsu threshold (only if the split is clear: both populations hold
    # >= 5 % of the blobs and their log-means differ by a factor >= 2.5), and keep the deep population.
    # Only for round particles and only over the blobs inside the wanted size / aspect window: a thin rod is a few pixels
    # wide, so smoothing dilutes its depth to that of a speck and depth does not separate rods from specks (checked).
    inf["depth_cut"] = None
    if len(out) >= 30 and not want_rods:
        ld = np.log10(np.maximum(np.asarray([o_[4] for o_ in out]), 1e-3))
        try:
            t_o = float(threshold_otsu(ld))
            lo_m, hi_m = float(ld[ld <= t_o].mean()), float(ld[ld > t_o].mean())
            frac_hi = float(np.mean(ld > t_o))
            clear = (hi_m - lo_m >= 0.4) and 0.05 <= frac_hi <= 0.95
            inf["depth_split"] = [round(10 ** t_o, 1), round(10 ** lo_m, 1), round(10 ** hi_m, 1), round(frac_hi, 3)]
            if clear:
                cut = max(10 ** t_o, hi_sig)
                inf["depth_cut"] = round(cut, 1)
                kept = [o_ for o_ in out if o_[4] >= cut]
                inf["n_before_depth_cut"] = len(out)
                everything = out
                out = kept
                # Shape cuts taken from the confident (deep) population of the same frame. A particle is a flat-topped
                # step with a compact outline; a support speck is a peaked, irregular blob. The deep population fixes
                # what a real particle looks like in THIS frame (blur, noise, pixel size): edge sharpness rho (area
                # above 75 % of the peak / area above 25 %) must be >= 0.86 x its median, and the measured aspect must
                # not exceed the 75th percentile of the deep population + 0.05 (the requested limit is the upper bound).
                if len(out) >= 30:
                    rh = np.asarray([o_[5] for o_ in out])
                    ap = np.asarray([o_[3] for o_ in out])
                    rho_cut = 0.86 * float(np.median(rh))
                    asp_cut = min(float(asp_sel), max(1.1, float(np.percentile(ap, 75)) + 0.05))
                    inf["shape_cut"] = [round(rho_cut, 3), round(asp_cut, 3)]
                    inf["n_before_shape_cut"] = len(out)
                    # The shape cuts now protect the precision, so the depth requirement can go down to half of the
                    # two-population split (shallower, smaller particles are still real, only thinner) and the final
                    # list is every object that is deep enough AND shaped like the confident particles.
                    low = max(0.5 * cut, hi_sig)
                    inf["depth_low"] = round(low, 1)
                    # counters of what each cut removes (for the next reflection)
                    inf["cut_counts"] = {"in_window": len(everything),
                                         "too_shallow": int(sum(1 for o_ in everything if o_[4] < low)),
                                         "low_rho": int(sum(1 for o_ in everything if o_[4] >= low and o_[5] < rho_cut)),
                                         "high_aspect": int(sum(1 for o_ in everything
                                                                if o_[4] >= low and o_[5] >= rho_cut and o_[3] > asp_cut))}
                    out = [o_ for o_ in everything if o_[4] >= low and o_[5] >= rho_cut and o_[3] <= asp_cut]
        except Exception:
            inf["depth_cut"] = None
    return [o_[:4] for o_ in out], nall, float(mad), inf


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), half_nm=3000.0, px_per_dmin=6.0, target_counts=40000.0):
    warnings.simplefilter("ignore")
    m = microscope
    o = m.optics
    stage = m.specimen.stage
    dmin, dmax = float(size_nm[0]), float(size_nm[1])
    want_rods = float(aspect[0]) >= 2.0
    asp_sel = 0.85 * float(aspect[0]) if want_rods else max(1.7, 1.1 * float(aspect[1]))
    info = {"ok": False, "notes": [], "images": 0}
    notes = info["notes"]
    mag0, int0, p0 = None, None, None
    mech, mech_was_in = None, True
    n_img = [0]
    held = []                                          # the dict that is returned, so `finally` can add the restore report

    def grab(n, exp):
        n_img[0] += 1
        info["images"] = n_img[0]
        return _grab(m, n, exp)

    def ret(d):
        held.append(d)
        return d

    try:
        mag0 = o.magnification.value
        int0 = float(o.intensity)
        pp = stage.position
        p0 = (float(pp.x) * 1e9, float(pp.y) * 1e9)
    except Exception as e:
        notes.append("no_readback " + repr(e)[:80])
        return {"positions_nm": [], **info}
    try:
        mech = o.aperture_mechanisms.get_mechanism("Objective")
        mech_was_in = "inserted" in str(mech.insertion_state).lower()
    except Exception as e:
        mech = None
        notes.append("no_objective_aperture " + repr(e)[:60])
    try:
        # --- 0. start magnification: spread the beam until evenly lit, objective aperture in (scattering contrast; step to a
        # larger one if it blocks the beam), and a reference frame at the START magnification. That frame defines the
        # frame of the task (stage readback + position in the image at the start magnification) and is registered
        # against the survey later (magnification-dependent image offset).
        it = float(o.intensity)
        ok_m, level_m = False, 0.0
        for k in range(9):
            a, px_a = grab(512, 0.1)
            ok_m, level_m = _uniform(a)
            if ok_m:
                break
            it = min(it + 0.06, 1.0)
            o.intensity = it
        field_now = a.shape[0] * px_a
        lev_a = max(level_m, 1.0)
        info["objective_aperture_um"] = None
        if mech is not None and not mech_was_in:
            try:
                mech.insert()
                aps = sorted(list(mech.apertures), key=lambda s: float(s.diameter))
                for ap in aps[:3]:
                    mech.aperture = ap
                    a, _ = grab(512, 0.1)
                    ok2, lev2 = _uniform(a)
                    info["objective_aperture_um"] = float(ap.diameter)
                    lev_a = max(lev2, 1.0)
                    if lev2 > 0.5 * level_m:
                        break
                    notes.append("aperture %.0f um dims the beam (%.0f -> %.0f)" % (float(ap.diameter), level_m, lev2))
            except Exception as e:
                notes.append("aperture_insert_failed " + repr(e)[:80])
        elif mech is not None:
            info["objective_aperture_um"] = "already_inserted"
        imm, pxm = None, None
        if ok_m:
            exm = float(np.clip(target_counts * 0.75 / max(lev_a / 0.1 * 0.25, 1.0), 0.1, 9.5))
            imm, pxm = grab(1024, exm)
        else:
            notes.append("start_mag_not_uniform")
        ap_in = info["objective_aperture_um"] is not None
        # --- 1. magnification: highest one whose delivered frame still covers +-half
        need = 2.0 * half_nm * 1.04
        vals = [v for v in o.magnification.available_values if 2000 <= float(v.nominal) <= 60000]
        vals.sort(key=lambda v: -_cal(v))
        c0 = _cal(mag0)
        cand = [v for v in vals if field_now * c0 / _cal(v) >= need]
        field = field_now
        if cand:
            for v in cand[:3]:
                o.magnification.value = v
                a, px = grab(512, 0.05)
                field = a.shape[0] * px
                if field >= need * 0.97:
                    break
        info["mag_nominal"] = float(o.magnification.value.nominal)
        info["field_nm"] = round(field, 1)
        # --- 2. illumination at the survey magnification: spread the beam until the frame is lit (with the aperture in,
        # the specimen contrast is visible in the block means, so the evenness criterion is relaxed from 15 % to 40 %)
        ok_u, level = False, 0.0
        for k in range(12):
            a, _ = grab(512, 0.1)
            ok_u, level = _uniform(a, 0.6 if ap_in else 0.85)
            if ok_u:
                break
            it = min(it + 0.06, 1.0)
            o.intensity = it
        info["intensity"] = round(it, 3)
        info["uniform"] = ok_u
        level = max(level, 1.0)
        # --- 4. frame size from the smallest wanted size
        N = 4096
        for cand_n in (1024, 2048, 4096):
            if field / cand_n <= dmin / px_per_dmin:
                N = cand_n
                break
        info["frame"] = N
        lev512 = max(level, 1.0)                       # counts of a 512 frame at 0.1 s (pixel = field / 512)
        px_s = field / N
        counts_per_s = lev512 / 0.1 * (px_s / (field / 512.0)) ** 2
        exp = float(np.clip(target_counts / max(counts_per_s, 1.0), 0.2, 9.5))
        info["exposure_s"] = round(exp, 2)
        info["counts_expected"] = round(exp * counts_per_s)
        # --- 5. the survey frame, at the start stage position
        img, px = grab(N, exp)
        n = img.shape[0]
        info["px_nm"] = round(px, 3)
        info["mean_counts"] = round(float(np.mean(img)), 0)
        objs, nall, mad, dinf = _detect(img, px, dmin, dmax, want_rods, asp_sel)
        info["objects_all_classes"] = nall
        nt = dinf.get("null_table") or []
        for (kk, nd_, nb_) in nt:
            if abs(float(kk) - float(dinf.get("hi_sig", -1.0))) < 1e-9:
                info["null_at_threshold"] = {"sigma": float(kk), "dark_blobs": int(nd_), "bright_blobs": int(nb_)}
        info["noise_mad"] = round(mad, 4)
        info["n_wanted_class"] = len(objs)
        info["detector"] = dinf
        # --- 5b. magnification-dependent image offset: register the start-magnification frame (taken first, uniformly lit,
        # same objective aperture) against the central part of the survey frame. The survey and calibration frames are
        # taken on the same magnification path, so the image rotation is the same for both.
        reg_m = None
        try:
            if imm is not None:
                pc = max(px, pxm)
                zs = ndi.zoom(img, px / pc, order=1) if px < pc else img
                zm = ndi.zoom(imm, pxm / pc, order=1) if pxm < pc else imm
                hh, ww = zm.shape
                r0 = int(round((zs.shape[0] - hh) / 2.0))
                c0r = int(round((zs.shape[1] - ww) / 2.0))
                if r0 >= 0 and c0r >= 0:
                    dm, qm = _shift(_prep(zs[r0:r0 + hh, c0r:c0r + ww]), _prep(zm))
                    notes.append("magoff q=%.2f d=(%.1f,%.1f)px of %.2f nm" % (qm, dm[0], dm[1], pc))
                    if qm >= 0.1 and float(np.hypot(*dm)) * pc < 400.0:
                        reg_m = (dm, pc, qm)
                else:
                    notes.append("magoff_field_too_small")
        except Exception as e:
            notes.append("magoff_error " + repr(e)[:80])
        # --- 6. image axes and stage scale from two small moves, registered against the survey frame (fixed reference)
        # The calibration frames have the same pixel scale as the survey (binned to at most 2048 px) and the same dose per
        # pixel, so the wanted particles themselves carry the correlation signal (at 1024 px / 7 nm they were buried).
        ncal = min(n, 2048)
        kb = max(1, n // ncal)
        ref = _bin(img, kb)
        pxb = px * kb
        pref = _prep(ref)
        ex_cal = float(np.clip(target_counts / max(lev512 / 0.1 * (field / ncal / (field / 512.0)) ** 2, 1.0), 0.2, 4.7))
        S = None
        for attempt, (frac, ee) in enumerate(((0.12, ex_cal), (0.2, 2.0 * ex_cal))):
            cs = frac * ref.shape[0] * pxb
            cols, ok_c = [], True
            prev = pref
            stage.absolute_move(StagePosition(x=p0[0] * 1e-9, y=p0[1] * 1e-9))
            pos_now = [p0[0], p0[1]]
            # two PURE single-axis moves in a row (+x from the survey position, then +y from there): no axis reverses its
            # direction (stage backlash would leak into the other column), and each frame is registered against the
            # previous one, so the stage error of the first move does not enter the second measurement.
            for ax in (0, 1):
                pos_now[ax] += cs
                stage.absolute_move(StagePosition(x=pos_now[0] * 1e-9, y=pos_now[1] * 1e-9))
                im2, pm = grab(ncal, ee)
                cur = _prep(im2)
                d, q = _shift(prev, cur)
                prev = cur
                notes.append("cal%d.%d q=%.2f d=(%.0f,%.0f)px" % (attempt, ax, q, d[0], d[1]))
                dn = float(np.hypot(*d))
                if q < 0.08 or not (0.3 * cs / pxb < dn < 1.3 * cs / pxb):
                    ok_c = False
                    break
                cols.append(d / cs)
            if ok_c:
                Sc = np.array(cols).T
                c0n, c1n = np.linalg.norm(Sc[:, 0]), np.linalg.norm(Sc[:, 1])
                cosang = abs(float(Sc[:, 0] @ Sc[:, 1])) / max(c0n * c1n, 1e-12)
                if 0.6 < c0n / max(c1n, 1e-12) < 1.67 and cosang < 0.5:
                    S = Sc
                    break
                notes.append("cal_not_orthogonal ratio %.2f cos %.2f" % (c0n / max(c1n, 1e-12), cosang))
        stage.absolute_move(StagePosition(x=p0[0] * 1e-9, y=p0[1] * 1e-9))
        if S is None:
            notes.append("axes_not_measured")
            return ret({"positions_nm": [], **info})
        U, _, Vt = np.linalg.svd(S)
        P = U @ Vt
        info["axes_matrix_P"] = np.round(P, 4).tolist()
        info["stage_scale"] = round(float(np.sqrt(abs(np.linalg.det(S)))) * pxb, 3)
        # --- 7. to the stage frame (relative to the centre of the view at the START magnification), clip to the region
        Xc = np.zeros(2)
        if reg_m is not None:
            Xc = reg_m[1] * (P.T @ reg_m[0])
            info["mag_offset_nm"] = [round(float(Xc[0]), 1), round(float(Xc[1]), 1)]
        else:
            notes.append("mag_offset_not_measured")
        dets = []
        for (cr, cc, dn, asp) in objs:
            q0 = np.array([cr - (n - 1) / 2.0, cc - (n - 1) / 2.0])
            X = -px * (P.T @ q0) - Xc
            if abs(X[0]) > half_nm or abs(X[1]) > half_nm:
                continue
            dets.append((X[0], X[1], dn, asp))
        info["ok"] = True
        info["n_found"] = len(dets)
        pos = [[round(p0[0] + d[0], 1), round(p0[1] + d[1], 1)] for d in dets]
        return ret({"positions_nm": pos, "diameters_nm": [round(d[2], 1) for d in dets],
                    "aspects": [round(d[3], 2) for d in dets], **info})
    except Exception as ex:
        notes.append("error " + repr(ex)[:160])
        return ret({"positions_nm": [], **info})
    finally:
        restore = {"aperture": "left alone" if (mech is None or mech_was_in) else "retract not done"}
        try:
            stage.absolute_move(StagePosition(x=p0[0] * 1e-9, y=p0[1] * 1e-9))
            pq = stage.position
            restore["stage_residual_nm"] = [round(float(pq.x) * 1e9 - p0[0], 1), round(float(pq.y) * 1e9 - p0[1], 1)]
        except Exception:
            restore["stage_residual_nm"] = "not verified"
        try:
            if mech is not None and not mech_was_in:
                mech.retract()
                restore["aperture"] = "retracted again, not re-centred (a retract / insert cycle can change its centring)"
        except Exception:
            restore["aperture"] = "retract failed"
        try:
            o.magnification.value = mag0
            restore["magnification_restored"] = bool(float(o.magnification.value.nominal) == float(mag0.nominal))
        except Exception:
            restore["magnification_restored"] = False
        try:
            o.intensity = int0
            restore["intensity_residual"] = round(float(o.intensity) - int0, 4)
        except Exception:
            restore["intensity_residual"] = "not verified"
        restore["not_touched"] = "defocus, stage z / tilt, beam tilt and shift"
        info["restore"] = restore
        for d_ in held:
            d_["restore"] = restore
