"""find_particles: mosaic of spread-beam TEM images around the start view, stitched by image registration, then
particle detection, sizing and selection by equivalent diameter and aspect ratio.

Physics / procedure
1. Frame. The answer is given in the frame "stage readout at the start + position in the image of the START view".
   Therefore all tiles are taken at the START magnification (no magnification change, so no magnification-dependent
   image offset can enter) and the first tile is the start view itself (no stage move). Every other tile is tied to it by
   image registration; the stage readout is used only to drive the moves.
2. Illumination. The start beam is converged (a small bright disc). C2 intensity is raised in steps until the whole
   field of view is evenly lit (edge / centre brightness >= 0.9). Particles are then dark on a flat bright background
   (mass-thickness / diffraction contrast). The intensity is restored at the end.
2b. Focus. These particles (10-120 nm oxide / metal) are weak phase objects: their visibility is the Fresnel edge
   fringe, whose strength grows with |defocus| and vanishes at the focus of minimum contrast (the same reason one
   focuses on amorphous carbon by minimum contrast). The start defocus is arbitrary (it may be close to that minimum, where
   the dark-fringe detector finds only ~20 % of the particles) and the defocus readback of 0 does not say where the focus is.
   So, with the flat beam, a short through-focus scan (FOCUS_SCAN_NM relative to the start setting, 1024 px, a third of
   the tile exposure) measures the band-pass (1-4 px) variance of the flat-fielded image; the variance of a weak phase
   object is quadratic in defocus, A + B (z - z0)^2, so a parabola through the scan gives the minimum-contrast focus z0. The
   defocus is then set to z0 + FOCUS_TARGET_NM (an under-focus of ~0.9 um, where the fringe is strong but still thin: the
   fringe width sqrt(lambda dz) is ~1.4 nm at 1 um and 300 kV). A failed fit (curvature <= 0 or a poor fit) leaves the
   start defocus and is reported. The image shift caused by a 1 um defocus change is tilt x dz ~ 0.3 mrad x 1 um = 0.3 nm,
   below a pixel, so the start-view frame is unchanged. The defocus is restored at the end.
3. Dose. Contrast of the weakly scattering particles is only a few 0.1 % against shot noise, so the exposure is set from a
   measured count rate such that every nm^2 receives the same number of counts (about 2e5 counts per 3 x 3 nm).
   The exposure does not depend on the pixel size. The image size is chosen so that the smallest wanted particle spans
   >= 6 pixels. A grid with >= 30 % overlap covers +-3 um plus a margin.
4. Stage moves. The stage does not reach the commanded position (the real shift is a fraction of the command, per axis
   and per move), so every move is a pure x or pure y step (a spiral from the centre), the achieved gain of each axis is
   measured by registration and used for the next move of that axis, and positions come only from registration. A
   single-axis move has a direction that is exact even when the gains of x and y differ, so the directions of the
   measured x and y image shifts give the rotation / mirror between image and stage axes: an orthogonal 2 x 2 matrix M
   (image px = M . stage nm / pixel; its determinant, i.e. the mirror, is measured, never assumed).
5. Registration. Dark-object maps (flat-fielded, band-passed, binned to ~5 nm) are cross-correlated over ALL shifts with
   normalisation by the overlapping area (global search, no prediction needed); score = normalised correlation. A link
   that scores < 0.35 or whose shift does not fit the commanded move is NOT trusted and not replaced by a guess made
   with unverified axes: the stage is sent to the half-way position, a new tile is taken there (overlap with the
   previous tile >= 65 %) and registered again; the move to the planned tile is then re-planned from that tile. Only if
   this also fails and both axes are already measured is the (measured, mirror-aware) axis matrix used as a fallback;
   otherwise tiling stops and the report says so.
6. Detection per tile. Flat field: the slowly varying illumination / film thickness is estimated with a particle-masked
   Gaussian of 600 nm, computed on an image binned to ~12 nm pixels and interpolated back. Smoothing on the particle
   scale (matched filter), seeds below -3 sigma (compact) / -3.8 sigma (elongated request) of the robust noise, region
   grown to half of the local depth; objects touching the tile edge are dropped. Detections whose peak depth is below
   1.5 x (compact) / 1.45 x (elongated) the seed threshold are discarded as noise: a noise blob only just crosses the
   seed threshold, a particle is typically much deeper (the number of dropped shallow detections is reported).
   Duplicates from overlapping tiles are merged.
   Outline detector (try 2; used for every compact request and for thin-rod requests whose lower size limit is < 25 nm).
   Looking at recorded tiles (1.47 nm/px, 3 s) showed that the particles are phase-contrast objects: a thin dark edge
   fringe around a grey interior, not dark blobs. The dark-blob detector then splits a cube into four thin dark streaks
   that mimic rods and misses weak-phase cubes. The outline detector smooths by 0.9 px, takes the pixels below -2.5
   robust sigmas, closes 1-px gaps (3 x 3 closing), fills the enclosed holes and measures the filled shape (area, second
   moments), so one particle is one object; fringes that do not close stay small fragments and fail the size window.
   Offline on one recorded tile of a 10-30 nm compact request this gave F1 ~0.7 (the blob detector 0.45 on the whole
   box); on a thin-rod request of 10-30 nm only ~0.4, i.e. that request type is improved but probably not solved (open
   rod ends do not close; the filled area is then biased). These figures are from ground-truth replays on the twin and
   are not a guarantee on other samples or contrast conditions. Window slack is small (0.9 / 1.15 compact; 0.95 / 1.3
   rods) because area and moments are those of the filled outline.
6b. Shape and closing gates on the outline path (try 2). A particle is a convex body, so its filled outline is nearly
   convex (solidity = area / convex-hull area >= ~0.75), while speckle clusters, chains of fragments and touching
   particles that were merged by the closing are ragged (solidity ~0.3-0.6). Rod requests reject objects with
   solidity below SOLIDITY_MIN = 0.7; compact requests only below 0.5 (offline, a 0.7-0.8 gate cost recall of large
   cubes whose fringe ring closes unevenly). Offline, on ONE recorded start-view tile per request (development replays on the
   twin, single tile, ~35-50 wanted particles each: a rough proxy, not a measurement of the final score) this raised
   the F1 of a 20-60 nm rod tile from 0.71 to 0.85 and of a 10-30 nm rod tile from 0.54 to 0.73; for a 10-30 nm rod
   tile 47 of the 57 wrong in-window objects sat on REAL but unwanted particles (not noise), which is why a contrast
   gate would not help and a shape / size gate does. The upper size limit of the outline window is 1.1 x hi for rods
   (was 1.3): on the same tile it removed another ~5 wrong objects and no wanted one (wanted rods measured <= 1.0 x
   hi). For large compact particles (lower limit >= 30 nm) the dark fringe ring is wide and has gaps, so with a 1-px
   closing most cubes stay as small fragments (only ~9 of ~43 wanted cubes of one tile landed in the size window);
   the closing radius is therefore CLOSE_FRAC x lower size limit (0.35 x 40 nm = 14 nm; one tile, proxy F1 0.30 ->
   0.53-0.6, and a full run with 12 nm gave F1 0.53 against 0.32 before; single-seed estimates, not proven, and
   the 20-60 nm compact request, which keeps the 3 x 3 closing, has not been re-measured). Thin and small objects keep the 3 x 3 closing because a wider
   closing merges neighbours (checked offline on the same tiles: 6-9 nm closing lowered the rod proxy F1).
7. Sizing is blur aware. A particle seen through a Gaussian of sigma s (the smoothing used for detection) has a
   half-depth contour whose size is ~ sqrt(D^2 + (1.65 s)^2) for small objects, so small compact objects are
   deconvolved in quadrature. Elongated objects (rods) are re-measured on a lightly smoothed (1 px) map inside their
   own detection region, because with the detection smoothing (up to 3 px) the width of a thin rod is not resolved.
   Equivalent diameter = diameter of the sphere of the same volume under the shape assumption that follows from the
   measured aspect ratio: aspect < 2.1 and area-diameter < 25 nm -> sphere; aspect < 2.1 and larger -> cube seen face
   on (eqd = (6/pi)^(1/3) side); aspect >= 2.1 -> cylinder with rounded view, eqd = (1.5 w^2 L)^(1/3). These
   shape assumptions are the usual ones for oxide powders (cubes, rods, small metal spheres) and are reported with
   the measured aspect and size so that a reader can check them; a different sample would need a different rule.
   Aspect from the second moments (rectangle: axis length = 1.1547 side). The size window is relaxed on the low side
   by the known blur / projection bias of half-depth contours, and on the high side by 10 %. The low-side factor
   depends on how well the size is resolved: rods 0.85 x lower limit; compact objects of 25 nm and larger 0.95 (the
   area-based cube size has no blur term); compact objects below 25 nm 0.70, because their size comes from a
   quadrature subtraction of the detection blur (1.65 sigma, 5 nm at 1.5 nm/px) from an area diameter of the same
   order, so a one-pixel error moves the result by 15-25 % (estimate from an offline replay of two seeds of the twin,
   not a property that was proven; on another instrument re-derive it from the blur term printed in the report).
8. Restored at the end: stage x / y (back to the start readout), C2 intensity and the defocus setting. Magnification,
   beam tilt/shift, image shift and stage tilt are never changed.

Ignored on purpose (estimates for a real instrument): image rotation between tiles is zero because the
magnification is not changed and the stage does not rotate the image (the rotation between image and stage axes IS
measured); specimen drift (< 0.05 nm/s expected after the stage settles) is far below a pixel during a 3 s exposure.
Particles are assumed to be fixed on the support (no movement between tiles). Beam damage: ~9-12 exposures of a few
seconds at spread-beam current density (about 2e4 counts per nm^2 per exposure, comparable to one ordinary survey image
of this specimen).

Reported (return value): the focus scan (variance per defocus, fitted minimum-contrast focus, the defocus set, fit
residual), illumination chosen and count rate, pixel size, exposure, tile offsets in pixels, every link's
score and measured step (commanded, achieved), stage gain per axis, the measured axis matrix and its determinant, the
number of weak links / retakes, number of deep detections, shallow detections dropped and returned objects, the median
size / aspect and a size histogram of the returned objects, and the fraction of the +-3 um box covered by the tiles.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
from skimage.segmentation import watershed
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Mosaic of spread-beam images at the start magnification, stitched by registration; returns the "
                        "particles whose equivalent diameter and aspect ratio match the request.",
         "parameters": {"size_nm": "[min, max] equivalent diameter (nm)", "aspect": "[min, max] length / width"}}

HALF_BOX_NM = 3000.0       # the task asks for particles within +-3 um of the start position
OVERSHOOT_NM = 100.0       # tiles must cover the box plus this margin
TARGET_COUNTS_3NM = 2.0e5  # counts per 3 x 3 nm area per exposure (noise ~ sqrt(6 / counts) ~ 0.55 %)
CUBE_EQD = (6.0 / math.pi) ** (1.0 / 3.0)   # volume-equivalent diameter of a cube / its side = 1.2407
SMOOTH_FRAC = 0.4        # detection smoothing sigma = SMOOTH_FRAC * smallest wanted size (matched filter)
SEED_K = 3.0               # detection seeds: smoothed contrast below -SEED_K robust sigmas
SEED_K_ELONG = 3.8         # same, when the request is for elongated objects only
DEPTH_FACTOR = 1.5         # a returned compact object must be this many times deeper than the seed threshold
DEPTH_FACTOR_ELONG = 1.45  # same for elongated requests
S_CAP = 3.0               # largest detection smoothing sigma (px)
OUTLINE_K = 2.5            # outline detector: fringe pixels are below -OUTLINE_K robust sigmas
OUTLINE_SMOOTH_PX = 0.9    # outline detector: smoothing sigma (px)
OUTLINE_MIN_LO_NM = 25.0   # rod requests whose lower size limit is >= this keep the dark-blob detector (it passed there)
SOLIDITY_MIN = 0.7         # outline path, rod requests: filled outlines less convex than this are not single particles
SOLIDITY_MIN_COMPACT = 0.5  # outline path, compact requests: mild gate (a stricter one cost recall of large cubes offline)
CLOSE_FRAC = 0.35          # outline path, compact requests with lo >= CLOSE_MIN_LO_NM: closing radius = CLOSE_FRAC * lo
CLOSE_MIN_LO_NM = 30.0
ROD_HI_OUTLINE = 1.1       # outline path, rods: upper size window factor
ROD_FRAC = 0.3            # contour level (fraction of the 90th-percentile depth) used to measure rods
LINK_MIN_SCORE = 0.35      # registration score below which a link is not trusted
FOCUS_SCAN_NM = (-900.0, -300.0, 300.0, 900.0, 1500.0)   # through-focus scan, relative to the start defocus setting
FOCUS_TARGET_NM = -900.0   # working defocus relative to the minimum-contrast focus (under-focus: strong thin dark fringes)
FOCUS_MAX_RESID = 0.25     # largest accepted rms residual of the parabola fit (fraction of the variance range)
STEP_MAX_FOV = 0.65        # largest single move (fraction of the field of view): >= 35 % overlap


# ------------------------------------------------------------------------------------------------ helpers
def _grab(m, n, t):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(n), float(t))
    return np.asarray(img.data, dtype=np.float64), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _binned(a, f):
    if f <= 1:
        return a
    h, w = a.shape
    return a[:h // f * f, :w // f * f].reshape(h // f, f, w // f, f).mean(axis=(1, 3))


def _flat(a, pix):
    """Relative contrast a / background - 1; the background ignores the dark particles. The background (smooth on
    600 nm) is computed on a copy binned to ~12 nm pixels and interpolated back."""
    a = np.asarray(a, dtype=np.float64)
    h, w = a.shape
    f = int(max(1, round(12.0 / pix)))
    ab = _binned(a, f)
    sg = 600.0 / (pix * f)
    bg = ndi.gaussian_filter(ab, sg, mode="nearest")
    c = ab / np.maximum(bg, 1e-9) - 1.0
    s = 1.4826 * np.median(np.abs(c - np.median(c))) + 1e-12
    wt = (ndi.gaussian_filter((c < -2.5 * s).astype(float), 3.0) < 0.02).astype(float)
    num = ndi.gaussian_filter(ab * wt, sg, mode="nearest")
    den = ndi.gaussian_filter(wt, sg, mode="nearest")
    bg2 = np.where(den > 0.05, num / np.maximum(den, 1e-9), bg)
    if f > 1:
        bg2 = ndi.zoom(bg2, f, order=1, mode="nearest")
        ph, pw = h - bg2.shape[0], w - bg2.shape[1]
        if ph > 0 or pw > 0:
            bg2 = np.pad(bg2, ((0, max(ph, 0)), (0, max(pw, 0))), mode="edge")
        bg2 = bg2[:h, :w]
    return a / np.maximum(bg2, 1e-9) - 1.0


def _regmap(a_binned, pix_b):
    """Dark-object map used for registration."""
    bg = ndi.gaussian_filter(a_binned, 15.0, mode="nearest")
    c = a_binned / np.maximum(bg, 1e-9) - 1.0
    bp = ndi.gaussian_filter(c, 1.0) - ndi.gaussian_filter(c, 6.0)       # band-pass: removes slow illumination
    s = 1.4826 * np.median(np.abs(bp - np.median(bp))) + 1e-12
    f = np.clip(-bp / s - 1.5, 0.0, 10.0)
    t = np.hanning(f.shape[0]) ** 0.25
    u = np.hanning(f.shape[1]) ** 0.25
    return f * np.outer(t, u)


def _ncc(ref, mov, rmin=0.0, rmax=1e9, dirs=None, cone_deg=35.0):
    """Normalised cross-correlation over all shifts (overlap-normalised). Returns (dx, dy, score): a feature at x in
    `mov` appears at x + (dx, dy) in `ref`. Only shifts with rmin <= |shift| <= rmax (and, if given, within a cone
    around one of the unit vectors `dirs`) are considered: a stage move always moves the field, so the zero-shift
    peak of the detector's fixed pattern is excluded. Sub-pixel by a parabola through the peak."""
    h, w = ref.shape
    hh, ww = 2 * h, 2 * w
    r = ref - ref.mean()
    mv = mov - mov.mean()
    rp = np.zeros((hh, ww))
    mp = np.zeros((hh, ww))
    on = np.zeros((hh, ww))
    rp[:h, :w] = r
    mp[:h, :w] = mv
    on[:h, :w] = 1.0
    F = np.fft.rfft2
    Fr, Fm, Fo = F(rp), F(mp), F(on)
    Fr2, Fm2 = F(rp ** 2), F(mp ** 2)

    def inv(x):
        return np.fft.irfft2(x, s=(hh, ww))
    cc = inv(Fr * np.conj(Fm))
    n = inv(Fo * np.conj(Fo))
    sr = inv(Fr * np.conj(Fo))
    sm_ = inv(Fo * np.conj(Fm))
    rr = inv(Fr2 * np.conj(Fo))
    mm = inv(Fo * np.conj(Fm2))
    nn = np.maximum(n, 1.0)
    num = cc - sr * sm_ / nn
    den = np.sqrt(np.maximum(rr - sr ** 2 / nn, 1e-9) * np.maximum(mm - sm_ ** 2 / nn, 1e-9))
    ncc = num / den
    ncc[n < 0.2 * h * w] = -1.0
    sy = np.where(np.arange(hh) < hh // 2, np.arange(hh), np.arange(hh) - hh).astype(float)
    sx = np.where(np.arange(ww) < ww // 2, np.arange(ww), np.arange(ww) - ww).astype(float)
    gx, gy = np.meshgrid(sx, sy)
    rad = np.hypot(gx, gy)
    valid = (rad >= rmin) & (rad <= rmax)
    if dirs:
        cosmin = math.cos(math.radians(cone_deg))
        ang_ok = np.zeros_like(valid)
        for d in dirs:
            ang_ok |= (gx * d[0] + gy * d[1]) >= cosmin * np.maximum(rad, 1e-9)
        valid &= ang_ok
    ncc[~valid] = -1.0
    iy, ix = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
    score = float(ncc[iy, ix])

    def refine(v_m, v_0, v_p):
        d = v_m - 2.0 * v_0 + v_p
        return 0.0 if abs(d) < 1e-12 else float(np.clip(0.5 * (v_m - v_p) / d, -0.5, 0.5))
    fx = refine(ncc[iy, (ix - 1) % ww], ncc[iy, ix], ncc[iy, (ix + 1) % ww])
    fy = refine(ncc[(iy - 1) % hh, ix], ncc[iy, ix], ncc[(iy + 1) % hh, ix])
    dy = (iy if iy < hh // 2 else iy - hh) + fy
    dx = (ix if ix < ww // 2 else ix - ww) + fx
    return float(dx), float(dy), score


# ------------------------------------------------------------------------------------------------ detection
def _detect(img, pix, lo_nm, k_sig=None):
    """Dark objects -> list of dicts: centre (px), area (px), second-moment axes (px), edge distance (px). For
    elongated objects the axes are re-measured on a lightly smoothed map (keys major1, minor1)."""
    n0, n1 = img.shape
    c = _flat(img, pix)
    # smoothing on the scale of the smallest wanted object (matched filter): the contrast of the weakly scattering
    # particles is a few 0.1 %, so the signal-to-noise ratio grows with the averaged area
    s_px = float(np.clip(SMOOTH_FRAC * lo_nm / pix, 0.8, S_CAP))
    sm = ndi.gaussian_filter(c, s_px)
    sig = 1.4826 * np.median(np.abs(sm - np.median(sm))) + 1e-12
    seed = sm < -(SEED_K if k_sig is None else k_sig) * sig
    lab0 = label(seed)
    if lab0.max() == 0:
        return [], s_px
    depth = ndi.maximum(-sm, lab0, index=np.arange(1, lab0.max() + 1))
    loose = sm < -2.0 * sig
    lab1 = watershed(sm, markers=lab0, mask=loose | seed)
    dmap = np.zeros(lab0.max() + 1)
    dmap[1:] = depth
    mask = (-sm > np.maximum(0.5 * dmap[lab1], 2.0 * sig)) & (lab1 > 0)
    lab = label(mask)
    if lab.max() == 0:
        return [], s_px
    dmax = ndi.maximum(-sm, lab, index=np.arange(1, lab.max() + 1))
    out = []
    for r in regionprops(lab):
        if r.area < 4:
            continue
        r0, c0, r1, c1 = r.bbox
        edge = min(r0, c0, n0 - r1, n1 - c1)
        cy, cx = r.centroid
        o = {"x": float(cx), "y": float(cy), "area": float(r.area), "major": float(r.axis_major_length),
             "minor": float(r.axis_minor_length), "edge": float(edge), "depth": float(dmax[r.label - 1] / sig)}
        if o["major"] > 1.6 * max(o["minor"], 1e-6) and s_px > 1.0:
            # elongated: width is not resolved at the detection smoothing -> re-measure at 1 px smoothing
            pad = int(math.ceil(2.0 * s_px)) + 2
            a0, b0 = max(r0 - pad, 0), max(c0 - pad, 0)
            a1, b1 = min(r1 + pad, n0), min(c1 + pad, n1)
            patch = ndi.gaussian_filter(c[a0:a1, b0:b1], 1.0)
            reg = ndi.binary_dilation(lab[a0:a1, b0:b1] == r.label, iterations=2)
            d1 = -patch
            vals = d1[reg]
            if vals.size >= 6:
                ref = float(np.percentile(vals, 90))
                m2 = (d1 > ROD_FRAC * ref) & reg
                l2 = label(m2)
                if l2.max() > 0:
                    cnt = np.bincount(l2.ravel())
                    cnt[0] = 0
                    big = int(np.argmax(cnt))
                    rp = regionprops((l2 == big).astype(np.uint8))[0]
                    if rp.area >= 4:
                        o["major1"] = float(rp.axis_major_length)
                        o["minor1"] = float(rp.axis_minor_length)
                        o["area1"] = float(rp.area)
        out.append(o)
    return out, s_px


def _detect_outline(img, pix, close_nm=0.0):
    """Outline detector for phase-contrast objects. Small oxide / metal particles in a spread-beam image are not dark
    blobs: each shows a thin dark edge fringe (Fresnel / diffraction fringe at the particle boundary) around a grey
    interior. A dark-blob detector breaks a cube into four thin streaks that mimic rods. Here the dark fringe
    (1 px smoothing, below -OUTLINE_K robust sigmas of the flat-fielded image) is closed with a 3 x 3 closing and the
    enclosed holes are filled, so that one object = one particle; its area and second moments are those of the filled
    shape. Open fringes stay thin fragments (small, they fail the size test). Returns list of dicts."""
    n0, n1 = img.shape
    c = _flat(img, pix)
    g = ndi.gaussian_filter(c, OUTLINE_SMOOTH_PX)
    sig = 1.4826 * np.median(np.abs(g - np.median(g))) + 1e-12
    mask = g < -OUTLINE_K * sig
    rad = close_nm / pix
    if rad <= 1.5:
        struct = np.ones((3, 3), dtype=bool)
    else:
        ri = int(round(rad))
        yy, xx = np.mgrid[-ri:ri + 1, -ri:ri + 1]
        struct = (yy ** 2 + xx ** 2) <= rad * rad
    mask = ndi.binary_closing(mask, structure=struct, iterations=1)
    filled = ndi.binary_fill_holes(mask)
    lab = label(filled)
    out = []
    if lab.max() == 0:
        return out
    for r in regionprops(lab):
        if r.area < 6:
            continue
        r0, c0, r1, c1 = r.bbox
        cy, cx = r.centroid
        out.append({"x": float(cx), "y": float(cy), "area": float(r.area), "major": float(r.axis_major_length),
                    "minor": float(r.axis_minor_length), "edge": float(min(r0, c0, n0 - r1, n1 - c1)),
                    "depth": 1e3, "filled": True, "solidity": float(r.solidity)})
    return out


def _size_outline(o, pix):
    """Equivalent diameter (nm) and aspect of a filled outline object (area and moments of the filled shape)."""
    L = o["major"] / 1.1547 * pix
    w = max(o["minor"] / 1.1547 * pix, 1e-6)
    asp = max(L / w, 1.0)
    if asp < 2.1:
        d_area = math.sqrt(4.0 * o["area"] * pix * pix / math.pi)
        if d_area < 25.0:
            return d_area, asp                                   # small: sphere-like
        return CUBE_EQD * math.sqrt(o["area"]) * pix, asp         # cube seen face-on
    return (1.5 * w * w * L) ** (1.0 / 3.0), asp                  # rod (cylinder, rounded view)


def _size(o, pix, s_px):
    """Equivalent diameter (nm) and aspect of a detected object."""
    if o.get("filled"):
        return _size_outline(o, pix)
    if "major1" in o:
        L1 = o["major1"] / 1.1547 * pix
        w1 = max(o["minor1"] / 1.1547 * pix, 1e-6)
        if L1 / w1 >= 2.1:
            return (1.5 * w1 * w1 * L1) ** (1.0 / 3.0), L1 / w1
    L = o["major"] / 1.1547 * pix
    w = max(o["minor"] / 1.1547 * pix, 1e-6)
    asp = max(L / w, 1.0)
    d_area = math.sqrt(4.0 * o["area"] * pix * pix / math.pi)
    if asp < 2.1:
        if d_area < 25.0:
            blur = 1.65 * s_px * pix
            return math.sqrt(max(d_area ** 2 - blur ** 2, 0.25 * d_area ** 2)), asp      # small: sphere-like
        return CUBE_EQD * math.sqrt(o["area"]) * pix, asp
    blur = 2.355 * s_px * pix
    wc = math.sqrt(max(w * w - blur * blur, (0.35 * w) ** 2))
    return (1.5 * wc * wc * L) ** (1.0 / 3.0), L / max(wc, 1e-6)


def _band_var(a, pix):
    """Variance of the band-passed (1-4 px) flat-fielded image: the contrast of the weak phase objects and of the film
    grain, which has a minimum at the minimum-contrast focus (the shot-noise part is the same for every image)."""
    c = _flat(a, pix)
    bp = ndi.gaussian_filter(c, 1.0) - ndi.gaussian_filter(c, 4.0)
    core = bp[16:-16, 16:-16]
    return float(np.var(core))


def _focus_scan(m, ftem, z_start, t):
    """Through-focus scan -> parabola -> defocus setting at FOCUS_TARGET_NM from the minimum-contrast focus. Leaves the
    defocus at the working value (or at z_start if the fit fails). Returns a dict for the report."""
    out = {"n_img": 0}
    try:
        zs, vs = [], []
        for dz in FOCUS_SCAN_NM:
            ftem.defocus = z_start + dz * 1e-9
            a, p = _grab(m, 1024, t)
            out["n_img"] += 1
            zs.append(float(dz))
            vs.append(_band_var(a, p))
        zz = np.array(zs) / 1000.0
        vv = np.array(vs)
        rng = float(vv.max() - vv.min())
        co = np.polyfit(zz, vv, 2)
        resid = float(np.std(vv - np.polyval(co, zz)) / max(rng, 1e-18))
        out["focus_scan"] = [[z, float("%.4g" % v)] for z, v in zip(zs, vs)]
        out["focus_fit_resid"] = round(resid, 3)
        if co[0] <= 0.0 or resid > FOCUS_MAX_RESID:
            out["focus_failed"] = True
            ftem.defocus = z_start
            return out
        vertex = float(-co[1] / (2.0 * co[0]) * 1000.0)
        vc = float(np.clip(vertex, min(zs) - 500.0, max(zs) + 500.0))
        if abs(vc - vertex) > 1e-6:
            out["focus_vertex_clipped"] = True
        target = vc + FOCUS_TARGET_NM
        ftem.defocus = z_start + target * 1e-9
        out["focus_min_contrast_dz_nm"] = round(vertex, 1)
        out["focus_set_dz_nm"] = round(target, 1)
    except Exception as ex:
        out["focus_failed"] = True
        out["focus_error"] = repr(ex)
        try:
            ftem.defocus = z_start
        except Exception:
            pass
    return out


def _spiral(k):
    pts = [(0, 0)]
    x = y = 0
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    step, d = 1, 0
    while len(pts) < (2 * k + 1) ** 2:
        for _ in range(2):
            dx, dy = dirs[d % 4]
            for _ in range(step):
                x += dx
                y += dy
                if abs(x) <= k and abs(y) <= k:
                    pts.append((x, y))
            d += 1
        step += 1
    return pts


def _unit_mean(vs):
    u = np.sum([np.asarray(d, dtype=float) / math.hypot(d[0], d[1]) for d in vs], axis=0)
    return u / max(math.hypot(u[0], u[1]), 1e-12)


def _axes(dirs):
    """Orthogonal image<-stage matrix (image px = M . stage nm / pixel) from the directions of the measured pure x and
    pure y steps; the mirror (determinant) follows from them. Returns (M, det, angle_x, angle_x_from_y) or None."""
    if not dirs["x"] or not dirs["y"]:
        return None
    u = _unit_mean(dirs["x"])
    v = _unit_mean(dirs["y"])
    s = 1.0 if (u[0] * v[1] - u[1] * v[0]) > 0 else -1.0
    u2 = s * np.array([v[1], -v[0]])                    # x axis implied by the y axis
    uu = u + u2
    uu = uu / math.hypot(uu[0], uu[1])
    vv = s * np.array([-uu[1], uu[0]])
    Mm = np.array([[uu[0], vv[0]], [uu[1], vv[1]]])
    return Mm, s, math.degrees(math.atan2(u[1], u[0])), math.degrees(math.atan2(u2[1], u2[0]))


# --------------------------------------------------------------------------------------------------- run
def run(microscope, size_nm=(10.0, 30.0), aspect=(1.0, 1.6), **params):
    m = microscope
    log = {}
    lo, hi = float(size_nm[0]), float(size_nm[1])
    amin, amax = float(aspect[0]), float(aspect[1])
    stage = m.specimen.stage
    p_start = stage.position
    x0n, y0n = p_start.x * 1e9, p_start.y * 1e9
    inten0 = m.optics.intensity
    try:
        foc0 = float(m.optics.focusing.tem.defocus)
    except Exception:
        foc0 = None
    st = {"n_img": 0}
    result = {"positions_nm": []}
    try:
        # 1. illumination: spread the beam until the field of view is evenly lit --------------------------------
        chosen, ratio_log = None, []
        for di in (0.03, 0.06, 0.09, 0.12, 0.16, 0.20, 0.26, 0.32, 0.40):
            v = float(min(max(inten0 + di, 0.02), 0.98))
            m.optics.intensity = v
            a, p_t = _grab(m, 256, 0.1)
            st["n_img"] += 1
            nt = a.shape[0]
            q = max(4, nt // 16)
            ends = (0, nt - q)
            mids = (nt // 2 - q // 2,)
            pts = [(r, c) for r in ends + mids for c in ends + mids if (r, c) != (mids[0], mids[0])]
            vals = [float(np.median(a[r:r + q, c:c + q])) for r, c in pts]
            cen = float(np.median(a[nt // 2 - q:nt // 2 + q, nt // 2 - q:nt // 2 + q]))
            # the whole field (corners included) must be lit evenly: no dark corner (disc edge) and no bright rim
            ratio = min(vals) / max(cen, 1e-9)
            rim = max(vals) / max(cen, 1e-9)
            ratio_log.append([round(ratio, 3), round(rim, 3)])
            if ratio >= 0.9 and rim <= 1.1 and cen > 0:
                chosen = (v, cen / (0.1 * p_t * p_t))   # counts per nm^2 per second
                break
        log["edge_centre_ratios"] = ratio_log
        if chosen is None:
            log["illumination_failed"] = True
            return dict(result, **log)
        m.optics.intensity = chosen[0]
        rate = chosen[1]
        log["intensity"] = chosen[0]
        log["counts_per_nm2_s"] = round(rate, 1)

        # 2. image size, exposure, grid ------------------------------------------------------------------------
        _, p512 = _grab(m, 512, 0.05)
        st["n_img"] += 1
        p1024 = p512 * 0.5
        n_px = 1024
        for cand in (512, 1024, 2048):
            if p1024 * 1024.0 / cand <= lo / 6.0:
                n_px = cand
                break
        else:
            n_px = 2048
        n_px = max(n_px, 1024)
        pix = p1024 * 1024.0 / n_px
        texp = float(np.clip((TARGET_COUNTS_3NM / 9.0) / max(rate, 1e-9), 0.3, 8.0))
        fov = pix * n_px
        k = max(1, int(math.ceil((2 * (HALF_BOX_NM + OVERSHOOT_NM + 300.0) - fov) / (2 * 0.7 * fov))))
        span_c = (2 * (HALF_BOX_NM + OVERSHOOT_NM + 300.0) - fov) / (2.0 * k)    # tile spacing (true nm)
        log.update({"pixel_nm": pix, "image_px": n_px, "exposure_s": texp, "grid_half": k,
                    "tile_spacing_nm": round(span_c, 1), "fov_nm": round(fov, 1)})

        # 2b. focus: minimum-contrast focus from a short through-focus scan, then a fixed under-focus -----------
        if foc0 is not None:
            res_f = _focus_scan(m, m.optics.focusing.tem, foc0, max(0.3, texp / 3.0))
            st["n_img"] += res_f.pop("n_img", 0)
            log.update(res_f)
        else:
            log["focus_failed"] = True

        # 3. spiral of tiles ------------------------------------------------------------------------------------
        fb = max(1, int(round(5.0 / pix)))
        order = _spiral(k)
        gains = {"x": [], "y": []}
        dirs = {"x": [], "y": []}
        scores = []
        steps_log = []
        cur = np.array([0.0, 0.0])                          # achieved position in specimen nm (from step lengths)
        img0, pp = _grab(m, n_px, texp)
        st["n_img"] += 1
        pix = pp
        tiles = [{"off": np.zeros(2), "img": img0, "rm": _regmap(_binned(img0, fb), pix * fb),
                  "xr": p_start.x * 1e9, "yr": p_start.y * 1e9}]
        stop = False

        def one_link(ax, dlt, prev):
            """Move the stage from the readout of tile `prev` by dlt (specimen nm, expected) along one axis, take a
            tile and register it against `prev`. Returns (tile or None, info)."""
            sgn = 1.0 if dlt > 0 else -1.0
            if gains[ax]:
                g = float(np.mean(gains[ax]))
            elif gains["x" if ax == "y" else "y"]:
                g = float(np.mean(gains["x" if ax == "y" else "y"]))
            else:
                g = 1.0
            g = float(np.clip(g, 0.3, 1.5))
            cmd = dlt / g
            xr, yr = prev["xr"], prev["yr"]
            if ax == "x":
                xr += cmd
                stage.absolute_move(StagePosition(x=xr * 1e-9))
            else:
                yr += cmd
                stage.absolute_move(StagePosition(y=yr * 1e-9))
            img, _p = _grab(m, n_px, texp)
            st["n_img"] += 1
            rm = _regmap(_binned(img, fb), pix * fb)
            expect = None
            if dirs[ax]:
                expect = [sgn * _unit_mean(dirs[ax])]
            elif ax == "y" and dirs["x"]:
                e = _unit_mean(dirs["x"])
                expect = [sgn * np.array([-e[1], e[0]]), sgn * np.array([e[1], -e[0]])]   # both mirror senses
            rmin = 0.35 * abs(cmd) / (pix * fb)
            rmax = 1.35 * abs(cmd) / (pix * fb)
            dx, dy, sc = _ncc(prev["rm"], rm, rmin, rmax, expect)
            dx *= fb
            dy *= fb
            mag = math.hypot(dx, dy) * pix
            ok = sc >= LINK_MIN_SCORE and 0.3 * abs(cmd) <= mag <= 1.35 * abs(cmd)
            scores.append(round(sc, 3))
            steps_log.append([ax, round(cmd, 1), round(dx, 1), round(dy, 1), round(sc, 3), bool(ok)])
            tile = {"off": prev["off"] + np.array([dx, dy]), "img": img, "rm": rm, "xr": xr, "yr": yr}
            return tile, {"ok": ok, "dx": dx, "dy": dy, "mag": mag, "cmd": cmd, "sgn": sgn}

        def accept(ax, dlt, info):
            gains[ax].append(info["mag"] / abs(info["cmd"]))
            dirs[ax].append(info["sgn"] * np.array([info["dx"], info["dy"]]))
            cur[0 if ax == "x" else 1] += math.copysign(info["mag"], dlt)

        for idx in range(1, len(order)):
            if stop:
                break
            ix, iy = order[idx]
            ax = "x" if iy == order[idx - 1][1] else "y"
            target = (ix if ax == "x" else iy) * span_c
            for attempt in range(4):
                prev = tiles[-1]
                remaining = target - cur[0 if ax == "x" else 1]
                if abs(remaining) < 0.12 * fov:
                    break                                   # close enough to the planned tile centre
                dlt = float(np.clip(remaining, -STEP_MAX_FOV * fov, STEP_MAX_FOV * fov))
                tile, info = one_link(ax, dlt, prev)
                if info["ok"]:
                    accept(ax, dlt, info)
                    tiles.append(tile)
                    if abs(target - cur[0 if ax == "x" else 1]) < 0.12 * fov:
                        break
                    continue
                # weak link: retake half-way (>= 65 % overlap with the previous tile) and register again
                log["weak_link"] = log.get("weak_link", 0) + 1
                tile, info = one_link(ax, 0.5 * dlt, prev)
                if info["ok"]:
                    accept(ax, 0.5 * dlt, info)
                    tiles.append(tile)
                    log["retaken"] = log.get("retaken", 0) + 1
                    continue
                Mfb = _axes(dirs)
                if Mfb is None:
                    log["axes_failed"] = True
                    stop = True
                    break
                est = Mfb[0] @ np.array([0.5 * dlt if ax == "x" else 0.0, 0.5 * dlt if ax == "y" else 0.0]) / pix
                tile["off"] = prev["off"] + est
                cur[0 if ax == "x" else 1] += 0.5 * dlt
                tiles.append(tile)
                log["fallback_links"] = log.get("fallback_links", 0) + 1
            if stop:
                break
        log["scores"] = scores
        log["steps"] = steps_log
        log["gains_x"] = [round(v, 3) for v in gains["x"]]
        log["gains_y"] = [round(v, 3) for v in gains["y"]]

        # 4. axes: orthogonal matrix from the directions of the pure x and y steps ------------------------------
        ax_res = _axes(dirs)
        if ax_res is None:
            log["axes_failed"] = True
            log["n_images"] = st["n_img"]
            return dict(result, **log)
        Mm, sdet, ang_u, ang_u2 = ax_res
        log["axes_det"] = sdet
        log["axes_x_angle_deg"] = round(ang_u, 2)
        log["axes_x_from_y_angle_deg"] = round(ang_u2, 2)
        log["image_to_stage"] = [[round(float(t), 4) for t in row] for row in Mm.T]

        # 5. detect, place in the start frame, merge duplicates --------------------------------------------------
        centre = (tiles[0]["img"].shape[0] - 1) / 2.0
        dets = []
        min_d = max(lo * 0.8, 3.0)
        # compact particles can have weak (orientation dependent) contrast -> sensitive threshold; when only
        # elongated objects are wanted, noise streaks mimic them, so the threshold is strict
        elong = amax >= 2.1
        k_det = SEED_K_ELONG if elong else SEED_K
        depth_min = k_det * (DEPTH_FACTOR_ELONG if elong else DEPTH_FACTOR)
        # fringe-outline objects (phase contrast): used for all compact requests and for thin-rod requests of small
        # particles; the dark-blob detector is kept for rods of >= 25 nm (known to work there)
        use_outline = (not elong) or (lo < OUTLINE_MIN_LO_NM)
        log["detector"] = "outline" if use_outline else "blob"
        if use_outline:
            # the filled outline has area / moments of the particle itself, so the window needs little slack
            lo_f, hi_f = (0.95, ROD_HI_OUTLINE) if elong else (0.9, 1.15)
            a_lo_f, a_hi_f = (0.7, 1.3) if elong else (0.85, 1.15)
        else:
            hi_f, a_lo_f, a_hi_f = 1.1, 0.7, 1.3
            lo_f = 0.85
        close_nm = CLOSE_FRAC * lo if (use_outline and not elong and lo >= CLOSE_MIN_LO_NM) else 0.0
        log["closing_nm"] = round(close_nm, 1)
        log["upper_window_factor"] = hi_f
        log["lower_window_factor"] = lo_f
        log["seed_threshold_sigma"] = k_det
        log["depth_min_sigma"] = round(depth_min, 2)
        for t in tiles:
            if use_outline:
                ds, s_px = _detect_outline(t["img"], pix, close_nm), 0.0
            else:
                ds, s_px = _detect(t["img"], pix, min_d, k_det)
            for o in ds:
                q = np.array([o["x"] - centre, o["y"] - centre]) + t["off"]
                o["pos"] = pix * (Mm.T @ q)
                o["s_px"] = s_px
                dets.append(o)
            t["img"] = None
        dets.sort(key=lambda o: -o["edge"])
        kept = []
        n_shallow = 0
        n_ragged = 0
        for o in dets:
            if o["edge"] <= 1:
                continue
            if o["depth"] < depth_min:
                n_shallow += 1
                continue
            if o.get("filled") and o.get("solidity", 1.0) < (SOLIDITY_MIN if elong else SOLIDITY_MIN_COMPACT):
                n_ragged += 1
                continue
            o["eqd"], o["asp"] = _size(o, pix, o["s_px"])
            dup = False
            for kk in kept:
                r = max(6.0, 0.5 * min(o["eqd"], kk["eqd"]))
                if abs(o["pos"][0] - kk["pos"][0]) < r and abs(o["pos"][1] - kk["pos"][1]) < r and \
                        math.hypot(*(o["pos"] - kk["pos"])) < r:
                    dup = True
                    break
            if not dup:
                kept.append(o)
        out = []
        sizes = []
        for o in kept:
            if abs(o["pos"][0]) > HALF_BOX_NM or abs(o["pos"][1]) > HALF_BOX_NM:
                continue
            # measured sizes carry a bias from blur and from the projected profile (the half-depth contour of a
            # blurred small object is smaller than the object), so the lower edge is relaxed a little
            if not (lo_f * lo <= o["eqd"] <= hi_f * hi):
                continue
            if not (a_lo_f * amin <= o["asp"] <= a_hi_f * amax):
                continue
            out.append([float(x0n + o["pos"][0]), float(y0n + o["pos"][1])])
            sizes.append([float(o["eqd"]), float(o["asp"])])
        result = {"positions_nm": out}
        log["n_detected_deep"] = len(kept)
        log["n_shallow_dropped"] = n_shallow
        log["n_ragged_rejected"] = n_ragged
        log["solidity_min"] = SOLIDITY_MIN if elong else SOLIDITY_MIN_COMPACT
        log["n_returned"] = len(out)
        if sizes:
            sa = np.array(sizes)
            log["returned_eqd_aspect_median"] = [float(np.median(sa[:, 0])), float(np.median(sa[:, 1]))]
            log["returned_eqd_hist"] = [int(v) for v in np.histogram(sa[:, 0], bins=[0, 0.9 * lo, lo, 1.5 * lo, 2 * lo, 1e9])[0]]
        else:
            log["returned_eqd_aspect_median"] = None
        log["tile_offsets_px"] = [[round(float(t["off"][0]), 1), round(float(t["off"][1]), 1)] for t in tiles]
        # covered fraction of the +-3 um box by the placed tiles (own check, in the start frame)
        try:
            gx = np.linspace(-HALF_BOX_NM, HALF_BOX_NM, 41)
            cov = np.zeros((41, 41), dtype=bool)
            ctr = (tiles[0]["rm"].shape[0] * fb - 1) / 2.0
            for t in tiles:
                c_st = pix * (Mm.T @ t["off"])
                # exact inverse mapping of grid points (stage frame) into the tile image
                for ia, xg in enumerate(gx):
                    for ib, yg in enumerate(gx):
                        q = (Mm @ (np.array([xg, yg]) - c_st)) / pix
                        if abs(q[0]) <= ctr and abs(q[1]) <= ctr:
                            cov[ib, ia] = True
            log["box_covered_fraction"] = round(float(cov.mean()), 3)
        except Exception as ex:
            log["coverage_error"] = repr(ex)
    except Exception as ex:                                                  # report, never stop on an exception
        log["error"] = repr(ex)
    finally:
        try:
            m.optics.intensity = inten0
            if foc0 is not None:
                ftem = m.optics.focusing.tem
                ftem.defocus = foc0
                for _ in range(2):
                    err_nm = (float(ftem.defocus) - foc0) * 1e9
                    log["defocus_restore_residual_nm"] = round(err_nm, 3)
                    if abs(err_nm) < 0.2:
                        break
                    ftem.defocus = foc0 - err_nm * 1e-9
            stage.absolute_move(StagePosition(x=p_start.x, y=p_start.y))
        except Exception as ex:
            log["restore_error"] = repr(ex)
    log["n_images"] = st["n_img"]
    return dict(result, **log)
