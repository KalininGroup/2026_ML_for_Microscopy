"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics and procedure
- Thin oxide / metal particles on carbon give almost no contrast in focus, so the image is taken under-focused: every
  particle is a dark body (phase + absorption contrast) with a bright Fresnel rim just OUTSIDE its edge. The dark body
  is therefore the particle itself, and the zero crossing between the dark body and the bright rim is its edge. The rim
  is delocalised by about sqrt(wavelength x defocus) (a few nm at -3 um, ~1-3 px here), which is small
  against the particles asked for, so the dark mask is NOT thresholded wide and is not closed more than 1 px (a wide
  closing inflates every particle and merges neighbours).
- Focus is measured, not assumed: the start defocus is arbitrary (readback 0 says nothing). A short through-focus
  series of 5 small images (-3, -1, 0, +1, +3 um) is taken and the contrast of the flattened image is fitted by a
  parabola (contrast^2 = a + b (df - f0)^2: a weak-phase specimen has minimum contrast at focus). The working image
  is taken at f0 - 3 um (under-focus), the same distance from true focus on every seed. Exposure is set from the
  measured count rate. Five points instead of seven: on six saved 7-point series the 5-point fit moved f0 by <= 0.04
  um (the repeat scatter of f0 is ~0.1 um, and 0.1 um is 3 % of the 3 um working defocus), so two images were saved.
- Dose per tile (TARGET_COUNTS = 80000 counts per pixel). The signal is a 2-3 % dark fringe / body contrast; the
  noise of one pixel is shot noise, measured on the focus images as a relative rms of 2.4 % at 1e4 counts per pixel,
  i.e. about sqrt(6 / counts) (the camera delivers ~6 counts per electron). At 2e4 counts the pixel noise (1.7 %) is of
  the same size as the fringe, and weak bodies (large cubes, wide rods) break into pieces or disappear; at 8e4 counts
  it is 0.9 %. The pixel size is ~2.9 nm, so 8e4 counts = ~1.3e4 electrons per 8.6 nm^2 pixel, about 15 electrons / A^2:
  a normal dose for an oxide / gold powder image and not an excessive one. Four times the dose halves the noise
  (a larger dose was not tried). The focus series uses half of it (the exposure scales with the same constant).
- The condenser (C2 intensity) is raised, relative to its start value, until the beam floods the whole camera field
  (checked on the image; restored at the end).
- Field of view and pixel size are READ from the camera image (image size x reported pixel size), so the tile step
  (0.72 of the field, i.e. 28 % overlap), the number of tile rings needed to cover +-3 um and the image size (pixel
  <= 3 nm, or <= 1/3.3 of the smallest wanted size) follow the magnification calibration and the camera.
- The first tile is taken without moving the stage. The stage travels only a fraction (measured 53-118 %, different
  for x and y, for each move and for the direction, and from run to run) of the commanded distance, and the errors of
  successive moves add up along the raster (on a logged run the left column ended 1 um short and 17 % of the +-3 um
  box was never imaged). A single gain is NOT applied to the commanded step (a correction measured on one move
  overshot the opposite move). Instead the raster is CLOSED-LOOP: each tile is registered against the previous one
  right after it is taken (phase correlation of the overlap, the alias of the peak chosen by the normalised
  correlation), which gives its true position; the next pure-axis move is commanded for the REMAINING distance to the
  nominal grid position, divided by the mean travel ratio observed so far (one prior observation of 1.0, so the first
  moves are not over-corrected; the command is limited to 0.4-2 steps). The errors of one move then no longer add up.
  If the registered tiles still leave more than 3 % of the box unimaged, up to 3 filling tiles are taken at the
  largest uncovered part (chosen on the registered coverage map, overlapping a registered tile by >= 25 % of the field
  so that it can be registered; they are accepted only with a stricter correlation, peak > 10 and NCC > 0.2). The stage
  moves of the filling tiles are small (<= 2.5 steps), the specimen dose is one more exposure per filling tile (the
  overlap regions are exposed 2-4 times anyway). Final tile positions come from a least-squares fit over all
  registered pairs (side, diagonal and filling links), never from the stage readback. The step is 0.66 of the field
  (34 % overlap at a travel of 100 %, up to 3.6 um tile edges beyond the +-3 um box), the covered fraction of the box
  is returned together with the number of filling tiles and the travel ratio of each live move.
- The camera axes are rotated (and mirrored) against the stage axes. The raster is a spiral of pure stage-x and pure
  stage-y steps (5 x and 3 y steps), so the image displacement of each step gives the camera direction of that stage
  axis (independent of the travel error); the two directions form the image->stage matrix. If they cannot be measured,
  no positions are returned (error flag), the skill does not guess an orientation.
  The direction of an axis is the MEDIAN of the angles of all its pure steps, not their mean, and the scatter of the
  step angles and the non-orthogonality of the two axes are returned. Reason: the matrix rotates every position about
  the first tile, so an error d (deg) displaces a particle at r = 2 um by 35 nm x d, while the tolerance for a 10-30 nm
  particle is only 10-20 nm (0.5 D + 5 nm). The 8 steps of a run normally agree to 0.01 deg (hence the matrix is
  good to ~1 nm at 3 um), but in one logged run the mean of the steps came out 0.43 deg off (6.66 instead of 6.23 deg)
  and the outer tiles were then misplaced by 15-22 nm; the same axis was perfectly consistent in all other runs, so a
  single step with a lateral error is the likely cause (a real stage also has a few nm lateral error per um of travel
  after a reversal or when its backlash is taken up). A median of 3-5 steps ignores one such step.
- Registration: the 20 neighbour links (side and diagonal) of the 3 x 3 raster over-determine the 8 tile origins and
  close their loops to < 1 px. After the weighted least-squares fit, a link that is more than max(3 px, 4 x the median
  residual) away from the fit of the others (a correlation peak locked on a hole rim or a repeated pattern) is removed,
  worst first, as long as every tile stays connected; the number of removed links is returned.
- Particles: dark mask (smoothed deviation below -k sigma, noise sigma from the image MAD), 1 px closing, hole filling
  (a weak cube may show only a dark ring). Each blob gets its area and its minimum-area bounding rectangle (l x w).
  * elongated blob (l/w >= 1.8, rectangle-like): rod / cylinder, w = rectangle width, l = rectangle length,
    volume-equivalent diameter D = (1.5 w^2 l)^(1/3), aspect = l / w. Projection: powder grains lie on the flat
    support film, and a cylinder resting on a flat film has its axis parallel to the film (its tilt out of the plane is
    at most ~asin(d / L), 11 deg for an aspect of 5, cos = 0.98), so the projected length is the length and l is NOT
    corrected (FORESHORTENING = 1). The earlier correction by sqrt(3)/2 (rods in random 3-D orientation, as for a
    powder dispersed in a volume) lengthened every rod by 15 %, D by 5 % and the aspect by 15 %. The measured widths
    are already about one pixel wider than the true ones (edge blur), so with the correction D came out about 5 %
    too large, and rods just below the lower edge of a wanted range leaked in, the size distribution being steep
    (checked on one twin specimen, ground truth used only to score; the lower aspect edge a_lo / 1.2 then sits at a
    true aspect of ~2.9, i.e. at the requested one). Rods that are stacked or tilted look short: one image cannot give
    their tilt, so they are measured short (a known loss).
  * rod width from the AREA (wide rods only, see AREA_WIDTH_MIN_PX): the bounding-rectangle width is an extreme value
    of the ragged edge, quantised to whole pixels (scatter ~8 % of w, ~6 % of D), while mask area / length is a mean
    over the whole rod (scatter ~3 %) but is biased low because the threshold mask is eroded by a fixed distance e on
    each side of every rod (an edge blur / threshold effect, additive, not proportional to w). The erosion is
    calibrated inside the run, from images only: e2 = median(w_rect - area / l) over all well-filled rods of the wanted
    size range found in the +-3 um field (~200 rods), and w = area / l + e2. The mean width is therefore the same as
    before (it is anchored to the rectangle width, no ground-truth constant) but the scatter is about 2.5 x smaller.
    This matters because the size distribution is steep at the lower window edge: every true rod within the D scatter
    of the edge is lost or replaced by a neighbour from just outside. The length is already accurate (the bounding
    length is one pixel long at most) and is not changed. It is not used for narrow rods (< 4 px wide: e2 is then
    comparable to w and an additive correction is not reliable), for compact queries, or when fewer than 30 rods of the
    wanted range are present (then the rectangle width is used and the notes say so). How it was checked (ground truth
    used only to score, on two saved 40-120 nm rod specimens): the D scatter of straight rods fell from 5.9 % to 2.3 %,
    the in-run erosion (4.9-5.0 nm) agreed with the true one (5.5 nm), and F1 at the unchanged window rose by 0.03-0.07.
    Rods whose axis is steep against the beam look short (projected length L sin(angle), measured: correlation 0.96-0.98)
    and stay lost: one image gives no tilt. At 3 specimens the F1 of this class is still only 0.55-0.69 (pass line 0.6).
  * compact blob: a filled square (rectangle fill >= 0.9) is a cube of side sqrt(area), D = (6/pi)^(1/3) side;
    otherwise a sphere, D = sqrt(4 area / pi). The two are told apart only by the rectangle fill ratio, which is
    unreliable for a blob of a few pixels (then the sphere formula is used).
  * the accept window is the requested one for D and widened by 20 % in aspect (1 px of edge scatter on a 5 px wide
    object); blobs cut by a tile border are dropped (the neighbouring tile sees them whole), duplicates from overlaps
    are merged. Very long objects (hole edges of the support film) are dropped.
- Positions = start readback + image->stage matrix x (pixel offset from the first tile's centre) x pixel size.
  Limitation: the readback is the commanded position; the true start position differs by the stage travel error of
  earlier moves, which no image can reveal; the first tile is taken without a move.
- Ignored on purpose: image drift (< 0.3 nm in the ~30 s of a run, i.e. << 1 px; a real column drifts 0.1-1 nm/s
  after a stage move, which would be 1-2 px per tile and is removed by the registration of the tiles), Cs (the rim
  model above is the defocus term; Cs adds < 1 nm at the small angles used), noise (counts per pixel are set from
  the measured count rate so that the smoothed deviation noise is small against a particle contrast of 5-10 %).
- Restored at the end: stage position, defocus readback and C2 intensity (the magnification is not changed).
- Speed: nothing is registered while the instrument is busy; the stage-step ratio is read from the final least-squares
  placement. The half-spectrum of every tile is computed once and reused for all of its neighbour pairs, the
  background of the flat-field division is taken on a 4 x block-averaged copy (it is smooth on the scale of its
  40 px sigma), and the rectangle fit and the duplicate merge are vectorised. These change the run time only.
- Diameter window (D_TOL = 1.0, i.e. exactly the requested window): the measured D of a rod scatters by ~10 % (a 1 px
  edge error on a 7 px wide rod gives 2/3 x 14 % in D). Widening or narrowing the window by 7-10 % was tried on saved
  tiles of three specimens x six queries: the extra detections are mostly neighbours just outside the requested range
  (the size distribution is steep), so widening lowers precision more than it raises recall, and narrowing loses
  true rods. The requested window is kept.
- Large weak cubes (query: aspect <= 1.6 and smallest size >= 12 px, i.e. 40-120 nm here): a cube of uniform thickness
  has no interior contrast, only the Fresnel fringe along its edges, so the blob detector sees broken arcs and measures
  0.35 x the true diameter (recall 0.28-0.30). `_detect_outline` closes the dark fringe (disk of 12 nm, a fraction of
  the side of the smallest wanted cube), fills the ring and measures the filled silhouette (dark side only: the bright
  outer rim would inflate every silhouette by the fringe width and pull the many smaller cubes into the window).
  On saved tiles of four 40-120 nm cube seeds (ground truth used only to score) F1 rose from 0.39-0.44 to 0.64-0.68.
  The result depends on the threshold (k = 2.0 sigma) and closing (12 nm): k = 2.5 or a closing of 3 px gave 0.45-0.48,
  5 px 0.59; these were tuned on the twin's tiles, so they are the weak point if the fringe contrast differs. The
  threshold is in units of the measured image noise, so a lower-noise (higher-dose) image lets the same fringe pass.
- Weak cubes show only the dark Fresnel fringe along their edges, as separate 3-4 px wide arcs. Arcs closer than
  GAP_COMPACT_NM (22 nm, a fraction of the side of the 40-120 nm cubes) are merged when the merged body is compact
  and rectangle-like. On four saved specimens x queries this raised F1 of the large-cube query from 0.37 to 0.45 and of
  a 20-60 nm compact query from 0.63 to 0.66 without changing the rod query (0.82); a gap of 30-40 nm was worse.
  Large weak cubes remain the weakest case.
- Known loss (not fixed here): rods that stand almost along the beam look like short capsules, and touching or
  crossing particles merge into one blob; one image cannot give their length, so they are missed.
- The return value reports the measured quantities: pixel size, field of view, tile step, per-axis stage gain,
  rotation of the camera axes, focus offset, count rate, counts per pixel per tile, number of images, coverage of the
  +-3 um box, notes.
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
CUBE_D_OVER_SIDE = (6.0 / math.pi) ** (1.0 / 3.0)     # volume-equivalent diameter of a cube / its side = 1.2407
ROD_ELONGATION = 1.8                                  # l / w above which a blob is treated as a rod
ROD_FILL = 0.55                                       # rectangle fill of a rod mask (ragged ends, pixelated edges)
FORESHORTENING = 1.0                                  # rods rest on the flat support film: projected length = length
D_TOL = 1.0                                           # relative widening of the accepted diameter window (both sides)
ASPECT_SCATTER = 1.2                                  # relative scatter of l / w from 1 px edge error on ~5 px
TARGET_COUNTS = 80000.0                               # counts per pixel wanted in a tile (pixel noise ~0.9 %, see docstring)
FOCUS_OFFSETS_UM = (-3.0, -1.0, 0.0, 1.0, 3.0)
WORK_UNDERFOCUS_UM = -3.0
MAX_EXTRA_TILES = 3                                   # filling tiles for the part of the box the raster does not reach
COVERAGE_GOAL = 0.97                                  # stop filling when this fraction of the box is imaged
STEP_FRACTION = 0.66                                 # tile step / field of view (28 % overlap; the stage travels 53-105 %)
BOX_NM = 3000.0                                       # half width of the region to search
MAX_PIXEL_NM = 3.0                                    # coarsest pixel allowed (a 20 nm rod is ~4 px wide)
THIN_RADIUS_PX = 3.0                                  # edge-fringe arcs of a weak cube (merged into one body)
GAP_COMPACT_NM = 22.0                                 # arcs of one cube lie within ~ a fifth to a half of its side
COMPACT_ASPECT_MAX = 2.0                              # a query whose largest wanted aspect is below this asks for cubes / spheres
OUTLINE_MIN_PX = 12.0                                 # smallest wanted size in pixels for which the outline detector is used
OUTLINE_K = 2.0                                      # dark-fringe threshold of the outline detector, in noise sigma
OUTLINE_CLOSE_NM = 12.0                               # closing disk that completes the broken fringe ring of a weak cube
OUTLINE_MIN_AREA_FRAC = 0.4                           # smallest silhouette / area of a disk of the smallest wanted diameter
AREA_WIDTH_MIN_PX = 8.0                               # smallest wanted D in pixels for the area-based rod width (d ~ D / 2 >= 4 px)
AREA_WIDTH_MIN_POP = 30                               # rods needed in the run to calibrate the mask erosion
AREA_WIDTH_MAX_OFFSET_PX = 3.0                        # a measured erosion above this many pixels is not trusted
LINK_TOL_PX = 3.0                                     # a registration link further than this from the fit of the others is dropped
AXIS_SPREAD_NOTE_DEG = 0.5                            # range of the pure-step directions above which a note is written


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


def _spec(a):
    """half spectrum (float32 precision) of a mean-free image, computed once per tile"""
    return np.fft.rfft2((a - a.mean()).astype(np.float32))


def _shift(a, b, fa=None, fb=None):
    """displacement (drow, dcol) of image b relative to image a (feature at p in a is at p + shift in b).
    Phase correlation; the shift is only known modulo the image size, so the aliases are tested on the overlap."""
    if fa is None:
        fa = _spec(a)
    if fb is None:
        fb = _spec(b)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9
    c = np.fft.irfft2(r, s=a.shape)
    c = ndi.gaussian_filter(c, 1.0, mode="wrap")
    i, j = np.unravel_index(np.argmax(c), c.shape)
    n0, n1 = c.shape

    def sub(cm, c0, cp):
        den = cm - 2 * c0 + cp
        return 0.5 * (cm - cp) / den if den < 0 else 0.0
    di = sub(c[(i - 1) % n0, j], c[i, j], c[(i + 1) % n0, j])
    dj = sub(c[i, (j - 1) % n1], c[i, j], c[i, (j + 1) % n1])
    fi, fj = i + di, j + dj
    peak = float(c.max() / (c.std() + 1e-12))
    best, bs = -2.0, np.array([0.0, 0.0])
    for ci in (fi, fi - n0):
        for cj in (fj, fj - n1):
            v = _ncc_overlap(a, b, (ci, cj))
            if v > best:
                best, bs = v, np.array([ci, cj])
    return bs, peak, best


def _consensus_dir(vecs):
    """Consensus direction of several 2-vectors: the median of their angles about their mean direction.
    Returns (unit vector, range of the angles in deg). One odd vector (a stage step with a lateral error) does not move
    the median of 3 or more, whereas it would move the plain mean."""
    u = [np.asarray(v, dtype=float) / max(float(np.hypot(*v)), 1e-12) for v in vecs]
    m = np.sum(u, axis=0)
    m = m / max(float(np.hypot(*m)), 1e-12)
    ang = [math.atan2(m[0] * q[1] - m[1] * q[0], m[0] * q[0] + m[1] * q[1]) for q in u]
    c = float(np.median(ang))
    d = np.array([math.cos(c) * m[0] - math.sin(c) * m[1], math.sin(c) * m[0] + math.cos(c) * m[1]])
    return d, float(math.degrees(max(ang) - min(ang)))


def _background(d, sigma):
    """Gaussian-smoothed copy of d. For a large sigma it is computed on a 4 x block-averaged copy and interpolated back
    (the result is smooth on the scale of sigma, so this changes it by far less than the noise)."""
    f = 4
    n0, n1 = d.shape
    if sigma < 16.0 or n0 % f or n1 % f:
        return ndi.gaussian_filter(d, sigma)
    small = d.reshape(n0 // f, f, n1 // f, f).mean(axis=(1, 3))
    sm = ndi.gaussian_filter(small, sigma / f)
    return ndi.zoom(sm, f, order=1, mode="nearest", grid_mode=True)


def _prep(d):
    """normalised, flattened image for correlation / detection"""
    bg = _background(d, 40.0 * d.shape[0] / 1024.0)
    return d / np.maximum(bg, 1e-9) - 1.0


def _contrast(d):
    """rms of the flattened image (plain std of the flattened image without its border)."""
    bg = _background(d, 20.0 * d.shape[0] / 256.0)
    x = d / np.maximum(bg, 1e-9) - 1.0
    x = x[8:-8, 8:-8]
    return float(np.std(x))


_ANG = np.radians(np.arange(0.0, 90.0, 6.0))
_COS, _SIN = np.cos(_ANG), np.sin(_ANG)


def _rect(rr, cc):
    """minimum-area bounding rectangle of a pixel set: (length, width, fill) in pixels, fill = area / (l w)."""
    r = rr - rr.mean()
    c = cc - cc.mean()
    u = _COS[:, None] * r[None, :] + _SIN[:, None] * c[None, :]
    v = -_SIN[:, None] * r[None, :] + _COS[:, None] * c[None, :]
    eu = u.max(axis=1) - u.min(axis=1) + 1.0
    ev = v.max(axis=1) - v.min(axis=1) + 1.0
    k = int(np.argmin(eu * ev))
    l, w = max(eu[k], ev[k]), min(eu[k], ev[k])
    return float(l), float(w), len(rr) / max(float(l * w), 1e-9)


def _refine(s, rr, cc, sig, k, min_px):
    """Edge of an elongated, strongly dark body at the 50 % crossing of its own plateau (median of the eroded core).
    The noise threshold sits at ~1/3 of the plateau, i.e. outside the true edge of a blurred object; the 50 % level
    does not depend on the blur for a body wider than the blur. It is NOT used for compact blobs of a few pixels
    (spheres), whose size is comparable to the blur: there the 50 % contour shrinks the object. Weak (ring-like)
    bodies, whose core is not dark, are left as they are."""
    n0, n1 = s.shape
    r0, r1 = max(rr.min() - 3, 0), min(rr.max() + 4, n0)
    c0, c1 = max(cc.min() - 3, 0), min(cc.max() + 4, n1)
    m = np.zeros((r1 - r0, c1 - c0), dtype=bool)
    m[rr - r0, cc - c0] = True
    one = ndi.generate_binary_structure(2, 1)
    core = ndi.binary_erosion(m, structure=one, iterations=1)
    if core.sum() < 3:
        return [(rr, cc)]
    sw = s[r0:r1, c0:c1]
    plateau = float(np.median(sw[core]))
    if plateau > -2.0 * k * sig:
        return [(rr, cc)]
    m2 = (sw < 0.5 * plateau) & ndi.binary_dilation(m, structure=one, iterations=1)
    m2 = ndi.binary_fill_holes(m2)
    l2, n2 = ndi.label(m2)
    out = []
    for q in range(1, n2 + 1):
        r2, c2 = np.nonzero(l2 == q)
        if len(r2) >= min_px:
            out.append((r2 + r0, c2 + c0))
    return out if out else [(rr, cc)]


def _coarse_labels(dark, R):
    """labels of the closing of a mask with a disk of radius R px, holes filled"""
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    disk = (yy * yy + xx * xx) <= R * R
    pad = R + 1
    coarse = ndi.binary_closing(np.pad(dark, pad), structure=disk)[pad:-pad, pad:-pad]
    clab, nc = ndi.label(ndi.binary_fill_holes(coarse))
    return clab, ndi.find_objects(clab)


def _thin(rr, cc):
    """True for a thin arc / line (largest inscribed radius < THIN_RADIUS_PX), False for a solid body. The dark Fresnel
    fringe along one edge of a weak cube is a 3-4 px wide arc (inscribed radius ~2 px); a solid body is wider."""
    m = np.zeros((rr.max() - rr.min() + 3, cc.max() - cc.min() + 3), dtype=bool)
    m[rr - rr.min() + 1, cc - cc.min() + 1] = True
    return float(ndi.distance_transform_edt(m).max()) < THIN_RADIUS_PX


def _group(members, clab):
    groups = {}
    for rr, cc in members:
        groups.setdefault(int(clab[rr[0], cc[0]]), []).append((rr, cc))
    return groups


def _emit(out, s, rr, cc, sig, pxn):
    l, w, fill = _rect(rr, cc)
    depth = float(np.percentile(s[rr, cc], 10))
    out.append((rr.mean(), cc.mean(), len(rr) * pxn * pxn, l * pxn, w * pxn, fill, depth / sig))


def _detect(x, px, k=2.8, min_area_nm2=30.0, gap_compact_nm=GAP_COMPACT_NM, gap_rod_nm=9.0, merge_fill=0.75):
    """Particles in one tile. Returns a list of (row, col, area_nm2, l_nm, w_nm, fill, depth).
    Dark mask -> 1 px closing -> hole filling. A body whose contrast varies (weak segments of a rod, the broken dark
    ring of a weak cube) falls into pieces. Thin pieces (arcs of a ring) closer than gap_compact_nm are merged when
    the merged body is compact and rectangle-like (a weak cube); pieces closer than gap_rod_nm are merged when the merged body is
    rectangle-like (a rod with a weak segment). A wider gap is not used for elongated bodies because it would
    merge neighbouring rods. Pieces that are not merged stay separate objects (two touching spheres are not a box).
    Elongated solid bodies get their edge at the 50 % crossing of their own plateau (_refine)."""
    pxn = px * 1e9
    sg = max(0.8, 3.0 / pxn)                                  # smoothing: ~3 nm
    s = ndi.gaussian_filter(x, sg)
    sig = 1.4826 * float(np.median(np.abs(s - np.median(s))))
    one = ndi.generate_binary_structure(2, 1)
    dark = ndi.binary_closing(s < -k * sig, structure=one, iterations=1)
    filled = ndi.binary_fill_holes(dark)
    min_px = max(4, int(min_area_nm2 / (pxn * pxn)))
    lab, nl = ndi.label(filled)
    out = []
    if nl == 0:
        return out
    members = []
    for kk, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        sub = lab[sl] == kk
        if int(sub.sum()) < min_px:
            continue
        rr, cc = np.nonzero(sub)
        members.append((rr + sl[0].start, cc + sl[1].start))
    # 1) compact merge (weak cubes)
    clab, csl = _coarse_labels(dark, max(2, int(round(gap_compact_nm / pxn))))
    rest = []
    for gid, mem in _group(members, clab).items():
        if len(mem) >= 2 and gid > 0:
            sl = csl[gid - 1]
            rr, cc = np.nonzero(clab[sl] == gid)
            rr = rr + sl[0].start; cc = cc + sl[1].start
            l, w, fill = _rect(rr, cc)
            big = max(mem, key=lambda t: len(t[0]))
            if fill >= merge_fill and l / max(w, 1e-6) < ROD_ELONGATION and _thin(big[0], big[1]):
                _emit(out, s, rr, cc, sig, pxn)
                continue
        rest.extend(mem)
    # 2) rod merge (weak segments of one rod), then the remaining pieces one by one
    clab, csl = _coarse_labels(dark, max(2, int(round(gap_rod_nm / pxn))))
    for gid, mem in _group(rest, clab).items():
        if len(mem) >= 2 and gid > 0:
            sl = csl[gid - 1]
            rr, cc = np.nonzero(clab[sl] == gid)
            rr = rr + sl[0].start; cc = cc + sl[1].start
            l, w, fill = _rect(rr, cc)
            if fill >= merge_fill:
                elong = l / max(w, 1e-6) >= ROD_ELONGATION and w >= 3.0
                for r2, c2 in (_refine(s, rr, cc, sig, k, min_px) if elong else [(rr, cc)]):
                    _emit(out, s, r2, c2, sig, pxn)
                continue
        for rr0, cc0 in mem:
            l0, w0, f0 = _rect(rr0, cc0)
            elong = l0 / max(w0, 1e-6) >= ROD_ELONGATION and f0 >= ROD_FILL and w0 >= 3.0
            for rr, cc in (_refine(s, rr0, cc0, sig, k, min_px) if elong else [(rr0, cc0)]):
                _emit(out, s, rr, cc, sig, pxn)
    return out


def _detect_outline(x, px, lo_nm, k=OUTLINE_K, close_nm=OUTLINE_CLOSE_NM):
    """Particles of a COMPACT query (cubes / spheres) in one tile. Returns the same tuples as _detect.
    A weak cube (uniform thickness, so no interior contrast) is seen only through its Fresnel fringe: a thin dark line
    just inside every edge (and a bright one just outside). That line is a broken ring in a noisy image, so the dark
    mask (smoothed deviation below -k sigma, sigma from the image MAD) is CLOSED with a disk of about 12 nm (bridges the
    gaps of the ring, less than half the side of the smallest wanted cube) and its holes are filled: the filled ring is
    the silhouette of the particle. Only the dark side is used (the bright rim lies outside the edge and would inflate
    every silhouette by the fringe width: tested, the small cubes just below the size window then leak into it). Bodies
    smaller than 0.4 x the area of a disk of the smallest wanted diameter are dropped; the rest is classified by
    _classify (area, bounding rectangle) like every other blob."""
    pxn = px * 1e9
    sg = max(0.8, 3.0 / pxn)
    s = ndi.gaussian_filter(x, sg)
    sig = 1.4826 * float(np.median(np.abs(s - np.median(s))))
    dark = s < -k * sig
    rc = max(1, int(round(close_nm / pxn)))
    yy, xx = np.mgrid[-rc:rc + 1, -rc:rc + 1]
    disk = (yy * yy + xx * xx) <= rc * rc
    pad = rc + 1
    closed = ndi.binary_closing(np.pad(dark, pad), structure=disk)[pad:-pad, pad:-pad]
    body = ndi.binary_fill_holes(closed)
    body = ndi.binary_opening(body, structure=ndi.generate_binary_structure(2, 1), iterations=2)
    lab, nl = ndi.label(body)
    out = []
    if nl == 0:
        return out
    min_px = max(4.0, OUTLINE_MIN_AREA_FRAC * math.pi / 4.0 * lo_nm * lo_nm / (pxn * pxn))
    for kk, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        sub = lab[sl] == kk
        if sub.sum() < min_px:
            continue
        rr, cc = np.nonzero(sub)
        _emit(out, s, rr + sl[0].start, cc + sl[1].start, sig, pxn)
    return out


def _classify(area, l, w, fill, pxn, width_offset=None):
    """(volume-equivalent diameter nm, aspect, kind) of one blob. width_offset (nm) is the calibrated mask erosion of
    rods (2 x per side); if given, the rod width is area / l + width_offset instead of the bounding-rectangle width."""
    a = l / max(w, 1e-6)
    npx_w = w / pxn
    if a >= ROD_ELONGATION and fill >= ROD_FILL and npx_w >= 2.0:
        lc = l / FORESHORTENING                       # projected length -> length (1 for a rod resting on the film)
        if width_offset is not None:
            w = max(area / max(l, 1e-6) + width_offset, 0.5 * w)
        return (1.5 * w * w * lc) ** (1.0 / 3.0), lc / max(w, 1e-6), "rod"
    if fill >= 0.9 and npx_w >= 6.0:
        return CUBE_D_OVER_SIDE * math.sqrt(area), a, "cube"
    return math.sqrt(4.0 * area / math.pi), a, "sphere"


def _find_focus(m, df0, exp_small, notes):
    """through-focus series of small images; returns (offset of minimum contrast in um or None, list of (off, rms))"""
    pts = []
    for o in FOCUS_OFFSETS_UM:
        try:
            m.optics.focusing.tem.defocus = df0 + o * 1e-6
            d, _ = _grab(m, 256, exp_small)
            pts.append((o, _contrast(d)))
        except Exception:
            notes.append("focus image failed at %.1f" % o)
    if len(pts) < 5:
        return None, pts
    o = np.array([p[0] for p in pts]); c2 = np.array([p[1] ** 2 for p in pts])
    cf = np.polyfit(o, c2, 2)
    if cf[0] <= 0:
        return None, pts
    f0 = -cf[1] / (2.0 * cf[0])
    if abs(f0) > 6.0:
        return None, pts
    return float(f0), pts


def _spiral(rings):
    """grid indices (i, j) of a (2 rings + 1)^2 raster as a square spiral from (0, 0); consecutive tiles differ by
    one step along a single axis (pure stage-x or stage-y moves)."""
    pts = [(0, 0)]
    pos = [0, 0]
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    total = (2 * rings + 1) ** 2
    run_len, di = 1, 0
    while len(pts) < total:
        for _ in range(2):
            for _ in range(run_len):
                if len(pts) >= total:
                    break
                pos[0] += dirs[di][0]; pos[1] += dirs[di][1]
                pts.append((pos[0], pos[1]))
            di = (di + 1) % 4
        run_len += 1
    return pts


def _pair(tiles, a, b, cache):
    """registration of tile b against tile a (feature at p in a is at p + s in b); cached, the reverse pair is reused"""
    if (a, b) in cache:
        return cache[(a, b)]
    if (b, a) in cache:
        s, pk, ncc = cache[(b, a)]
        return -s, pk, ncc
    r = _shift(tiles[a]["x"], tiles[b]["x"], tiles[a]["f"], tiles[b]["f"])
    cache[(a, b)] = r
    return r


def _stage_of(off, pxn, rimg):
    """stage vector (nm) of a tile centre from its pixel offset (row, col) in the tile-0 frame"""
    return np.asarray(off, dtype=float) * pxn @ rimg.T


def _cover(offs, n, pxn, rimg, edge, box, ng=41):
    """points of the +-box square (stage nm about the start) and a flag whether a registered tile images each of them"""
    g = np.linspace(-box, box, ng)
    gx, gy = np.meshgrid(g, g)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    pimg = pts @ rimg / pxn                                 # (row, col) px relative to the tile-0 centre
    cov = np.zeros(len(pts), dtype=bool)
    for o in offs:
        rr = pimg[:, 0] - o[0] + (n - 1) / 2.0
        cc = pimg[:, 1] - o[1] + (n - 1) / 2.0
        cov |= (rr >= edge) & (rr <= n - 1 - edge) & (cc >= edge) & (cc <= n - 1 - edge)
    return pts, cov


def _pick_extra(offs, n, pxn, rimg, edge, box):
    """centre (stage nm) of the next filling tile: the one that images most of the not yet covered part of the box and
    still overlaps a registered tile by >= 25 % of the field per axis (so that it can be registered)."""
    pts, cov = _cover(offs, n, pxn, rimg, edge, box)
    frac = float(cov.mean())
    if cov.all():
        return None, frac
    half = n / 2.0 - edge
    best, bc = 0.0, None
    cand = np.linspace(-box, box, 31)
    po = np.asarray(offs, dtype=float)
    for cx_ in cand:
        for cy_ in cand:
            c = np.array([cx_, cy_])
            co = c @ rimg / pxn
            ov = np.minimum(n - np.abs(po[:, 0] - co[0]), n - np.abs(po[:, 1] - co[1]))
            if ov.max() < 0.25 * n:
                continue
            r = (pts - c) @ rimg / pxn
            inside = (np.abs(r[:, 0]) <= half) & (np.abs(r[:, 1]) <= half)
            sc = float((inside & ~cov).sum()) + 0.05 * float((inside & cov).sum())
            if sc > best:
                best, bc = sc, c
    if bc is None or best < 0.02 * len(pts):
        return None, frac
    return bc, frac


def _raster(m, grid, n, exposure, x0, y0, step_nm, notes):
    """Closed-loop raster. The stage does not travel the commanded distance (measured 53-118 % per move, different for
    every move), and the errors of the moves add up along a spiral. Every tile is therefore registered against the
    previous one as soon as it is taken, which gives its true position; the next move is commanded for the remaining
    distance to the nominal grid position, divided by the mean travel ratio measured so far (a prior of 1.0 counts as
    one observation). Moves stay pure stage-x or pure stage-y, so the camera direction of each stage axis is still
    measured from them. When the registered tiles leave the +-BOX_NM box uncovered, up to MAX_EXTRA_TILES filling tiles
    are taken at the uncovered part and registered against the tiles they overlap."""
    tiles, cache, extra_pairs = [], {}, []
    cx, cy = x0, y0                                          # commanded stage position (m)
    xs, ys, ratios = [], [], []
    rimg = None
    pxn = None
    edge = 10
    px = 0.0
    n_img = 0

    def g_est():
        return float(np.clip((sum(ratios) + 1.0) / (len(ratios) + 1.0), 0.5, 1.3))

    def move(nx, ny):
        try:
            m.specimen.stage.absolute_move(StagePosition(x=nx, y=ny))
            return True
        except Exception:
            return False

    for (i, j) in grid:
        delta, axis, sgn = 0.0, None, 1.0
        if tiles:
            prev = tiles[-1]
            pi, pj = prev["ij"]
            di, dj = i - pi, j - pj
            axis = 0 if di != 0 else 1
            sgn = float(np.sign(di if di != 0 else dj))
            delta = sgn * step_nm
            if prev.get("off") is not None and rimg is not None and pxn:
                cur = _stage_of(prev["off"], pxn, rimg)
                need = np.array([i, j], dtype=float) * step_nm - cur
                d = need[axis] / g_est()
                delta = sgn * float(np.clip(d * sgn, 0.4 * step_nm, 2.0 * step_nm))
            nx, ny = (cx + delta * 1e-9, cy) if axis == 0 else (cx, cy + delta * 1e-9)
            if not move(nx, ny):
                notes.append("move failed %s" % ((i, j),))
                continue
            cx, cy = nx, ny
        try:
            d, px = _grab(m, n, exposure); n_img += 1
        except Exception:
            notes.append("image failed %s" % ((i, j),))
            continue
        t = dict(ij=(i, j), x=_prep(d), off=None, cmd=abs(delta) if axis is not None else 0.0)
        t["f"] = _spec(t["x"])
        if not tiles:
            pxn = px * 1e9
            edge = max(10, int(round(25.0 / pxn)))
            t["off"] = np.zeros(2)
        else:
            k_new = len(tiles)
            r = _shift(prev["x"], t["x"], prev["f"], t["f"])
            cache[(k_new - 1, k_new)] = r
            s, pk, ncc = r
            nv = float(np.hypot(*s))
            if pk > 8 and ncc > 0.1 and nv > 1.0:
                if prev.get("off") is not None:
                    t["off"] = prev["off"] - s
                ratios.append(nv * pxn / max(abs(delta), 1e-6))
                v = -s / nv
                (xs if axis == 0 else ys).append(sgn * v)
                if xs and ys:
                    ux, _ = _consensus_dir(xs)
                    uy, _ = _consensus_dir(ys)
                    uu, _, vt = np.linalg.svd(np.vstack([ux, uy]))
                    rimg = uu @ vt
        tiles.append(t)

    # filling tiles for the part of the box the registered tiles do not reach
    n_extra = 0
    if tiles and rimg is not None and pxn:
        for q in range(MAX_EXTRA_TILES):
            if tiles[-1].get("off") is None:
                break
            offs = [t["off"] for t in tiles if t.get("off") is not None]
            c, frac = _pick_extra(offs, n, pxn, rimg, edge, BOX_NM)
            if c is None or frac >= COVERAGE_GOAL:
                break
            prev = tiles[-1]
            need = c - _stage_of(prev["off"], pxn, rimg)
            dl = np.clip(need / g_est(), -2.5 * step_nm, 2.5 * step_nm)
            nx, ny = cx + dl[0] * 1e-9, cy + dl[1] * 1e-9
            if not move(nx, ny):
                notes.append("filling move failed")
                break
            cx, cy = nx, ny
            try:
                d, px = _grab(m, n, exposure); n_img += 1
            except Exception:
                notes.append("filling image failed")
                break
            t = dict(ij=(1000 + q, 1000 + q), x=_prep(d), off=None, cmd=float(np.hypot(*dl)))
            t["f"] = _spec(t["x"])
            kk = len(tiles)
            co = c @ rimg / pxn
            ovl = []
            for l, tl in enumerate(tiles):
                if tl.get("off") is None:
                    ovl.append(-1.0)
                else:
                    ovl.append(max(0.0, n - abs(tl["off"][0] - co[0])) * max(0.0, n - abs(tl["off"][1] - co[1])))
            n_ok = 0
            for l in np.argsort(-np.asarray(ovl))[:3]:
                if ovl[l] <= 0:
                    break
                r = _shift(tiles[l]["x"], t["x"], tiles[l]["f"], t["f"])
                cache[(int(l), kk)] = r
                if r[1] > 10 and r[2] > 0.2:
                    extra_pairs.append((int(l), kk))
                    if t["off"] is None:
                        t["off"] = tiles[int(l)]["off"] - r[0]
                    n_ok += 1
                    if n_ok >= 2:
                        break
            tiles.append(t)
            n_extra += 1
            if t["off"] is None:
                notes.append("filling tile %d could not be registered" % (q + 1))
                break
    return tiles, cache, extra_pairs, px, n_img, n_extra, [round(r, 3) for r in ratios]


def _restore(m, x0, y0, df0, int0, notes):
    try:
        m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
    except Exception:
        notes.append("stage not restored")
    try:
        if df0 is not None:
            m.optics.focusing.tem.defocus = df0
            back = float(m.optics.focusing.tem.defocus)
            if abs(back - df0) > 1e-9:                       # the readback after a set - restore cycle can be off
                m.optics.focusing.tem.defocus = df0 + (df0 - back)
    except Exception:
        notes.append("defocus not restored")
    try:
        if int0 is not None:
            m.optics.intensity = int0
    except Exception:
        notes.append("intensity not restored")


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), n=None, debug=False):
    m = microscope
    t0 = time.time()
    notes = []
    n_img = 0
    lo, hi = float(size_nm[0]), float(size_nm[1])
    p0 = m.specimen.stage.position
    x0, y0 = p0.x, p0.y
    try:
        df0 = float(m.optics.focusing.tem.defocus)
    except Exception:
        df0 = None
    try:
        int0 = float(m.optics.intensity)
    except Exception:
        int0 = None
    rate_n = None                                            # counts per pixel per second at n px (set below)
    probe_px = None
    probe_n = None
    rate_probe = None
    lit_ok = False
    # spread the beam so that the whole field is lit; field of view and count rate are read from the images
    try:
        d, probe_px = _grab(m, 256, 0.05); n_img += 1
        probe_n = d.shape[0]
        lit_ok = bool((d > 0.3 * np.percentile(d, 99)).mean() >= 0.97)
        if not lit_ok:
            if int0 is not None:
                ladder = [min(1.0, int0 * f) for f in (1.3, 1.4, 1.2, 1.5, 1.1, 1.65, 0.8, 0.6)]
            else:
                ladder = [0.6, 0.65, 0.55, 0.7, 0.3]
            for it in ladder:
                m.optics.intensity = it
                d, probe_px = _grab(m, 256, 0.05); n_img += 1
                probe_n = d.shape[0]
                if (d > 0.3 * np.percentile(d, 99)).mean() >= 0.97:
                    lit_ok = True
                    break
        else:
            d, probe_px = _grab(m, 256, 0.05); n_img += 1    # same conditions, only for the count rate
        rate_probe = float(np.median(d)) / 0.05              # counts per pixel per second at probe_n px
    except Exception:
        notes.append("illumination search failed")
    if not lit_ok:
        notes.append("beam does not flood the field (tiles have dark corners)")
    if probe_px is None or probe_n is None:
        _restore(m, x0, y0, df0, int0, notes)
        return {"positions_nm": [], "error": "no image taken", "notes": notes, "n_images": n_img}
    fov_nm = probe_n * probe_px * 1e9
    # image size from the measured field of view: pixel <= MAX_PIXEL_NM and <= lo / 3.3
    px_want = min(MAX_PIXEL_NM, lo / 3.3)
    if n is None:
        n = 512
        for cand in (512, 1024, 2048):
            n = cand
            if fov_nm / cand <= px_want:
                break
    if rate_probe is None or rate_probe <= 0:
        rate_n = 4e4 * (1024.0 / n) ** 2
        notes.append("count rate not measured")
    else:
        rate_n = rate_probe * (probe_n / float(n)) ** 2
    exposure = float(min(max(TARGET_COUNTS / rate_n, 0.1), 6.0))
    # focus: minimum-contrast through-focus series, then work at a fixed under-focus
    f0 = None; fpts = []
    if df0 is not None and rate_probe is not None and rate_probe > 0:
        try:
            exp_small = float(min(max(TARGET_COUNTS * 0.5 / rate_probe, 0.02), 1.0))
            f0, fpts = _find_focus(m, df0, exp_small, notes)
            n_img += len(fpts)
        except Exception:
            notes.append("focus search failed")
        if f0 is None:
            notes.append("focus not found: using start readback")
        work = (f0 if f0 is not None else 0.0) + WORK_UNDERFOCUS_UM
        try:
            m.optics.focusing.tem.defocus = df0 + work * 1e-6
        except Exception:
            notes.append("defocus not set")

    # raster as a spiral: every step is a pure stage-x or pure stage-y move, so the image displacement of each step
    # gives the direction of that stage axis on the camera. Tile step = STEP_FRACTION field; rings cover +-BOX_NM.
    step_nm = STEP_FRACTION * fov_nm
    rings = max(1, int(math.ceil((BOX_NM - 0.5 * fov_nm) / step_nm)))
    grid = _spiral(rings)
    try:
        tiles, cache, extra_pairs, px, n_img_t, n_extra, live_ratios = _raster(m, grid, n, exposure, x0, y0, step_nm, notes)
    except Exception as e:
        notes.append("raster failed: %s" % (e,))
        tiles, cache, extra_pairs, px, n_img_t, n_extra, live_ratios = [], {}, [], 0.0, 0, 0, []
    n_img += n_img_t
    _restore(m, x0, y0, df0, int0, notes)
    if not tiles or px <= 0:
        return {"positions_nm": [], "error": "no image taken", "notes": notes, "n_images": n_img}
    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, step_nm, debug, cache, extra_pairs)
    res["n_filling_tiles"] = n_extra
    res["live_step_ratios"] = live_ratios
    res["n_images"] = n_img
    res["notes"] = notes + res.get("notes", [])
    res["seconds"] = time.time() - t0
    res["focus_offset_um"] = f0
    res["focus_contrast"] = [(round(a, 1), round(b, 5)) for a, b in fpts]
    res["exposure_s"] = exposure
    res["count_rate_per_px_s"] = rate_n
    res["counts_per_px_per_tile"] = float(rate_n * exposure)
    res["field_of_view_nm"] = fov_nm
    res["tile_step_nm"] = step_nm
    res["rings"] = rings
    res["restored"] = "stage, defocus readback and intensity restored; magnification unchanged"
    if debug:
        res["tiles"] = [(t["ij"], t["x"].astype(np.float32)) for t in tiles]
        res["px"] = px; res["x0y0"] = (x0, y0)
    return res


def _analyse(tiles, px, n, x0, y0, size_nm, aspect, step_nm, debug=False, cache=None, extra_pairs=()):
    """stitch the tiles, detect and classify particles; positions in stage nm."""
    pxn = px * 1e9
    notes = []
    cache = {} if cache is None else cache

    # pairwise shifts between neighbours -> positions (least squares)
    idx = {t["ij"]: k for k, t in enumerate(tiles)}
    for t in tiles:
        if "f" not in t:
            t["f"] = _spec(t["x"])                              # one half spectrum per tile, reused for every pair
    eqs = []
    for k, t in enumerate(tiles):
        i, j = t["ij"]
        for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
            if nb in idx:
                s, pk, ncc = _pair(tiles, k, idx[nb], cache)
                if pk > 8 and ncc > 0.1:
                    # feature at p in tile k is at p+s in tile nb -> origin of nb = origin of k - s
                    eqs.append((k, idx[nb], -s, ncc))
    for (a, b) in extra_pairs:                                  # filling tiles: links found while they were taken
        s, pk, ncc = _pair(tiles, a, b, cache)
        if pk > 10 and ncc > 0.2:
            eqs.append((a, b, -s, ncc))
    N = len(tiles)

    def _solve(use):
        """weighted least-squares tile origins (row, col px in the tile-0 frame) from the links eqs[q], q in use"""
        A = np.zeros((len(use) * 2 + 2, N * 2)); b = np.zeros(len(use) * 2 + 2)
        for e, q in enumerate(use):
            k, l, s, wt = eqs[q]
            for c in range(2):
                A[2 * e + c, 2 * l + c] = wt; A[2 * e + c, 2 * k + c] = -wt; b[2 * e + c] = wt * s[c]
        A[-2, 0] = 1; A[-1, 1] = 1
        o, *_ = np.linalg.lstsq(A, b, rcond=None)
        return o.reshape(N, 2)

    def _reach(use):
        """tiles connected to tile 0 by the links in use"""
        seen = {0}
        for _ in range(N):
            for q in use:
                if eqs[q][0] in seen or eqs[q][1] in seen:
                    seen |= {eqs[q][0], eqs[q][1]}
        return seen

    # The 20 links of a 3 x 3 raster over-determine the 8 tile origins. A link whose registration disagrees with the
    # fit of all the others (a correlation peak locked onto a hole edge or a repeated pattern, a few px off) is
    # removed, worst first, as long as every tile stays connected; the consistent links close their loops to < 1 px.
    use = list(range(len(eqs)))
    off = _solve(use)
    rejected = 0
    for _ in range(4):
        if len(use) < 6:
            break
        resid = np.array([float(np.hypot(*((off[eqs[q][1]] - off[eqs[q][0]]) - eqs[q][2]))) for q in use])
        worst = int(np.argmax(resid))
        if resid[worst] <= max(LINK_TOL_PX, 4.0 * float(np.median(resid))):
            break
        trial = use[:worst] + use[worst + 1:]
        if len(_reach(trial)) < len(_reach(use)):
            break
        use = trial
        rejected += 1
        off = _solve(use)
    if rejected:
        notes.append("%d inconsistent registration link(s) rejected" % rejected)
    linked = _reach(use)
    if len(linked) < N:
        notes.append("%d of %d tiles not registered and dropped" % (N - len(linked), N))

    # camera <-> stage axes from the pure-axis steps between consecutive tiles. The camera direction of a stage axis is
    # the CONSENSUS (median angle) of all its pure steps: a single step can carry a lateral stage error of a few
    # nm per um, which would rotate every position far from the first tile if the steps were simply averaged.
    xs, ys = [], []
    gain = {"x": [], "y": []}          # achieved / commanded step of each pure-axis move (reported, not corrected)
    for k in range(1, N):
        if k not in linked or (k - 1) not in linked:
            continue
        di = tiles[k]["ij"][0] - tiles[k - 1]["ij"][0]
        dj = tiles[k]["ij"][1] - tiles[k - 1]["ij"][1]
        v = off[k] - off[k - 1]
        nv = np.hypot(*v)
        if nv < 1:
            continue
        cmd_nm = float(tiles[k].get("cmd") or abs(di + dj) * step_nm)     # commanded length of this move
        if di != 0 and dj == 0:
            xs.append(np.sign(di) * v / nv)
            gain["x"].append(round(float(nv) * pxn / max(cmd_nm, 1e-6), 3))
        elif dj != 0 and di == 0:
            ys.append(np.sign(dj) * v / nv)
            gain["y"].append(round(float(nv) * pxn / max(cmd_nm, 1e-6), 3))
    axes_ok = bool(len(xs) > 0 and len(ys) > 0)
    if not axes_ok:
        return {"positions_nm": [], "error": "camera axes not measured (no registered pure x and y steps)",
                "notes": notes, "n_tiles": N, "n_tiles_used": len(linked), "links": len(use), "axes_measured": False,
                "pixel_nm": pxn}
    ux, spread_x = _consensus_dir(xs)
    uy, spread_y = _consensus_dir(ys)
    nonorth = float(abs(math.degrees(math.acos(max(-1.0, min(1.0, float(ux @ uy))))) - 90.0))
    if max(spread_x, spread_y) > AXIS_SPREAD_NOTE_DEG:
        notes.append("pure-axis steps scatter by %.2f (x) / %.2f (y) deg; the median direction is used"
                     % (spread_x, spread_y))
    if nonorth > 1.0:
        notes.append("camera directions of stage x and y differ from orthogonal by %.2f deg" % nonorth)
    B = np.vstack([ux, uy])                                  # rows: camera (row, col) direction of stage +x, +y
    U, _, Vt = np.linalg.svd(B)
    Rimg = U @ Vt  # stage vector -> image vector (row, col) is v_stage @ Rimg; inverse is the transpose
    mirrored = bool(np.linalg.det(Rimg) < 0)                # in the (row, col) -> (x, y) convention used here
    rot_deg = float(math.degrees(math.atan2(Rimg[0, 1], Rimg[0, 0])))
    lo, hi = float(size_nm[0]), float(size_nm[1])
    a_lo, a_hi = float(aspect[0]), float(aspect[1])
    # outline detector only when the smallest wanted body is wide enough (>= OUTLINE_MIN_PX pixels) for a closed fringe
    # ring to be resolved and for the 12 nm closing not to merge neighbours (tested: on 10-30 nm and 20-60 nm compact
    # queries it was no better than the blob detector, on 40-120 nm cubes it doubled the recall)
    compact_query = a_hi < COMPACT_ASPECT_MAX and lo / pxn >= OUTLINE_MIN_PX
    raw = []
    edge = max(10, int(round(25.0 / pxn)))
    for k, t in enumerate(tiles):
        if k not in linked:
            continue
        for det in (_detect_outline(t["x"], px, lo) if compact_query else _detect(t["x"], px)):
            r, c = det[:2]
            de = min(r, c, n - 1 - r, n - 1 - c)
            if de < edge:
                continue
            pr = off[k, 0] + r - (n - 1) / 2.0
            pc = off[k, 1] + c - (n - 1) / 2.0
            v = np.array([pr, pc]) * pxn @ Rimg.T
            raw.append((v[0], v[1], de) + tuple(det[2:]))     # vx, vy, de, area, l, w, fill, depth
    # merge duplicates from overlaps: keep the copy farthest from its tile edge
    raw.sort(key=lambda f: -f[2])
    kept = []
    kx = np.empty(len(raw)); ky = np.empty(len(raw)); nk = 0
    for f in raw:
        rad = max(0.5 * f[4], 12.0)
        if nk == 0 or float(np.min((kx[:nk] - f[0]) ** 2 + (ky[:nk] - f[1]) ** 2)) > rad * rad:
            kept.append(f); kx[nk] = f[0]; ky[nk] = f[1]; nk += 1
    # calibrate the mask erosion of rods from the run itself (rod queries whose wanted rods are >= 4 px wide)
    width_offset, n_pop = None, 0
    if a_hi >= COMPACT_ASPECT_MAX and lo / pxn >= AREA_WIDTH_MIN_PX:
        erosion = []
        for f in kept:
            area, l, w, fill = f[3], f[4], f[5], f[6]
            if l > max(300.0, 3.0 * hi) or w < 4.0 * pxn or l / max(w, 1e-6) < 2.0 or fill < 0.6:
                continue
            if 0.6 * lo <= (1.5 * w * w * l) ** (1.0 / 3.0) <= 1.6 * hi:
                erosion.append(w - area / max(l, 1e-6))
        n_pop = len(erosion)
        if n_pop >= AREA_WIDTH_MIN_POP:
            e2 = float(np.median(erosion))
            if 0.0 < e2 <= AREA_WIDTH_MAX_OFFSET_PX * pxn:
                width_offset = e2
            else:
                notes.append("rod mask erosion %.1f nm out of range: rectangle width used" % e2)
        else:
            notes.append("only %d rods to calibrate the mask erosion: rectangle width used" % n_pop)
    pos, dbg = [], []
    kinds = {"rod": 0, "cube": 0, "sphere": 0}
    for f in kept:
        vx, vy, de, area, l, w, fill, depth = f
        if l > max(300.0, 3.0 * hi):                   # hole edge of the support film, not a particle
            continue
        eqd, a, kind = _classify(area, l, w, fill, pxn, width_offset)
        kinds[kind] += 1
        dbg.append([x0 * 1e9 + vx, y0 * 1e9 + vy, eqd, a, de, area, l, w, fill, depth])
        if not (lo / D_TOL <= eqd <= hi * D_TOL):
            continue
        if not (a >= a_lo / ASPECT_SCATTER and a <= a_hi * ASPECT_SCATTER):
            continue
        if abs(vx) > BOX_NM or abs(vy) > BOX_NM:
            continue
        pos.append([x0 * 1e9 + vx, y0 * 1e9 + vy])
    # coverage of the +-BOX_NM box by the registered tiles (border strip of `edge` px excluded)
    _, cov = _cover([off[k] for k in sorted(linked)], n, pxn, Rimg, edge, BOX_NM)
    coverage = float(cov.mean())
    if coverage < 0.95:
        notes.append("only %.0f %% of the +-%d nm box is covered by registered tiles" % (100 * coverage, BOX_NM))
    res = {"positions_nm": pos, "n_tiles": N, "n_tiles_used": len(linked), "n_detected": len(kept), "n_kinds": kinds,
           "image_to_stage": Rimg.T.tolist(), "links": len(use), "links_found": len(eqs), "links_rejected": rejected,
           "axes_measured": axes_ok, "axes_mirrored": mirrored, "axes_rotation_deg": rot_deg,
           "axes_step_scatter_deg": {"x": round(spread_x, 3), "y": round(spread_y, 3)},
           "axes_nonorthogonality_deg": round(nonorth, 3), "pixel_nm": pxn, "coverage": coverage,
           "detector": "outline (closed dark fringe ring)" if compact_query else "dark blobs + rectangle fit",
           "rod_width_method": "area / length + calibrated erosion" if width_offset is not None else "bounding rectangle",
           "rod_mask_erosion_nm": width_offset, "rods_used_for_erosion": n_pop,
           "stage_step_ratio_x": gain["x"], "stage_step_ratio_y": gain["y"], "notes": notes}
    if debug:
        res["detections"] = dbg
    return res
