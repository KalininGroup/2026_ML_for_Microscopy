"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics and procedure
- Thin oxide / metal particles on carbon give almost no contrast in focus, so the image is taken under-focused: every
  particle is a dark body (phase + absorption contrast) with a bright Fresnel rim just OUTSIDE its edge. The dark body
  is therefore the particle itself, and the zero crossing between the dark body and the bright rim is its edge. The rim
  is delocalised by about (defocus x objective-aperture angle) (order 10 nm at -3 um, ~1-3 px here), which is small
  against the particles asked for, so the dark mask is NOT thresholded wide and is not closed more than 1 px (a wide
  closing inflates every particle and merges neighbours).
- Focus is measured, not assumed: the start defocus is arbitrary (readback 0 says nothing). A short through-focus
  series of 5 small images (-3, -1, 0, +1, +3 um) is taken and the contrast of the flattened image is fitted by a
  parabola (contrast^2 = a + b (df - f0)^2: a weak-phase specimen has minimum contrast at focus). The working image
  is taken at f0 - 3 um (under-focus), the same distance from true focus on every seed. Exposure is set from the
  measured count rate. Five points instead of seven: on six saved 7-point series the 5-point fit moved f0 by <= 0.04
  um (the repeat scatter of f0 is ~0.1 um, and 0.1 um is 3 % of the 3 um working defocus), so two images were saved.
- The condenser (C2 intensity) is raised, relative to its start value, until the beam floods the whole camera field
  (checked on the image; restored at the end).
- Field of view and pixel size are READ from the camera image (image size x reported pixel size), so the tile step
  (0.72 of the field, i.e. 28 % overlap), the number of tile rings needed to cover +-3 um and the image size (pixel
  <= 3 nm, or <= 1/3.3 of the smallest wanted size) follow the magnification calibration and the camera.
- The first tile is taken without moving the stage. The stage travels only a fraction (measured 53-118 %, different
  for x and y, for each move and for the direction, and from run to run) of the commanded distance, so the commanded
  step is NOT corrected with a gain (a correction measured on one move overshot the opposite move and lost the
  overlap, tested). Tiles are placed by phase correlation of the overlaps (the alias of the correlation peak is chosen
  by the normalised correlation on the overlap) and a least-squares fit over all registered neighbour pairs (side and
  diagonal), never by the stage readback. The step (0.72 field) leaves 28 % overlap at a travel of 100 % and puts the
  outer tiles' edges beyond +-3 um down to a travel of ~70 %; the covered fraction of the box is returned.
- The camera axes are rotated (and mirrored) against the stage axes. The raster is a spiral of pure stage-x and pure
  stage-y steps, so the image displacement of each step gives the camera direction of that stage axis (independent of
  the travel error); the two directions form the image->stage matrix. If they cannot be measured, no positions are
  returned (error flag), the skill does not guess an orientation.
- Particles: dark mask (smoothed deviation below -k sigma, noise sigma from the image MAD), 1 px closing, hole filling
  (a weak cube may show only a dark ring). Each blob gets its area and its minimum-area bounding rectangle (l x w).
  * elongated blob (l/w >= 1.8, rectangle-like): rod / cylinder, w = rectangle width, l = rectangle length,
    volume-equivalent diameter D = (1.5 w^2 l)^(1/3), aspect = l / w. A rod tilted out of the image plane is
    projected shorter; the powder grains lie in random orientations, for which the median projection factor is
    sqrt(3)/2 (cos of the tilt uniform in [0,1]), so l is divided by it (for rods lying flat the factor would be 1:
    a 5 % bias in D, well inside the ~10-20 % scatter of the measurement, but 15 % in the aspect).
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
  5 px 0.59; these were tuned on the twin's tiles, so they are the weak point if the fringe contrast differs.
- Weak cubes show only the dark Fresnel fringe along their edges, as separate 3-4 px wide arcs. Arcs closer than
  GAP_COMPACT_NM (22 nm, a fraction of the side of the 40-120 nm cubes) are merged when the merged body is compact
  and rectangle-like. On four saved specimens x queries this raised F1 of the large-cube query from 0.37 to 0.45 and of
  a 20-60 nm compact query from 0.63 to 0.66 without changing the rod query (0.82); a gap of 30-40 nm was worse.
  Large weak cubes remain the weakest case (recall ~0.3).
- Rod queries (smallest wanted aspect >= 2) accept only RECTANGLE-LIKE elongated bodies (fill of the minimum-area
  bounding rectangle >= ROD_FILL = 0.55, l / w >= 1.8, i.e. what _classify calls a rod). A long body that fills its
  rectangle poorly (fill 0.1-0.5) is a curved arc (rim of a film hole), a chain of touching grains or a halo around a
  cluster: its l / w is large but a straight rod cannot look like that. Before this rule such bodies were returned
  with the sphere formula and their large aspect (4 of 11 false positives on a 40-120 nm rod seed, 3 of 13-15 on two
  others; checked against ground truth on saved tiles: F1 +0.04 / +0.01 / 0 on three 40-120 nm seeds and +0.04 /
  +0.02 on two 10-30 nm seeds, never lower than the old rule). The number of bodies removed by each cut is returned
  in `rejected_by_cut`. Things tried on the same saved tiles and NOT adopted: dividing rod length by 1 instead of
  sqrt(3)/2 (D 5 % smaller: better on 10-30 nm rods, worse on 40-120 nm rods, which then fall below 0.6), subtracting
  a fixed edge-blur width, shifting the D window (all within +-0.03 of each other, i.e. the scatter of one seed).
- Rod tilt measured per rod (new, rod queries only): the projected length of a rod tilted by phi out of the image
  plane is L cos(phi), so a fixed foreshortening factor (sqrt(3)/2) leaves a ~12 % scatter in D = (1.5 w^2 l)^(1/3)
  (l enters as a cube root; a rod 60 deg out of the plane is measured 21 % small, and the many rods just below the
  window then fall in or out of it). The width is measured well (error mean -0.3 nm, sd 1.5 nm at 2.9 nm/px, checked
  against ground truth on three 40-120 nm rod seeds), the length is not. The beam crosses d / cos(phi) of material
  along the centre line of a tilted rod, so its dark depth rises as 1 / cos(phi) at the same width (measured: the
  depth relative to flat rods of the same width correlates -0.77 with log(projected / true length), median relative
  depth 1.8 for l/L < 0.6 and 1.0 for l/L > 0.9). `_tilt_factors` takes the depth of a FLAT rod of a given width from
  the specimen itself: the 30th percentile of the dark depth (noise sigma) of the rod-like bodies within +-15 % of that
  width (flat rods are the majority and tilted ones can only be darker; a different percentile of 20-50 gave the same
  sign of change), and sets cos(phi) = reference / depth, clipped to [0.4, 1] (a stronger correction would inflate noise
  outliers). Bodies without 25 neighbours of similar width keep sqrt(3)/2. Same saved tiles of six specimens, only the
  analysis changed: F1 of the 40-120 nm rod queries 0.529 / 0.623 / 0.571 / 0.743 -> 0.618 / 0.656 / 0.633 / 0.676, of a
  20-60 nm rod query 0.827 -> 0.865, of a 10-30 nm rod query 0.669 -> 0.699 (ground truth used only to score). The
  assumption is that most rods lie nearly flat and that the rods of one width have one material contrast; a specimen
  of mixed materials would blur the reference (the correction is bounded). The depth reference is NOT a constant: it
  is re-measured on every specimen. Compact queries keep the fixed factor (not tested with the new rule).
- Known loss (not fixed here): rods that stand almost along the beam look like short capsules, and touching or
  crossing particles merge into one blob; one image cannot give their length, so they are missed.
- The return value reports the measured quantities: pixel size, field of view, tile step, per-axis stage gain,
  rotation of the camera axes, focus offset, count rate, number of images, coverage of the +-3 um box, notes.
- Robust tile placement (new): a pair shift is accepted only with a clear phase-correlation peak and a normalised
  correlation on the overlap >= 0.15; the least-squares fit of all accepted pairs is then repeated, each time dropping
  the equation with the largest residual (> 5 px) while the tile graph stays connected. Reason: a single spurious
  low-overlap diagonal pair (NCC 0.10, residual 630 px) pulled the other eight tiles by 10-30 px (30-90 nm, more than the
  match tolerance of a 10-30 nm particle) and tilted the measured camera rotation by 0.14 deg in one run of the twin
  (F1 0.18 instead of 0.64). The median residual of the accepted pairs and the number of dropped pairs are returned.
- Gap filling (new): the stage travels only about 53-118 % of the commanded step, so the 3 x 3 raster can leave strips of
  the +-3 um box unimaged (coverage 0.83-0.98 observed), and every missing strip is missing recall. After the first
  registration, while less than 97 % of the box is covered (and at most 3 times), one more tile is taken at the centre
  that covers most of the still uncovered area. Its stage command is that of the nearest registered tile plus the wanted
  shift divided by the measured median travel ratio; the command is only a rough aim, the tile is placed by registration.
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
FORESHORTENING = math.sqrt(3.0) / 2.0                  # median projected length / true length of randomly oriented rods
D_TOL = 1.0                                           # relative widening of the accepted diameter window (both sides)
ASPECT_SCATTER = 1.2                                  # relative scatter of l / w from 1 px edge error on ~5 px
TARGET_COUNTS = 20000.0                               # counts per pixel wanted in a tile (noise < 1 %)
FOCUS_OFFSETS_UM = (-3.0, -1.0, 0.0, 1.0, 3.0)
WORK_UNDERFOCUS_UM = -3.0
STEP_FRACTION = 0.72                                  # tile step / field of view (28 % overlap; the stage travels 70-105 %)
BOX_NM = 3000.0                                       # half width of the region to search
MAX_PIXEL_NM = 3.0                                    # coarsest pixel allowed (a 20 nm rod is ~4 px wide)
THIN_RADIUS_PX = 3.0                                  # edge-fringe arcs of a weak cube (merged into one body)
GAP_COMPACT_NM = 22.0                                 # arcs of one cube lie within ~ a fifth to a half of its side
COMPACT_ASPECT_MAX = 2.0                              # a query whose largest wanted aspect is below this asks for cubes / spheres
ROD_QUERY_MIN_ASPECT = 2.0                            # a query whose smallest wanted aspect is at least this asks for rods
OUTLINE_MIN_PX = 12.0                                 # smallest wanted size in pixels for which the outline detector is used
OUTLINE_K = 2.0                                      # dark-fringe threshold of the outline detector, in noise sigma
OUTLINE_CLOSE_NM = 12.0                               # closing disk that completes the broken fringe ring of a weak cube
OUTLINE_MIN_AREA_FRAC = 0.4                           # smallest silhouette / area of a disk of the smallest wanted diameter
PAIR_NCC_MIN = 0.15                                   # smallest normalised overlap correlation of an accepted tile pair
PAIR_PEAK_MIN = 8.0                                   # smallest phase-correlation peak (in sigma) of an accepted tile pair
RESID_MAX_PX = 5.0                                    # a pair equation whose fit residual exceeds this is dropped
COVER_TARGET = 0.97                                   # take extra tiles until this fraction of the box is imaged
MAX_EXTRA_TILES = 3
MIN_GAIN_FRAC = 0.015                                 # an extra tile must cover at least this fraction of the box anew
TILT_MIN_REF = 25                                     # fewest rod-like bodies of similar width needed for a depth reference
TILT_WIDTH_BAND = 0.15                                # "similar width" = within +-15 % (doubled once if too few)
TILT_REF_PERCENTILE = 30.0                            # flat rods are the majority; tilted ones are only darker
TILT_COS_MIN = 0.4                                    # strongest tilt correction (a rod 66 deg out of the plane)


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


def _tilt_factors(kept, pxn):
    """Per-body estimate of cos(tilt out of the image plane) for rod-like bodies, from the dark depth.
    A rod of diameter d whose axis is tilted by phi out of the image plane projects to a length L cos(phi), while the
    beam crosses d / cos(phi) of material along its centre line, so its dark depth rises as 1 / cos(phi) at a fixed
    width. The depth of a FLAT rod of a given width is taken from the specimen itself: the TILT_REF_PERCENTILE-th
    percentile of the depth (in noise sigma) of the rod-like bodies of similar width (flat rods are the majority and
    tilted ones can only be darker). cos(phi) = reference depth / depth, clipped to [TILT_COS_MIN, 1]. Bodies without
    enough neighbours of similar width keep the median foreshortening of randomly oriented rods.
    Returns (array of factors, number of bodies with a measured tilt, median measured factor or None)."""
    n = len(kept)
    fs = np.full(n, FORESHORTENING)
    idx, lw, lq = [], [], []
    for i, f in enumerate(kept):
        l, w, fill, depth = f[4], f[5], f[6], f[7]
        if l / max(w, 1e-6) >= ROD_ELONGATION and fill >= ROD_FILL and w / pxn >= 3.0 and depth < 0:
            idx.append(i); lw.append(math.log(w)); lq.append(math.log(-depth))
    if len(idx) < TILT_MIN_REF:
        return fs, 0, None
    lw = np.array(lw); lq = np.array(lq)
    done = []
    for k in range(len(idx)):
        for half in (TILT_WIDTH_BAND, 2.0 * TILT_WIDTH_BAND):
            nb = np.abs(lw - lw[k]) <= half
            if nb.sum() >= TILT_MIN_REF:
                ref = float(np.percentile(lq[nb], TILT_REF_PERCENTILE))
                fs[idx[k]] = float(np.clip(math.exp(min(ref - lq[k], 0.0)), TILT_COS_MIN, 1.0))
                done.append(fs[idx[k]])
                break
    return fs, len(done), (float(np.median(done)) if done else None)


def _classify(area, l, w, fill, pxn, fs=FORESHORTENING):
    """(volume-equivalent diameter nm, aspect, kind) of one blob. fs = projected / true length of a rod (cos of its
    tilt out of the image plane)."""
    a = l / max(w, 1e-6)
    npx_w = w / pxn
    if a >= ROD_ELONGATION and fill >= ROD_FILL and npx_w >= 2.0:
        lc = l / fs                                   # a rod tilted out of the image plane projects shorter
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


def _solve(eqs, N):
    """weighted least squares for the tile origins (row, col px) in the frame of tile 0; eq = (k, l, s, w): origin_l - origin_k = s"""
    A = np.zeros((len(eqs) * 2 + 2, N * 2)); b = np.zeros(len(eqs) * 2 + 2)
    for e, (k, l, s, wt) in enumerate(eqs):
        for c in range(2):
            A[2 * e + c, 2 * l + c] = wt; A[2 * e + c, 2 * k + c] = -wt; b[2 * e + c] = wt * s[c]
    A[-2, 0] = 1; A[-1, 1] = 1
    off, *_ = np.linalg.lstsq(A, b, rcond=None)
    return off.reshape(N, 2)


def _component(eqs, N):
    """tiles connected to tile 0 through the accepted pair equations"""
    linked = {0}
    changed = True
    while changed:
        changed = False
        for (k, l, s, wt) in eqs:
            if (k in linked) != (l in linked):
                linked |= {k, l}
                changed = True
    return linked


def _place(tiles, cache, step_nm):
    """Pair shifts by phase correlation (cached), then a ROBUST least-squares placement. A pair shift is accepted only
    with a clear correlation peak and a normalised correlation on the overlap of at least PAIR_NCC_MIN; the fit is then
    repeated, each time dropping the equation with the largest residual (> RESID_MAX_PX) as long as the tile graph stays
    connected: one spurious low-overlap pair would otherwise pull every tile by tens of pixels."""
    N = len(tiles)
    for t in tiles:
        if "f" not in t:
            t["f"] = _spec(t["x"])                              # one half spectrum per tile, reused for every pair
    eqs = []
    for k in range(N):
        for l in range(k + 1, N):
            ck, cl = tiles[k]["cmd"], tiles[l]["cmd"]
            if math.hypot(ck[0] - cl[0], ck[1] - cl[1]) > 1.45 * step_nm:      # side and diagonal neighbours only
                continue
            if (k, l) not in cache:
                cache[(k, l)] = _shift(tiles[k]["x"], tiles[l]["x"], tiles[k]["f"], tiles[l]["f"])
            s, pk, ncc = cache[(k, l)]
            if pk > PAIR_PEAK_MIN and ncc >= PAIR_NCC_MIN:
                eqs.append((k, l, -s, ncc))                     # feature at p in k is at p+s in l: origin_l = origin_k - s
    n_pairs = len(eqs)
    off = _solve(eqs, N)
    base = len(_component(eqs, N))
    n_drop = 0
    max_drop = max(1, len(eqs) // 4)
    while n_drop < max_drop and len(eqs) > N - 1:
        res = [math.hypot(*(off[l] - off[k] - s)) for (k, l, s, wt) in eqs]
        dropped = False
        for e in np.argsort(res)[::-1]:
            if res[e] <= RESID_MAX_PX:
                break
            trial = eqs[:e] + eqs[e + 1:]
            if len(_component(trial, N)) == base:
                eqs = trial
                dropped = True
                break
        if not dropped:
            break
        n_drop += 1
        off = _solve(eqs, N)
    linked = _component(eqs, N)
    res = [math.hypot(*(off[l] - off[k] - s)) for (k, l, s, wt) in eqs]
    return off, linked, eqs, n_pairs, n_drop, (float(np.median(res)) if res else None)


def _axes(tiles, off, linked, step_nm, pxn):
    """camera <-> stage axes from the pure-axis steps between consecutive spiral tiles (independent of the travel error).
    Returns None if the two axes cannot be measured."""
    ux, uy = np.zeros(2), np.zeros(2)
    gain = {"x": [], "y": []}          # achieved / commanded step of each pure-axis move (reported, used to aim extra tiles)
    for k in range(1, len(tiles)):
        if tiles[k]["ij"] is None or tiles[k - 1]["ij"] is None or k not in linked or (k - 1) not in linked:
            continue
        di = tiles[k]["ij"][0] - tiles[k - 1]["ij"][0]
        dj = tiles[k]["ij"][1] - tiles[k - 1]["ij"][1]
        v = off[k] - off[k - 1]
        nv = np.hypot(*v)
        if nv < 1:
            continue
        if di != 0 and dj == 0:
            ux += np.sign(di) * v / nv
            gain["x"].append(round(float(nv) * pxn / (abs(di) * step_nm), 3))
        elif dj != 0 and di == 0:
            uy += np.sign(dj) * v / nv
            gain["y"].append(round(float(nv) * pxn / (abs(dj) * step_nm), 3))
    if not (np.hypot(*ux) > 0 and np.hypot(*uy) > 0):
        return None
    B = np.vstack([ux / np.hypot(*ux), uy / np.hypot(*uy)])  # rows: camera (row, col) direction of stage +x, +y
    U, _, Vt = np.linalg.svd(B)
    Rimg = U @ Vt  # stage vector -> image vector (row, col) is v_stage @ Rimg; inverse is the transpose
    mirrored = bool(np.linalg.det(Rimg) < 0)                # in the (row, col) -> (x, y) convention used here
    rot_deg = float(math.degrees(math.atan2(Rimg[0, 1], Rimg[0, 0])))
    return Rimg, mirrored, rot_deg, gain


def _geometry(tiles, cache, step_nm, pxn):
    off, linked, eqs, n_pairs, n_drop, rms = _place(tiles, cache, step_nm)
    ax = _axes(tiles, off, linked, step_nm, pxn)
    return dict(off=off, linked=linked, eqs=eqs, n_pairs=n_pairs, n_drop=n_drop, resid_px=rms, axes=ax)


def _box_grid():
    g = np.linspace(-BOX_NM, BOX_NM, 41)
    gx, gy = np.meshgrid(g, g)
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


def _covered(pts, geo, pxn, n, edge):
    """boolean coverage of the box grid points by the registered tiles (border strip of `edge` px excluded), and the grid
    in image pixels relative to the centre of tile 0"""
    Rimg = geo["axes"][0]
    pimg = pts @ Rimg / pxn
    cov = np.zeros(len(pts), dtype=bool)
    for k in geo["linked"]:
        rr = pimg[:, 0] - geo["off"][k, 0] + (n - 1) / 2.0
        cc = pimg[:, 1] - geo["off"][k, 1] + (n - 1) / 2.0
        cov |= (rr >= edge) & (rr <= n - 1 - edge) & (cc >= edge) & (cc <= n - 1 - edge)
    return cov, pimg


def _next_tile(pts, cov, pimg, geo, tiles, pxn, n, edge):
    """Stage command (nm from the start) of the extra tile that covers most of the still uncovered box. The command is
    that of the nearest registered tile plus the wanted shift divided by the measured median travel ratio (a rough guide
    only: the tile is placed by its registration, not by the command)."""
    unc = ~cov
    need = MIN_GAIN_FRAC * len(cov)
    if unc.sum() < need:
        return None
    half = (n - 1) / 2.0 - edge
    ci = np.arange(0, 41, 2)
    sub = (ci[:, None] * 41 + ci[None, :]).ravel()          # coarser grid of candidate tile centres
    cand = pimg[sub]
    pu = pimg[unc]
    inside = (np.abs(pu[None, :, 0] - cand[:, None, 0]) <= half) & (np.abs(pu[None, :, 1] - cand[:, None, 1]) <= half)
    count = inside.sum(axis=1)
    b = int(np.argmax(count))
    if count[b] < need:
        return None
    target = pts[sub[b]]                                    # stage nm from the start (registered frame)
    Rimg = geo["axes"][0]
    best, bk = None, None
    for k in geo["linked"]:
        vk = (geo["off"][k] * pxn) @ Rimg.T                 # registered centre of tile k, stage nm
        dist = math.hypot(*(target - vk))
        if best is None or dist < best:
            best, bk = dist, k
    vk = (geo["off"][bk] * pxn) @ Rimg.T
    ratios = geo["axes"][3]["x"] + geo["axes"][3]["y"]
    g = float(np.clip(np.median(ratios), 0.6, 1.0)) if ratios else 0.8
    ck = tiles[bk]["cmd"]
    return (ck[0] + (target[0] - vk[0]) / g, ck[1] + (target[1] - vk[1]) / g)


def _analyse(tiles, geo, px, n, x0, y0, size_nm, aspect, cov, debug=False):
    """detect and classify particles in the registered tiles; positions in stage nm (start readback frame)."""
    pxn = px * 1e9
    notes = []
    N = len(tiles)
    linked = geo["linked"]
    off = geo["off"]
    Rimg, mirrored, rot_deg, gain = geo["axes"]
    if len(linked) < N:
        notes.append("%d of %d tiles not registered and dropped" % (N - len(linked), N))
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
    pos, dbg = [], []
    kinds = {"rod": 0, "cube": 0, "sphere": 0}
    cuts = {"long": 0, "not_rod_like": 0, "D_low": 0, "D_high": 0, "aspect": 0, "box": 0}
    rod_query = a_lo >= ROD_QUERY_MIN_ASPECT            # the query asks for elongated bodies
    if rod_query:
        fs_all, n_tilt, cos_med = _tilt_factors(kept, pxn)
    else:
        fs_all, n_tilt, cos_med = np.full(len(kept), FORESHORTENING), 0, None
    for ik, f in enumerate(kept):
        vx, vy, de, area, l, w, fill, depth = f
        if l > max(300.0, 3.0 * hi):                   # hole edge of the support film, not a particle
            cuts["long"] += 1
            continue
        eqd, a, kind = _classify(area, l, w, fill, pxn, float(fs_all[ik]))
        kinds[kind] += 1
        dbg.append([x0 * 1e9 + vx, y0 * 1e9 + vy, eqd, a, de, area, l, w, fill, depth])
        if rod_query and kind != "rod":
            # a rod is a convex, rectangle-like silhouette (fill >= ROD_FILL). A long body that fills its bounding
            # rectangle poorly is a curved arc (film-hole rim), a chain of touching grains or a halo around a cluster:
            # its length / width is large but it is not a rod, whatever its measured aspect
            cuts["not_rod_like"] += 1
            continue
        if eqd < lo / D_TOL:
            cuts["D_low"] += 1
            continue
        if eqd > hi * D_TOL:
            cuts["D_high"] += 1
            continue
        if not (a >= a_lo / ASPECT_SCATTER and a <= a_hi * ASPECT_SCATTER):
            cuts["aspect"] += 1
            continue
        if abs(vx) > BOX_NM or abs(vy) > BOX_NM:
            cuts["box"] += 1
            continue
        pos.append([x0 * 1e9 + vx, y0 * 1e9 + vy])
    coverage = float(cov.mean())
    if coverage < 0.95:
        notes.append("only %.0f %% of the +-%d nm box is covered by registered tiles" % (100 * coverage, BOX_NM))
    res = {"positions_nm": pos, "n_tiles": N, "n_tiles_used": len(linked), "n_detected": len(kept), "n_kinds": kinds,
           "rejected_by_cut": cuts, "rod_query": bool(rod_query), "tilt_measured_bodies": int(n_tilt),
           "tilt_cos_median": cos_med,
           "image_to_stage": Rimg.T.tolist(), "links": len(geo["eqs"]), "pairs_accepted": geo["n_pairs"],
           "pairs_dropped": geo["n_drop"], "placement_resid_px": geo["resid_px"], "axes_measured": True,
           "axes_mirrored": mirrored, "axes_rotation_deg": rot_deg, "pixel_nm": pxn, "coverage": coverage,
           "detector": "outline (closed dark fringe ring)" if compact_query else "dark blobs + rectangle fit",
           "stage_step_ratio_x": gain["x"], "stage_step_ratio_y": gain["y"], "notes": notes}
    if debug:
        res["detections"] = dbg
    return res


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
    exposure = float(min(max(TARGET_COUNTS / rate_n, 0.1), 4.0))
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
    tiles = []
    px = 0.0
    for (i, j) in grid:
        if (i, j) != (0, 0):
            try:
                m.specimen.stage.absolute_move(StagePosition(x=x0 + i * step_nm * 1e-9, y=y0 + j * step_nm * 1e-9))
            except Exception:
                notes.append("move failed %s" % ((i, j),))
                continue
        try:
            d, px = _grab(m, n, exposure); n_img += 1
        except Exception:
            notes.append("image failed %s" % ((i, j),))
            continue
        tiles.append(dict(ij=(i, j), cmd=(i * step_nm, j * step_nm), x=_prep(d)))
    if not tiles or px <= 0:
        _restore(m, x0, y0, df0, int0, notes)
        return {"positions_nm": [], "error": "no image taken", "notes": notes, "n_images": n_img}
    pxn = px * 1e9
    edge = max(10, int(round(25.0 / pxn)))
    pts = _box_grid()
    cache = {}
    geo = None
    cov = None
    cov_first = None
    n_extra = 0
    try:
        geo = _geometry(tiles, cache, step_nm, pxn)
        # fill gaps: the stage travels only 54-117 % of the commanded step, so the 3 x 3 raster can leave strips of the box
        # unimaged; take up to MAX_EXTRA_TILES tiles that each cover most of what is still missing
        while geo["axes"] is not None:
            cov, pimg = _covered(pts, geo, pxn, n, edge)
            if cov_first is None:
                cov_first = float(cov.mean())
            if cov.mean() >= COVER_TARGET or n_extra >= MAX_EXTRA_TILES:
                break
            nxt = _next_tile(pts, cov, pimg, geo, tiles, pxn, n, edge)
            if nxt is None:
                break
            try:
                m.specimen.stage.absolute_move(StagePosition(x=x0 + nxt[0] * 1e-9, y=y0 + nxt[1] * 1e-9))
                d, px = _grab(m, n, exposure); n_img += 1
            except Exception:
                notes.append("extra tile failed")
                break
            tiles.append(dict(ij=None, cmd=nxt, x=_prep(d)))
            n_extra += 1
            geo = _geometry(tiles, cache, step_nm, pxn)
            if (len(tiles) - 1) not in geo["linked"]:
                notes.append("extra tile not registered")
                break
        if geo["axes"] is not None:
            cov, pimg = _covered(pts, geo, pxn, n, edge)
    except Exception as ex:
        notes.append("placement failed: %r" % (ex,))
        geo = None
    _restore(m, x0, y0, df0, int0, notes)
    if geo is None or geo["axes"] is None:
        return {"positions_nm": [], "error": "camera axes not measured (no registered pure x and y steps)",
                "notes": notes, "n_tiles": len(tiles), "axes_measured": False, "pixel_nm": pxn, "n_images": n_img}
    res = _analyse(tiles, geo, px, n, x0, y0, size_nm, aspect, cov, debug)
    res["n_images"] = n_img
    res["n_extra_tiles"] = n_extra
    res["coverage_before_extra"] = cov_first
    res["notes"] = notes + res.get("notes", [])
    res["seconds"] = time.time() - t0
    res["focus_offset_um"] = f0
    res["focus_contrast"] = [(round(a, 1), round(b, 5)) for a, b in fpts]
    res["exposure_s"] = exposure
    res["count_rate_per_px_s"] = rate_n
    res["field_of_view_nm"] = fov_nm
    res["tile_step_nm"] = step_nm
    res["rings"] = rings
    res["restored"] = "stage, defocus readback and intensity restored; magnification unchanged"
    if debug:
        res["tiles"] = [(t["ij"], t["x"].astype(np.float32)) for t in tiles]
        res["px"] = px; res["x0y0"] = (x0, y0)
    return res
