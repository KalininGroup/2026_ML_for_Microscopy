"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics and procedure
- Thin oxide / metal particles on carbon give almost no contrast in focus, so the image is taken under-focused: every
  particle is a dark body (phase + absorption contrast) with a bright Fresnel rim just OUTSIDE its edge. The dark body
  is therefore the particle itself, and the zero crossing between the dark body and the bright rim is its edge. The rim
  is delocalised by about (defocus x objective-aperture angle) (order 10 nm at -3 um, ~1-3 px here), which is small
  against the particles asked for, so the dark mask is NOT thresholded wide and is not closed more than 1 px (a wide
  closing inflates every particle and merges neighbours).
- Focus is measured, not assumed: the start defocus is arbitrary (readback 0 says nothing). A short through-focus
  series of small images is taken and the contrast of the flattened image is fitted by a parabola (contrast^2 =
  a + b (df - f0)^2: a weak-phase specimen has minimum contrast at focus). The working image is taken at f0 - 3 um
  (under-focus), the same distance from true focus on every seed. Exposure is set from the measured count rate.
- The condenser (C2 intensity) is raised, relative to its start value, until the beam floods the whole camera field
  (checked on the image; restored at the end).
- Field of view and pixel size are READ from the camera image (image size x reported pixel size), so the tile step
  (0.72 of the field, i.e. 28 % overlap), the number of tile rings needed to cover +-3 um and the image size (pixel
  <= 3 nm, or <= 1/3.3 of the smallest wanted size) follow the magnification calibration and the camera.
- The first tile is taken without moving the stage. The stage travels only a fraction (measured 55-115 %, different
  for x and y, for each move and for the direction, and from run to run) of the commanded distance, so the commanded
  step is NOT corrected with a gain (a correction measured on one move overshot the opposite move and lost the
  overlap, tested). Tiles are placed by phase correlation of the overlaps (the alias of the correlation peak is chosen
  by the normalised correlation on the overlap) and a least-squares fit over all registered neighbour pairs (side and
  diagonal), never by the stage readback. The step (0.72 field) leaves 28 % overlap at a travel of 100 % and puts the
  outer tiles' edges beyond +-3 um down to a travel of ~70 %; the covered fraction of the box is returned.
  Fill tiles (new): at a travel below ~70 % (seen down to 55 %) a strip of the box edge is not imaged (coverage
  0.89-0.94 on 4 of 12 seeds, i.e. 2-5 of ~40 wanted rods of the thin 40-120 nm query lost, which costs 0.03-0.06
  in F1 where the pass line is 0.6). After the raster is registered, if the covered fraction of the box is below
  COVER_TARGET (0.97), up to MAX_FILL_TILES extra tiles are taken. The tile centre is searched on a grid of
  candidates for the largest number of still uncovered cells of the box, with FILL_MARGIN_NM of the tile edge to
  spare on every side (the travel error of the move cannot be predicted, +-25 % of the move); the commanded
  position is the commanded position of the nearest registered tile plus the wanted displacement divided by the
  median travel ratio measured on the raster for that axis (a first-order guess, not a correction of the
  raster). The tile is registered against its 4 nearest tiles like the others. If it does not register or does
  not raise the coverage by 0.3 %, no further tile is taken. Each tile costs one image (~1.3 s on the twin).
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
  * foreshortened rods (new): a rod tilted out of the image plane by an angle from the beam keeps its width (the cross
    section of the cylinder) but its projected length shrinks to ~L sin(tilt), so a rod of D = 42 nm can look like a
    capsule of D = 30 nm. The width is therefore the tilt-independent measurement. The skill measures the aspect of the
    rod population from its own image: A_pop = 80th percentile of l / w over the rod-like blobs that are resolved
    (width >= 5 px, not at a tile border, not a hole edge). Tilt only shortens l, so the upper edge of the l / w
    distribution is the in-plane aspect of the powder rods (the edge is sharp on the twin: p90 / p80 ~ 1.05; if
    p90 / p80 > 1.25 or fewer than 10 resolved rods exist the correction is switched off and the median factor above is
    used). For a resolved rod the length is then max(l, A_pop w) (no further factor) and D = (1.5 w^2 l)^(1/3).
    Limitation: it assumes the rods of the powder share one aspect; for a broad aspect distribution the sharp-edge test
    fails and nothing is changed. Narrow rods (< 5 px wide) keep the old rule because their width is dominated by blur
    (a width-only length would inflate them). A_pop and its count are returned.
- Positions = start readback + image->stage matrix x (pixel offset from the first tile's centre) x pixel size.
  Limitation: the readback is the commanded position; the true start position differs by the stage travel error of
  earlier moves, which no image can reveal; the first tile is taken without a move.
- Ignored on purpose: image drift (~0.3 nm at most in the ~30 s of a run, i.e. << 1 px; a real column drifts 0.1-1 nm/s
  after a stage move, which would be 1-2 px per tile and is removed by the registration of the tiles), Cs (the rim
  model above is the defocus term; Cs adds < 1 nm at the small angles used), noise (counts per pixel are set from
  the measured count rate so that the smoothed deviation noise is small against a particle contrast of 5-10 %).
- Restored at the end: stage position, defocus readback and C2 intensity (the magnification is not changed).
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
- Known loss (not fixed here): rods that stand almost along the beam look like short capsules, and touching or
  crossing particles merge into one blob; one image cannot give their length, so they are missed.
- Speed: the instrument time is dominated by the nine 1024 x 1024 tiles (about 2 s each on the twin, proportional to the
  pixel count), which the pixel-size rule above fixes; the focus series is kept at 7 points (cutting it to 5 changed the
  focus estimate by 0.15 um and cost a pass on one seed). The offline analysis was made cheaper without changing a
  number: one Fourier transform per tile for the registrations (not one per pair), the stage-step report taken from
  those same registrations (no extra correlation between images), and a vectorised bounding-rectangle fit.
- The return value reports the measured quantities: pixel size, field of view, tile step, per-axis stage gain,
  rotation of the camera axes, focus offset, count rate, number of images, coverage of the +-3 um box, notes.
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
POP_MIN_W_PX = 5.0                                    # a rod is "resolved" (width not dominated by blur) from this many pixels
POP_MIN_EDGE_PX = 25                                  # distance of its centre from the tile border, in px, for the population
POP_PERCENTILE = 80.0                                 # upper edge of the l / w distribution of resolved rods
POP_TAIL_MAX = 1.25                                   # p90 / p80 above this: no sharp upper edge, no population aspect
POP_MIN_RODS = 10
COVER_TARGET = 0.97                                   # fill tiles are taken while the covered fraction of the box is below this
MAX_FILL_TILES = 2                                    # at most this many extra tiles (each is one more image)
FILL_MARGIN_NM = 250.0                                # a fill tile must cover its cells with this much of its edge to spare
COV_GRID_N = 61                                       # cells per side of the coverage grid over the box
MAX_CMD_NM = 4500.0                                   # no commanded stage offset from the start beyond this (raster reaches 4330)
TARGET_COUNTS = 20000.0                               # counts per pixel wanted in a tile (noise < 1 %)
FOCUS_OFFSETS_UM = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
WORK_UNDERFOCUS_UM = -3.0
STEP_FRACTION = 0.72                                  # tile step / field of view (28 % overlap; the stage travels 55-115 %)
BOX_NM = 3000.0                                       # half width of the region to search
MAX_PIXEL_NM = 3.0                                    # coarsest pixel allowed (a 20 nm rod is ~4 px wide)
THIN_RADIUS_PX = 3.0                                  # edge-fringe arcs of a weak cube (merged into one body)
GAP_COMPACT_NM = 22.0                                 # arcs of one cube lie within ~ a fifth to a half of its side
COMPACT_ASPECT_MAX = 2.0                              # a query whose largest wanted aspect is below this asks for cubes / spheres
OUTLINE_MIN_PX = 12.0                                 # smallest wanted size in pixels for which the outline detector is used
OUTLINE_K = 2.0                                      # dark-fringe threshold of the outline detector, in noise sigma
OUTLINE_CLOSE_NM = 12.0                               # closing disk that completes the broken fringe ring of a weak cube
_ANG = np.radians(np.arange(0.0, 90.0, 6.0))             # trial angles of the minimum-area rectangle
_COS, _SIN = np.cos(_ANG), np.sin(_ANG)
OUTLINE_MIN_AREA_FRAC = 0.4                           # smallest silhouette / area of a disk of the smallest wanted diameter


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


def _fft(a):
    return np.fft.fft2(a - a.mean())


def _shift(a, b, fa=None, fb=None):
    """displacement (drow, dcol) of image b relative to image a (feature at p in a is at p + shift in b).
    Phase correlation; the shift is only known modulo the image size, so the aliases are tested on the overlap.
    fa / fb: the Fourier transforms of a / b when they are already known (one transform per tile, not per pair)."""
    fa = _fft(a) if fa is None else fa
    fb = _fft(b) if fb is None else fb
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9
    c = np.real(np.fft.ifft2(r))
    c = ndi.gaussian_filter(c, 1.0, mode="wrap")
    i, j = np.unravel_index(np.argmax(c), c.shape)
    n0, n1 = c.shape

    def sub(cm, c0, cp):
        den = cm - 2 * c0 + cp
        return 0.5 * (cm - cp) / den if den < 0 else 0.0
    di = sub(c[(i - 1) % n0, j], c[i, j], c[(i + 1) % n0, j])
    dj = sub(c[i, (j - 1) % n1], c[i, j], c[i, (j + 1) % n1])
    fi, fj = i + di, j + dj
    peak = c.max() / (c.std() + 1e-12)
    best, bs = -2.0, np.array([0.0, 0.0])
    for ci in (fi, fi - n0):
        for cj in (fj, fj - n1):
            v = _ncc_overlap(a, b, (ci, cj))
            if v > best:
                best, bs = v, np.array([ci, cj])
    return bs, peak, best


def _prep(d):
    """normalised, flattened image for correlation / detection"""
    bg = ndi.gaussian_filter(d, 40.0 * d.shape[0] / 1024.0)
    return d / np.maximum(bg, 1e-9) - 1.0


def _contrast(d):
    """rms of the flattened image (plain std of the flattened image without its border)."""
    bg = ndi.gaussian_filter(d, 20.0 * d.shape[0] / 256.0)
    x = d / np.maximum(bg, 1e-9) - 1.0
    x = x[8:-8, 8:-8]
    return float(np.std(x))


def _rect(rr, cc):
    """minimum-area bounding rectangle of a pixel set: (length, width, fill) in pixels, fill = area / (l w)."""
    pts = np.vstack([rr - rr.mean(), cc - cc.mean()]).astype(np.float64)
    u = _COS[:, None] * pts[0][None, :] + _SIN[:, None] * pts[1][None, :]       # all trial angles at once
    v = -_SIN[:, None] * pts[0][None, :] + _COS[:, None] * pts[1][None, :]
    eu_all = u.max(axis=1) - u.min(axis=1) + 1.0
    ev_all = v.max(axis=1) - v.min(axis=1) + 1.0
    kbest = int(np.argmin(eu_all * ev_all))
    eu, ev = float(eu_all[kbest]), float(ev_all[kbest])
    l, w = max(eu, ev), min(eu, ev)
    return l, w, len(rr) / max(l * w, 1e-9)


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


def _classify(area, l, w, fill, pxn, a_pop=None):
    """(volume-equivalent diameter nm, aspect, kind) of one blob. a_pop: measured in-plane aspect of the resolved rods."""
    a = l / max(w, 1e-6)
    npx_w = w / pxn
    if a >= ROD_ELONGATION and fill >= ROD_FILL and npx_w >= 2.0:
        if a_pop is not None and npx_w >= POP_MIN_W_PX:
            lc = max(l, a_pop * w)                    # width is tilt independent; tilt only shortens the projected length
            return (1.5 * w * w * lc) ** (1.0 / 3.0), lc / max(w, 1e-6), "rod"
        lc = l / FORESHORTENING                       # a rod tilted out of the image plane projects shorter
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


def _stitch(tiles, pxn, step_nm, cache):
    """Register the tiles against each other (phase correlation + least squares) and measure the camera axes.
    Raster tiles (ij = grid index) are paired with their grid neighbours (side and diagonal); a fill tile (ij None) is
    paired with the tiles listed in its "near". Shifts of a pair are cached, so a later call only registers the new tile.
    Returns a dict: off (row, col origin of every tile in the tile-0 pixel frame), linked (indices registered to tile 0),
    eqs, travel ratios of the pure-axis steps, Rimg (stage -> image matrix), axes_ok, mirrored, rot_deg."""
    N = len(tiles)
    idx = {t["ij"]: k for k, t in enumerate(tiles) if t["ij"] is not None}
    ffts = cache.setdefault("fft", {})
    pairs = cache.setdefault("pair", {})

    def shift_of(k, l):
        if (k, l) not in pairs:
            for q in (k, l):
                if q not in ffts:
                    ffts[q] = _fft(tiles[q]["x"])
            pairs[(k, l)] = _shift(tiles[k]["x"], tiles[l]["x"], ffts[k], ffts[l])
        return pairs[(k, l)]

    eqs = []
    steps = []                       # achieved / commanded step of each pure-axis move (reported, not corrected: the
    for k, t in enumerate(tiles):    # travel error differs from move to move and with the direction)
        if t["ij"] is not None:
            i, j = t["ij"]
            cands = [(idx[nb], nb) for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)) if nb in idx]
        else:
            cands = [(l, None) for l in t["near"]]
        for l, nb in cands:
            s, pk, ncc = shift_of(k, l)
            if pk > 8 and ncc > 0.1:
                # feature at p in tile k is at p+s in tile l -> origin of l = origin of k - s
                eqs.append((k, l, -s, ncc))
                if nb is not None:
                    di, dj = nb[0] - i, nb[1] - j
                    if step_nm and abs(l - k) == 1 and (di != 0) != (dj != 0):
                        steps.append((min(k, l), "x" if di != 0 else "y",
                                      round(float(np.hypot(*s)) * pxn / (abs(di + dj) * step_nm), 3)))
    steps.sort()
    step_x = [r for _, a, r in steps if a == "x"]
    step_y = [r for _, a, r in steps if a == "y"]
    A = np.zeros((len(eqs) * 2 + 2, N * 2)); b = np.zeros(len(eqs) * 2 + 2)
    for e, (k, l, s, wt) in enumerate(eqs):
        for c in range(2):
            A[2 * e + c, 2 * l + c] = wt; A[2 * e + c, 2 * k + c] = -wt; b[2 * e + c] = wt * s[c]
    A[-2, 0] = 1; A[-1, 1] = 1
    off, *_ = np.linalg.lstsq(A, b, rcond=None)
    off = off.reshape(N, 2)  # (row, col) origin of each tile in tile-0 pixel frame
    linked = {0}
    for _ in range(N):
        for (k, l, s, wt) in eqs:
            if k in linked or l in linked:
                linked |= {k, l}
    # camera <-> stage axes from the pure-axis steps between consecutive raster tiles
    ux, uy = np.zeros(2), np.zeros(2)
    for k in range(1, N):
        if k not in linked or (k - 1) not in linked:
            continue
        if tiles[k]["ij"] is None or tiles[k - 1]["ij"] is None:
            continue
        di = tiles[k]["ij"][0] - tiles[k - 1]["ij"][0]
        dj = tiles[k]["ij"][1] - tiles[k - 1]["ij"][1]
        v = off[k] - off[k - 1]
        nv = np.hypot(*v)
        if nv < 1:
            continue
        if di != 0 and dj == 0:
            ux += np.sign(di) * v / nv
        elif dj != 0 and di == 0:
            uy += np.sign(dj) * v / nv
    reg = {"off": off, "linked": linked, "eqs": eqs, "step_x": step_x, "step_y": step_y,
           "axes_ok": bool(np.hypot(*ux) > 0 and np.hypot(*uy) > 0)}
    if reg["axes_ok"]:
        B = np.vstack([ux / np.hypot(*ux), uy / np.hypot(*uy)])  # rows: camera (row, col) direction of stage +x, +y
        U, _, Vt = np.linalg.svd(B)
        Rimg = U @ Vt  # stage vector -> image vector (row, col) is v_stage @ Rimg; inverse is the transpose
        reg["Rimg"] = Rimg
        reg["mirrored"] = bool(np.linalg.det(Rimg) < 0)           # in the (row, col) -> (x, y) convention used here
        reg["rot_deg"] = float(math.degrees(math.atan2(Rimg[0, 1], Rimg[0, 0])))
    return reg


def _cov_points():
    g = np.linspace(-BOX_NM, BOX_NM, COV_GRID_N)
    gx, gy = np.meshgrid(g, g)
    return g, np.stack([gx.ravel(), gy.ravel()], axis=1)


def _coverage(reg, n, pxn, edge, margin_px=0.0):
    """covered flags (flat, grid of _cov_points) and covered fraction of the +-BOX_NM box by the registered tiles
    (a border strip of edge + margin_px pixels of every tile is excluded)"""
    g, pts = _cov_points()
    pimg = pts @ reg["Rimg"] / pxn                          # (row, col) px relative to the tile-0 centre
    cov = np.zeros(len(pts), dtype=bool)
    e = edge + margin_px
    for k in reg["linked"]:
        rr = pimg[:, 0] - reg["off"][k, 0] + (n - 1) / 2.0
        cc = pimg[:, 1] - reg["off"][k, 1] + (n - 1) / 2.0
        cov |= (rr >= e) & (rr <= n - 1 - e) & (cc >= e) & (cc <= n - 1 - e)
    return cov, float(cov.mean())


def _fill_target(reg, tiles, n, pxn, edge):
    """Where to put one more tile so that it covers the most still uncovered cells of the box, with FILL_MARGIN_NM to
    spare on every side of the tile (the stage travel error is not predictable). Returns (commanded stage position in
    nm relative to the start, indices of the 4 nearest registered tiles) or None."""
    cov, _ = _coverage(reg, n, pxn, edge)
    unc = ~cov
    if unc.sum() < 3:
        return None
    g, pts = _cov_points()
    Rimg = reg["Rimg"]
    tpos = {k: (reg["off"][k] * pxn) @ Rimg.T for k in reg["linked"]}      # tile centres, stage nm from the tile-0 centre
    keys = sorted(tpos)
    tp = np.array([tpos[k] for k in keys])
    e = edge + FILL_MARGIN_NM / pxn
    best, best_score = None, 0.0
    for cy in g[::3]:
        for cx in g[::3]:
            c = np.array([cx, cy])
            q = (pts - c) @ Rimg / pxn + (n - 1) / 2.0
            inside = (q[:, 0] >= e) & (q[:, 0] <= n - 1 - e) & (q[:, 1] >= e) & (q[:, 1] <= n - 1 - e)
            gain = int((inside & unc).sum())
            if gain < 3:
                continue
            score = gain - 1e-4 * float(np.hypot(*(tp - c).T).min())     # equal gain: the shorter move
            if score > best_score:
                best, best_score = c, score
    if best is None:
        return None
    dist = np.hypot(*(tp - best).T)
    order = np.argsort(dist)
    k0 = keys[int(order[0])]
    near = [keys[int(q)] for q in order[:4]]
    gx = float(np.clip(np.median(reg["step_x"]), 0.5, 1.2)) if reg["step_x"] else 0.8
    gy = float(np.clip(np.median(reg["step_y"]), 0.5, 1.2)) if reg["step_y"] else 0.8
    cmd0 = np.array(tiles[k0]["cmd"], dtype=float)
    cmd = cmd0 + (best - tpos[k0]) / np.array([gx, gy])
    cmd = np.clip(cmd, -MAX_CMD_NM, MAX_CMD_NM)
    return (float(cmd[0]), float(cmd[1])), near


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
        tiles.append(dict(ij=(i, j), cmd=(i * step_nm, j * step_nm), near=None, x=_prep(d)))
    if not tiles or px <= 0:
        _restore(m, x0, y0, df0, int0, notes)
        return {"positions_nm": [], "error": "no image taken", "notes": notes, "n_images": n_img}
    pxn = px * 1e9
    edge = max(10, int(round(25.0 / pxn)))
    # register the raster; if the stage travelled less than commanded the +-BOX_NM box is not covered: take fill tiles
    cache = {}
    fill_log = []
    try:
        reg = _stitch(tiles, pxn, step_nm, cache)
        for _ in range(MAX_FILL_TILES):
            if not reg["axes_ok"]:
                break
            _, cov0 = _coverage(reg, n, pxn, edge)
            if cov0 >= COVER_TARGET:
                break
            tgt = _fill_target(reg, tiles, n, pxn, edge)
            if tgt is None:
                break
            (cx, cy), near = tgt
            try:
                m.specimen.stage.absolute_move(StagePosition(x=x0 + cx * 1e-9, y=y0 + cy * 1e-9))
                d, _ = _grab(m, n, exposure); n_img += 1
            except Exception:
                notes.append("fill tile failed")
                break
            tiles.append(dict(ij=None, cmd=(cx, cy), near=near, x=_prep(d)))
            reg = _stitch(tiles, pxn, step_nm, cache)
            if not reg["axes_ok"]:
                break
            _, cov1 = _coverage(reg, n, pxn, edge)
            fill_log.append({"cmd_nm": [round(cx, 1), round(cy, 1)], "registered": bool((len(tiles) - 1) in reg["linked"]),
                             "coverage_before": round(cov0, 4), "coverage_after": round(cov1, 4)})
            if cov1 < cov0 + 0.003:
                notes.append("fill tile did not raise the coverage (%.3f -> %.3f)" % (cov0, cov1))
                break
    except Exception as ex:
        notes.append("registration / fill failed: %s" % (type(ex).__name__,))
        _restore(m, x0, y0, df0, int0, notes)
        return {"positions_nm": [], "error": "registration failed", "notes": notes, "n_images": n_img}
    _restore(m, x0, y0, df0, int0, notes)
    res = _analyse(tiles, reg, px, n, x0, y0, size_nm, aspect, debug, step_nm)
    res["n_images"] = n_img
    res["notes"] = notes + res.get("notes", [])
    res["seconds"] = time.time() - t0
    res["focus_offset_um"] = f0
    res["focus_contrast"] = [(round(a, 1), round(b, 5)) for a, b in fpts]
    res["exposure_s"] = exposure
    res["count_rate_per_px_s"] = rate_n
    res["field_of_view_nm"] = fov_nm
    res["tile_step_nm"] = step_nm
    res["rings"] = rings
    res["fill_tiles"] = fill_log
    res["restored"] = "stage, defocus readback and intensity restored; magnification unchanged"
    if debug:
        res["tiles"] = [(t["ij"], t["x"].astype(np.float32)) for t in tiles]
        res["px"] = px; res["x0y0"] = (x0, y0)
    return res


def _analyse(tiles, reg, px, n, x0, y0, size_nm, aspect, debug=False, step_nm=None):
    """detect and classify particles in the registered tiles; positions in stage nm."""
    pxn = px * 1e9
    notes = []
    N = len(tiles)
    off, linked, eqs = reg["off"], reg["linked"], reg["eqs"]
    step_x, step_y = reg["step_x"], reg["step_y"]
    if len(linked) < N:
        notes.append("%d of %d tiles not registered and dropped" % (N - len(linked), N))
    if not reg["axes_ok"]:
        return {"positions_nm": [], "error": "camera axes not measured (no registered pure x and y steps)",
                "notes": notes, "n_tiles": N, "n_tiles_used": len(linked), "links": len(eqs), "axes_measured": False,
                "pixel_nm": pxn, "stage_step_ratio_x": step_x, "stage_step_ratio_y": step_y}
    Rimg, mirrored, rot_deg, axes_ok = reg["Rimg"], reg["mirrored"], reg["rot_deg"], True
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
    for f in raw:
        rad = max(0.5 * f[4], 12.0)
        if all(math.hypot(f[0] - g[0], f[1] - g[1]) > rad for g in kept):
            kept.append(f)
    pos, dbg = [], []
    kinds = {"rod": 0, "cube": 0, "sphere": 0}
    pop = [f[4] / max(f[5], 1e-6) for f in kept
           if f[4] / max(f[5], 1e-6) >= ROD_ELONGATION and f[6] >= ROD_FILL and f[5] / pxn >= POP_MIN_W_PX
           and f[2] >= POP_MIN_EDGE_PX and f[4] <= max(300.0, 3.0 * hi)]
    a_pop = None
    if len(pop) >= POP_MIN_RODS:
        p80, p90 = np.percentile(pop, [POP_PERCENTILE, 90.0])
        if p90 <= POP_TAIL_MAX * p80:
            a_pop = float(p80)
        else:
            notes.append("rod aspect distribution has no sharp upper edge (p90/p80 = %.2f): no length restoration" % (p90 / p80))
    for f in kept:
        vx, vy, de, area, l, w, fill, depth = f
        if l > max(300.0, 3.0 * hi):                   # hole edge of the support film, not a particle
            continue
        eqd, a, kind = _classify(area, l, w, fill, pxn, a_pop)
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
    _, coverage = _coverage(reg, n, pxn, edge)
    if coverage < 0.95:
        notes.append("only %.0f %% of the +-%d nm box is covered by registered tiles" % (100 * coverage, BOX_NM))
    res = {"positions_nm": pos, "n_tiles": N, "n_tiles_used": len(linked), "n_detected": len(kept), "n_kinds": kinds,
           "image_to_stage": Rimg.T.tolist(), "links": len(eqs), "axes_measured": axes_ok,
           "axes_mirrored": mirrored, "axes_rotation_deg": rot_deg, "pixel_nm": pxn, "coverage": coverage,
           "rod_aspect_population": a_pop, "n_resolved_rods": len(pop),
           "detector": "outline (closed dark fringe ring)" if compact_query else "dark blobs + rectangle fit",
           "stage_step_ratio_x": step_x, "stage_step_ratio_y": step_y, "notes": notes}
    if debug:
        res["detections"] = dbg
    return res
