"""find_particles: list the powder particles of a wanted size and aspect ratio within +-3 um of the start view.

Version note (loop 6 try 1): this file is the loop 4 try 3 skill. Against the loop 3 try 3 skill (loop 6 try 0, which
gave F1 0.335 / 0.351 on two round 20-60 nm seeds and 0.372 on a 20-60 nm rod seed, 0 of 3 passed) it ADDS only the rod
(needle) path improvements described below (hole-rim veto, asymmetric size window, aspect >= stated lower limit, >= 2
views); the round-particle path (detection, size estimate, selection) is code-identical to loop 3 try 3. The loop 4
try 1 focus step for 10-30 nm particles is NOT in this file (it was withdrawn: no gain, 1.6x texture noise, +40 s).
All numbers quoted below come from offline ground-truth analyses of the factory, never from the skill itself, and
single-seed design numbers read 10-20 % high against graded runs. No task class is claimed to pass F1 >= 0.6.

Change in this version (loop 4 try 3; rod / needle tasks only, round-particle tasks are untouched)
- Physical cause (ground truth was used only offline to find it; the skill does not use it): the size of a rod comes from
  the outline of an object only 1.5-4 px wide, taken at half of the (noise-biased) depth of its darkest pixel. The
  estimate is therefore noisy AND biased low: on the rod task of seed 257 the estimated volume-equivalent diameter was
  ~0.6 x the true one (offline, one seed), and 105 of the 123 wanted rods that had a candidate were rejected as "too
  small" by the symmetric size window. Aspect ratio, in contrast, was unbiased on the median (ratio 0.97, wide scatter).
- Fix 1 (size window, asymmetric): a candidate is accepted when its size estimate lies within NEEDLE_K_LO = 2 measured
  one-view scatters below the wanted lower limit (a 2-sigma acceptance for a noisy estimate that is known to err low),
  and within 1 scatter above the upper limit. The scatter is measured in the images (objects seen in >= 2 views, as
  before), not fitted; with 0.165 it gives lower limit 0.67 x size_min.
- Fix 2 (aspect): the measured aspect must reach the stated lower limit (before 0.8 x). A noisy ring around a round
  object or a rim piece often has a measured aspect of 2.4-3 and made up a large part of the false list.
- Fix 3 (persistence): a rod must be reproducible. A real rod is seen again in every overlapping tile (independent shot
  noise) and gives several peaks along its length, whereas a shot-noise or texture peak does not repeat. A candidate
  must have at least NEEDLE_MIN_VIEWS = 2 merged detections. Cost: a rod lying in the part of the area covered by a
  single tile and giving a single peak is lost (included in the offline recall below).
- Offline replay on the saved candidates of seed 257 (before the rim veto, selection only, grader matching): the old
  rule gave P 0.33 / R 0.41 / F1 0.37; fixes 1-3 give P 0.43 / R 0.61 / F1 0.51. The rim veto (previous version) raised
  the precision of a graded run by ~0.13 on top. These are offline numbers on ONE seed; the design numbers of earlier
  tries read 10-20 % high against the graded runs, so no pass is claimed. If the 2-sigma side is wrong for another
  estimator bias, the measured scatter limits it to at most 0.5 x size_min.
- Not changed: round-particle tasks (aspect < 2): detection, size estimate and selection are as in the previous version.
  Au 10-30 nm (aspect 1-1.6) remains below the detection limit of the amplitude contrast at an acceptable dose (six
  tries, F1 ~ 0.02): the skill returns what passes its threshold and says so in `note`.

Change in the previous version (loop 4 try 2): support-film edges (rims of the holes) no longer produce particle candidates.
- Cause (physical; ground truth was used only offline to find it, the skill does not use it): the specimen is a thin
  support film with round holes 1-2.4 um across. A hole is ~0.2 % brighter than the film (large-scale step, measured:
  step ~6 x the noise of a 48 nm smoothed image), and its edge carries a thin dark line of film thickness steps and
  Fresnel fringes. The matched filter finds a chain of dark "particles" along every edge, and a long thin dark line
  also passes the rod test (aspect >= 3) with a rod-like volume. On the rod task of seed 257 about 150 of the 382
  returned positions lay on hole edges and only 5-8 of them matched a wanted rod (a normal match rate is 38 %),
  i.e. ~40 % of the list was false and nothing was wanted there. (Earlier attempts masked every large-scale
  brightness step plus dropped weak peaks; that covered 13 % of the frame and removed real cubes, so it was dropped.
  This version only uses long, connected, narrow edge structures.)
- Procedure (`_rim_distance`, per tile, image only): smooth the tile with sigma = 48 nm, take the gradient magnitude
  g, threshold at RIM_K x the median of g of that tile (the median is the local texture / shot-noise level, a Rayleigh
  scale: 3.5 x median = ~4 sigma of the gradient noise, so the threshold follows the dose and the specimen), keep
  only connected structures whose skeleton is longer than 800 nm (a hole edge is micrometres long; a particle, a
  rod <= 0.7 um or a cluster is compact), and drop candidates closer than RIM_LIM_NM to such a structure. Without a
  hole in the tile the mask is empty. It is applied to the rod (needle) path; for round particles it is switched by
  RIM_ROUND (see the return value `rim_applied`). The fraction of the tile masked and the number of dropped
  candidates are reported (`rim_mask_fraction`, `n_rim_dropped`).
- Cost of a wrong veto: a wanted particle sitting exactly on a hole edge is lost (5-8 of ~140 matches on seed 257, 4 %).
- Measured end to end on the twin (one run per seed, same code otherwise): seed 257 (rods 20-60 nm, 15000x): returned
  382 -> 226, matched 137 -> 132 of 286, F1 0.41 -> 0.52 (precision 0.36 -> 0.58, recall 0.48 -> 0.46). Seed 439
  (rods 40-120 nm, 11000x): 43 returned, 9 matched of 39 (F1 0.22, the earlier runs of the unchanged code gave 0.18-0.24:
  no visible change, the rim is not the main false-positive class there). So the rod task is NOT solved: the recall
  (~0.45) and the noisy width / length of a 3-4 px wide rod remain the limit. No claim that rods pass F1 >= 0.6.
- Round particles: the same veto applied offline to the returned list of seed 7 (20-60 nm, aspect 1-1.6) flagged 36 of
  399, 23 of them matched (64 % vs 71 % overall), so it would cost matches there; RIM_ROUND stays False.
- Everything else (calibration, tiling, registration, detection, size / aspect selection) is unchanged.

Status of the previous version (loop 3 try 3): the scored behaviour is IDENTICAL to loop 3 try 2 (USE_EXTENT_SIZE = False).
An extent-based size estimator for round particles was built and tested end to end on the twin, was WORSE, and is kept
in the file only switched off, so the next try can start from the measurements below:
- end to end, same session: seed 7 (20-60 nm round): edge-radius estimator 410 returned / 270 matched / F1 0.629;
  extent estimator 760 returned / 270 matched / F1 0.447. Seed 175 (40-120 nm round): 87 / 68 / 0.571 against
  225 / 58 / 0.309. The offline single-tile gain (below) did not carry over: the extent estimate is biased HIGH
  (median 1.24 x true, IQR 1.0-1.77), so the much more numerous smaller unwanted particles enter the window, and
  recall did not rise. A bias-free estimator measured from the images (not a factor fitted to ground truth) is needed.
- What stays valid: with the edge-radius estimator 415 of 449 wanted particles of seed 7 (125 of 151 on seed 175)
  have a candidate within the allowed error, but only 270 (68) are returned; 121 (56) of the missed ones are rejected
  as "too small" because the edge-radius size of an outline-type cube is ~0.5 x the true size, and 80 on seed 7 because
  the aspect of the thin outline is > 2. So the open work is the size / aspect estimate of weak outline-type cubes.
- Detection itself is fine (|z| median 14-19 on seed 7, 7-8 on seed 175). The wanted particles are of two kinds in
  the images: black, strongly absorbing discs (plateau, half-maximum edge works) and weak cubes that are a dark outline
  with a bright fringe and a nearly transparent interior (a plateau does not exist).

Tried and disabled (loop 3 try 3; round-particle tasks only, i.e. aspect range below 2)
- Cause (physical, checked offline with ground truth on seed 7, tile 0: 271 candidates, 186 on a real particle, 116
  wanted; the skill does not use ground truth): most MgO cubes are weak amplitude objects that appear as a thin dark
  OUTLINE (edge contrast plus a bright fringe) with an interior that is almost as bright as the support. The old size
  estimate (`_edge_radius`) assumes a uniformly dark disc: it takes the mean contrast of the centre as the plateau and
  the radius where the azimuthal profile falls to half of it. For an outline object the centre is not dark, so the
  estimate collapses to the ring width (median estimated / true equivalent diameter 0.53, IQR 0.35-0.92), and 121 of
  the 145 wanted particles that had a candidate but were not returned on seed 7 were rejected as "too small" (80 more
  by an outline aspect > 2 that is only noise of a thin ring).
- New size and aspect for round-particle tasks: the EXTENT of the disturbance. Mask |smoothed relative contrast| > 2.5
  sigma (sigma = robust noise of the smoothed frame, measured in each tile; dark edge and bright fringe both count),
  close 1 px, fill the holes (the transparent interior), take the component under the matched-filter peak. Equivalent
  diameter and aspect come from its area and second moments. The mask edge lies about the blur / fringe width (~1 px)
  outside the true edge, which about cancels the area-to-volume factor of a cube (1.1) at 8-12 px, so no extra factor
  is used (the three factors 1.0 / 1.1 / 1.2 were compared offline on that one tile: 1.0 was best; this is a weak
  choice, stated here). Offline on the same tile (single view, size window only): median estimated / true size 1.24
  (IQR 1.01-1.77) instead of 0.53, precision / recall / F1 0.64 / 0.52 / 0.57 instead of 0.35 / 0.24 / 0.28. The
  median ratio is still biased high for the weakest objects (the wings of the mask), which is not corrected.
- Position of a round particle is the matched-filter peak (the best-fitting disc centre) instead of the centroid of the
  half-depth outline, which is biased towards the dark edge of an outline object.

Change in the previous version (loop 3 try 2; only the needle / rod branch)
- Cause (physical): a rod of length L gives several intensity peaks along its axis (and one more in every overlapping
  tile), up to ~L/2 apart. The old merge radius (0.6 x equivalent diameter, ~12 nm for a 20 nm rod) kept them as
  separate objects, so one rod was returned 2-3 times; the grader counts every repeat as a false positive. Offline
  (ground truth used only to find this, not in the skill) 48 of 259 returned rod positions of one seed were repeats on
  an already-matched rod, against 2 of 112 for round particles. Now the merge radius of needles is half the shorter
  estimated rod length (L = eq (aspect^2 / 1.5)^(1/3) from the cylinder volume).
- The size of a rod comes from the outline of a ~3-4 px wide object and is noisy. The size window is widened by the
  one-view scatter of the size estimate, MEASURED in the images from objects seen in >= 2 overlapping views (median of
  std/mean of their per-view sizes, capped at 25 %, 10 % if fewer than 8 such objects), instead of the former fixed
  10 %. Round particles keep the exact window: widening it lowered F1 offline. A random scatter is corrected here, a
  possible bias of the estimate is not (not measurable from images alone).
- Not solved: Au 10-30 nm (below the detection limit at an acceptable dose, see below), rod precision (rims and other
  objects), the size noise of cubes. No claim that every task passes F1 >= 0.6.

Cause fixed in the previous version (loop 2 try 3; ground truth was used only offline to find it)
- The whole mosaic was rigidly rotated by ~0.011 rad (0.65 deg) against the grader's frame, so the position error grew
  linearly with the distance from the start view (median 15 nm within 1 um, 54 nm beyond 3 um; the allowed error of a
  40 nm cube is 25 nm). Rotating the same candidate list by that angle changed matches on seed 175 from 23 to 66 of
  109 returned (precision 0.21 -> 0.61, recall 0.15 -> 0.44) with the detector untouched.
- Physics of the cause: the stage undershoots every commanded step by a random 5-45 % PER AXIS and PER MOVE (measured on
  the twin: along-scale 0.55-1.0), so the position after a move is not the commanded one. A move along ONE stage axis
  keeps a tiny lateral error (~0.1 deg, 7-10 nm over 4 um), but a move that changes x and y at once picks up the
  independent scale errors of both axes as a large lateral error (60-320 nm over 2-3.5 um). The old calibration made
  its second step diagonal ((step, 0) -> (0, step)) and measured it against the frame at the start, so the unknown x
  undershoot of the first move rotated the y axis by ~2 deg and the measured image rotation was off by ~0.65 deg.
  Now the image-to-stage axes are calibrated with SINGLE-AXIS steps only (+x, +y, -x, -y), each registered against the
  image taken just before it (the real displacement is read from the images, never from the commanded value), the
  direction of each axis is the unit vector of its measured image shift, the +/- pairs are averaged, and the
  orthogonality of the two axes is reported. The scale per axis is random and is not used for positions at all: the
  tiles are registered against each other, and the pixel size comes from the camera metadata.

Physics (bright-field imaging)
- Bright-field TEM of MgO cubes / ZnO rods / Au spheres on a thin support. The contrast of most MgO cubes is weak
  amplitude (mass-thickness / diffraction) contrast: a matched disc filter gives only a few sigma for the median wanted
  cube. The noise is shot noise (counts are ~10 per electron), so the detectability grows as sqrt(dose). The skill
  therefore spends dose: each tile is the SUM of up to 4 frames (~1.2e6 counts per pixel in total, set from the
  measured count rate). One frame cannot be longer: the camera clips near 5.1e5 counts per pixel, so each frame is
  exposed until its brightest part reaches 70 % of that.
- The image is rotated and mirrored against the stage frame by an amount that depends on the instrument and the
  magnification (a real instrument also rotates the image with magnification). So the stage-axes matrix (rotation,
  mirror) is measured at the WORKING magnification, never assumed.
- Objective focus, aperture, beam shift / tilt are not touched. A focus scan on MgO cubes (46000x, one seed) and an
  objective aperture (40 um; support texture noise rose ~5x) did not help in earlier loops; Au spheres and rods were
  not tested for focus, so no claim is made for them.
- Detection: image / smooth background - 1 (relative contrast, dark < 0). For a few disc radii spanning the wanted
  sizes, the response is (mean in disc) - (mean in a surrounding ring), divided by its own robust (MAD) noise of the
  frame -> a z-score map; peaks below -Z_THR are particles. Round particles: the size is the radius at which the
  azimuthal profile around the peak falls to half of its central plateau (`_edge_radius`) times VOL_FACTOR (volume-
  equivalent diameter, a cube is 1.1 x the area-equivalent diameter of its projection). Aspect from second moments of
  the half-depth outline. Rods: cylinder volume-equivalent diameter from length and width. Peaks with no measurable
  edge are `weak` and are not returned.
- Size noise: the edge-radius size of one view has a shot-noise spread (interquartile range ~20 nm for true 40-50 nm
  cubes) comparable to the width of the wanted range, so after the frame fix recall was limited by it (127 of 151 wanted
  cubes had a candidate within tolerance, only ~74 were selected). Overlapping tiles see a particle 1-5 times with
  independent noise; `_merge_views` therefore averages size and aspect over all non-weak views (sqrt(n) less noise).
  With the averaging, end to end, seed 175 gave 96 returned / 64 matched (F1 0.52): no visible gain over the run
  without it (112 / 72, F1 0.55), the difference is within the run-to-run scatter.
- Status (honest, measured on the twin with the single-axis calibration): seed 175 (MgO cubes 40-120 nm, 11000x, 26
  images, 75 s) returned 96, matched 64 of 151, F1 0.52 (F1 0.20 with the old calibration); the residual rotation of the
  mosaic against the true positions fell from 0.65 deg to 0.09 deg and the median position error is 5-10 nm at every
  distance from the start. Seed 97 (ZnO rods 20-60 nm, 15000x, 26 images, 64 s) returned 299, matched 111 of 285, F1
  0.38 (old: 0.011); the measured image rotation was -95.9 / -96.0 deg on three seeds (old single estimates scattered
  between -95 and -107 deg). Seed 439 (rods 40-120 nm, aspect 3-50, 11000x, 26 images, 67 s): returned 51, matched 9
  of 39, F1 0.20. Nothing passes F1 >= 0.6.
- Where the rods fail (ground truth used offline only, seed 439): detection is not the limit, 36 of the 39 wanted rods
  have a candidate within the allowed error. The size and aspect measured from the thresholded outline of a rod only
  ~4 px wide are too noisy (a rod of true equivalent diameter 44 nm and aspect 5 comes back as 15-90 nm and aspect
  1.2-9.4), so the selection takes many neighbouring rods of the wrong size and misses many wanted ones. A better
  width / length estimator (not a shifted size window) is the open work; false positives along bright-patch rims
  (seen in earlier tries) add to it.
- Au / 10-30 nm particles: the matched-disc response of the wanted particles was measured at six defocus values from
  -1.8 um to +0.45 um (seed 468, 28500x, 1024 px, one 4 s frame of 1.2e5 counts per pixel, shot noise 0.001). The
  median response was 0.2 to -0.8 sigma at every focus, including true focus (0.1 sigma), and at most 8 % of them
  passed 3 sigma. So focus is not what hides them; at the dose of this skill (up to 9x more) the median would still be
  about 2 sigma, below the 5 sigma threshold, i.e. these particles cannot be found from the amplitude contrast at an
  acceptable dose. The skill returns whatever passes its threshold and makes no claim that it works for them.

Procedure
1. Spread the beam (condenser intensity away from crossover until the camera is lit uniformly). Reference frame R0 at
   the start magnification (its centre is the stage readout at the start = the position frame).
2. Choose the magnification so that the smallest wanted particle is ~5 px across. Spread again. Link frame at the start
   stage position, registered against R0 (removes the magnification-dependent image offset).
3. Measure the stage axes at the working magnification: four single-axis steps of 0.25 field of view, each registered
   against the previous image.
4. Tile the +-3 um square with >= 30 % overlap, stage commands scaled by the measured matrix, every tile registered
   against the already placed tiles (the stage does not land where commanded, 20-500 nm).
5. Detect in every tile, drop objects at the tile border, merge the views of the overlaps (position of the most
   central view, size and aspect averaged), keep those inside the square whose size and aspect fit, return
   positions (nm, skill frame).
6. Restore magnification, intensity and stage x, y. Defocus, beam shift / tilt, spot size, stage tilt are never touched.

Ignored on purpose (with estimate): specimen drift during the run (a real stage drifts ~0.1-1 nm/s after a move; the
tiles are registered to each other so it appears as a small tile error, < 10 nm, well below 0.5 x diameter + 5 nm);
Cs / focus-dependent contrast reversal (only matters for particles < 10 nm at this resolution); the residual lateral
error of a single-axis stage move (~0.1 deg = 5-7 nm at 3 um, measured on the twin; a real stage has a comparable
axis non-orthogonality); the electron dose is up to 4 frames x 9 s per tile at a spread beam (about 2 e/A2/s and ~50
e/A2 per tile at 11000x, but ~7 e/A2/s and ~250 e/A2 per tile at 28500x because the count target is per pixel; 2-4x
that with the overlaps; counts per electron taken as ~10, from the noise level, not independently measured); the
specimen is an inorganic powder (MgO / ZnO / Au) on a support: a normal imaging dose for such crystals. The return
value reports the exposure, the count rate, the measured axes and the number of images.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from scipy import signal
from skimage import feature, measure, morphology, transform

SKILL = {
    "name": "find_particles",
    "task": "find_particles",
    "instrument": "TEM",
    "description": "Tile the +-3 um around the start view with long-exposure flat-field bright-field images, register "
                   "the tiles (stage axes calibrated with single-axis steps), find dark particles with a matched disc "
                   "filter and return those matching size_nm (volume-equivalent diameter) and aspect.",
    "parameters": {"size_nm": "[min, max] equivalent diameter (nm)", "aspect": "[min, max] aspect ratio"},
}

HALF_REGION_NM = 3000.0
MARGIN_NM = 200.0
COUNT_AIM = 1.2e6           # mean counts per pixel and tile aimed at (shot noise sets the detectability)
SATURATION = 5.0e5          # the camera clips near 5.1e5 counts per pixel (measured with a 9 s frame)
FILL = 0.70                 # brightest pixel of one frame may reach this fraction of the saturation level
N_REP_MAX = 4               # frames summed per tile
T_MIN, T_MAX = 0.3, 9.0     # exposure limits of one frame (s); the camera accepts 0.001-10 s
Z_THR = 5.0                 # detection threshold (sigma of the matched filter response)
VOL_FACTOR = 1.1            # volume-equivalent diameter / area-equivalent diameter (a cube: 1.24 / 1.13)
EDGE_FRAC = 0.5             # the edge of a particle is where the radial profile has fallen to this fraction of its
                            # plateau (half maximum = the edge of a blur-free uniform object)
USE_EXTENT_SIZE = False     # extent-based size for round particles: tested, worse end to end (see docstring), so off
EXT_SIGMA = 2.5             # extent mask: |smoothed contrast| > EXT_SIGMA x noise (2.5 sigma: 1.2 % of pure-noise pixels)
SCALE_STEP = 1.25           # ratio of neighbouring matched-filter scales
Z_MIN = 9.0                 # registration significance
AXIS_STEP_FRAC = 0.25       # single-axis calibration step as a fraction of the field of view
RIM_SIGMA_NM = 48.0         # smoothing of the large-scale brightness for the support-edge (hole rim) finder
RIM_K = 3.5                 # edge pixels: gradient > RIM_K x median gradient of the tile (~4 sigma of its noise)
RIM_LEN_NM = 800.0          # an edge is a connected structure with a skeleton at least this long
RIM_LIM_NM = 30.0           # candidates closer than this to an edge structure are dropped
RIM_ROUND = False          # also apply the edge veto to round-particle tasks
NEEDLE_K_LO = 2.0            # rods: accept a size estimate down to (1 - K x measured scatter) x size_min
NEEDLE_MIN_VIEWS = 2        # rods: a candidate needs this many merged detections (persistence test)


# ----------------------------------------------------------------------------------------------------------------
# camera / instrument helpers
# ----------------------------------------------------------------------------------------------------------------
def _acq(m, n, t):
    from autoscript_tem_microscope_client.enumerations import CameraType
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(n), float(t))
    return np.asarray(img.data, dtype=np.float64), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _acq_sum(m, n, t, reps):
    """Sum of `reps` identical frames (dose without saturating the camera)."""
    tot = None
    px = 0.0
    for _ in range(int(reps)):
        im, px = _acq(m, n, t)
        tot = im if tot is None else tot + im
    return tot, px


def _stage_xy_nm(m):
    p = m.specimen.stage.position
    return np.array([p.x * 1e9, p.y * 1e9], dtype=float)


def _move_stage_nm(m, xy_nm):
    from autoscript_tem_microscope_client.structures import StagePosition
    m.specimen.stage.absolute_move(StagePosition(x=float(xy_nm[0]) * 1e-9, y=float(xy_nm[1]) * 1e-9))


def _lit_ok(img):
    """The whole frame is lit: darkest 1/16-block of the frame is not much darker than the brightest one."""
    n = img.shape[0]
    b = n // 16
    blocks = img[:b * 16, :b * 16].reshape(16, b, 16, b).mean(axis=(1, 3))
    return bool(blocks.max() > 0 and blocks.min() >= 0.45 * blocks.max())


def _spread_beam(m, i_start):
    """Condenser intensity at which the camera is uniformly lit (beam spread beyond the field of view)."""
    o = m.optics
    for di in (0.0, -0.08, -0.14, -0.20, -0.26, -0.32, 0.08, 0.14, 0.20, 0.26, 0.32):
        i = i_start + di
        if i < 0.02 or i > 0.98:
            continue
        o.intensity = i
        img, _ = _acq(m, 256, 0.1)
        if _lit_ok(img):
            return i, True, float(img.mean())
    o.intensity = i_start
    return i_start, False, 0.0


# ----------------------------------------------------------------------------------------------------------------
# image processing helpers
# ----------------------------------------------------------------------------------------------------------------
def _flat(img):
    """Relative contrast image / smooth background - 1 (dark particles negative)."""
    n = img.shape[0]
    b = 8 if n % 8 == 0 else 4
    small = img.reshape(n // b, b, n // b, b).mean(axis=(1, 3))
    bgs = ndi.median_filter(small, size=15, mode="nearest")
    bgs = ndi.gaussian_filter(bgs, 2.0, mode="nearest")
    bg = ndi.zoom(bgs, b, order=1)
    bg = np.maximum(bg, 1e-3 * max(float(np.abs(bg).max()), 1.0))
    return img / bg - 1.0


def _rim_distance(img, px_nm):
    """Distance (nm) of every pixel to the nearest support-film edge (hole rim) of one tile; also the masked fraction.
    Edge = long connected structure of the gradient magnitude of the 48 nm smoothed image (see the docstring)."""
    s = ndi.gaussian_filter(np.asarray(img, dtype=float), RIM_SIGMA_NM / px_nm, mode="nearest")
    s = s / max(float(s.mean()), 1e-9)
    gy, gx = np.gradient(s)
    g = np.hypot(gx, gy)
    g[:5, :] = 0.0
    g[-5:, :] = 0.0
    g[:, :5] = 0.0
    g[:, -5:] = 0.0
    base = float(np.median(g[5:-5, 5:-5])) + 1e-15
    lab, n = ndi.label(g > RIM_K * base, structure=np.ones((3, 3), dtype=bool))
    out = np.zeros(g.shape, dtype=bool)
    len_px = RIM_LEN_NM / px_nm
    if n > 0:
        counts = np.bincount(lab.ravel(), minlength=n + 1)
        boxes = ndi.find_objects(lab)
        for li in range(1, n + 1):
            if counts[li] < len_px or boxes[li - 1] is None:       # the skeleton cannot be longer than the pixel count
                continue
            comp = lab[boxes[li - 1]] == li
            if float(morphology.skeletonize(comp).sum()) >= len_px:
                out[boxes[li - 1]] |= comp
    if not out.any():
        return np.full(g.shape, 1e9), 0.0
    return ndi.distance_transform_edt(~out) * px_nm, float(out.mean())


def _reg_image(img):
    c = _flat(img)
    c = ndi.gaussian_filter(c, 1.0)
    s = 1.4826 * float(np.median(np.abs(c - np.median(c)))) + 1e-9
    return np.clip(c, -8 * s, 8 * s).astype(np.float32)


def _window(shape):
    return np.outer(np.hanning(shape[0]), np.hanning(shape[1])).astype(np.float32)


def _xcorr(a, b, max_shift=None):
    """Content at q in a appears at q + d in b. Windowed, normalised FFT cross-correlation with a parabolic sub-pixel
    peak. Returns (d as (col, row) in px, peak value, z-score of the peak against the correlation floor)."""
    w = _window(a.shape)
    a = (a - a.mean()) * w
    b = (b - b.mean()) * w
    cc = np.fft.irfft2(np.conj(np.fft.rfft2(a)) * np.fft.rfft2(b), s=a.shape)
    cc = cc / (math.sqrt(float((a * a).sum() * (b * b).sum())) + 1e-12)
    h, wd = cc.shape
    ccs = np.fft.fftshift(cc)
    lim_r = int(max_shift if max_shift else h // 3)
    lim_c = int(max_shift if max_shift else wd // 3)
    sub = ccs[h // 2 - lim_r:h // 2 + lim_r + 1, wd // 2 - lim_c:wd // 2 + lim_c + 1]
    r, c = np.unravel_index(int(np.argmax(sub)), sub.shape)
    peak = float(sub[r, c])
    mask = np.ones(sub.shape, dtype=bool)
    mask[max(r - 6, 0):r + 7, max(c - 6, 0):c + 7] = False
    bg = sub[mask]
    z = (peak - float(bg.mean())) / (float(bg.std()) + 1e-12)
    dr = dc = 0.0
    if 0 < r < sub.shape[0] - 1:
        p, q, t = sub[r - 1, c], sub[r, c], sub[r + 1, c]
        den = p - 2 * q + t
        dr = 0.5 * (p - t) / den if abs(den) > 1e-12 else 0.0
    if 0 < c < sub.shape[1] - 1:
        p, q, t = sub[r, c - 1], sub[r, c], sub[r, c + 1]
        den = p - 2 * q + t
        dc = 0.5 * (p - t) / den if abs(den) > 1e-12 else 0.0
    return np.array([c - lim_c + dc, r - lim_r + dr], dtype=float), peak, float(z)


def _pair_shift(ra, rb, s_pred, radius_frac=0.4):
    """Content at q in a appears at q + s in b; s is searched within radius_frac * frame around s_pred (col, row, px).
    Normalised (by overlap area) cross-correlation of 2x2-binned frames over all lags with >= 12 % overlap, parabolic
    sub-pixel peak. Returns (s, z) or (None, z) when the peak is not significant."""
    n = ra.shape[0]
    f = 2
    a = ra.reshape(n // f, f, n // f, f).mean(axis=(1, 3))
    b = rb.reshape(n // f, f, n // f, f).mean(axis=(1, 3))
    m = a.shape[0]
    pad = 2 * m
    aa = np.zeros((pad, pad))
    bb = np.zeros((pad, pad))
    aa[:m, :m] = a - a.mean()
    bb[:m, :m] = b - b.mean()
    oo = np.zeros((pad, pad))
    oo[:m, :m] = 1.0
    cc = np.fft.irfft2(np.conj(np.fft.rfft2(aa)) * np.fft.rfft2(bb), s=(pad, pad))
    ov = np.fft.irfft2(np.conj(np.fft.rfft2(oo)) * np.fft.rfft2(oo), s=(pad, pad))
    ccn = cc / (np.maximum(ov, 1.0) * float(a.std() * b.std() + 1e-12))
    lag = np.fft.fftfreq(pad, d=1.0 / pad)                    # integer lags 0..m-1, -m..-1
    lr = lag[:, None] * np.ones((1, pad))
    lc = np.ones((pad, 1)) * lag[None, :]
    rad = radius_frac * m
    valid = (ov >= 0.12 * m * m) & (np.abs(lc - s_pred[0] / f) <= rad) & (np.abs(lr - s_pred[1] / f) <= rad)
    if valid.sum() < 50:
        return None, 0.0
    masked = np.where(valid, ccn, -1e9)
    pr, pc = np.unravel_index(int(np.argmax(masked)), masked.shape)
    peak = float(ccn[pr, pc])
    keep = valid.copy()
    for dr in range(-5, 6):
        for dc in range(-5, 6):
            keep[(pr + dr) % pad, (pc + dc) % pad] = False
    floor = ccn[keep]
    z = (peak - float(floor.mean())) / (float(floor.std()) + 1e-12)
    if z < Z_MIN:
        return None, float(z)
    dr_ = dc_ = 0.0
    p_, q_, t_ = ccn[(pr - 1) % pad, pc], ccn[pr, pc], ccn[(pr + 1) % pad, pc]
    den = p_ - 2 * q_ + t_
    if abs(den) > 1e-12:
        dr_ = float(np.clip(0.5 * (p_ - t_) / den, -1, 1))
    p_, q_, t_ = ccn[pr, (pc - 1) % pad], ccn[pr, pc], ccn[pr, (pc + 1) % pad]
    den = p_ - 2 * q_ + t_
    if abs(den) > 1e-12:
        dc_ = float(np.clip(0.5 * (p_ - t_) / den, -1, 1))
    return np.array([(lag[pc] + dc_) * f, (lag[pr] + dr_) * f], dtype=float), float(z)


def _subpixel_peak(cc):
    r, c = np.unravel_index(int(np.argmax(cc)), cc.shape)
    dr = dc = 0.0
    if 0 < r < cc.shape[0] - 1:
        a, b, d = cc[r - 1, c], cc[r, c], cc[r + 1, c]
        den = a - 2 * b + d
        dr = 0.5 * (a - d) / den if abs(den) > 1e-12 else 0.0
    if 0 < c < cc.shape[1] - 1:
        a, b, d = cc[r, c - 1], cc[r, c], cc[r, c + 1]
        den = a - 2 * b + d
        dc = 0.5 * (a - d) / den if abs(den) > 1e-12 else 0.0
    return r + dr, c + dc


def _rectangularity(coords):
    """Pixel count / area of the smallest enclosing rectangle (1 for a square, 0.785 for a disc)."""
    best = None
    for a in np.deg2rad(np.arange(0, 90, 6)):
        ca, sa = math.cos(a), math.sin(a)
        u = coords[:, 0] * ca + coords[:, 1] * sa
        v = -coords[:, 0] * sa + coords[:, 1] * ca
        w = (u.max() - u.min() + 1.0) * (v.max() - v.min() + 1.0)
        best = w if best is None else min(best, w)
    return min(1.0, len(coords) / best)


# ----------------------------------------------------------------------------------------------------------------
# detection: matched disc filters on the relative-contrast image
# ----------------------------------------------------------------------------------------------------------------
def _kernel(r):
    """Disc of radius r (mean) minus surrounding ring 1.5 r .. 2.2 r (mean): zero response to slow gradients."""
    rr_ = int(math.ceil(2.3 * r)) + 1
    y, x = np.mgrid[-rr_:rr_ + 1, -rr_:rr_ + 1]
    rad = np.hypot(x, y)
    disc = (rad <= r).astype(float)
    ring = ((rad >= 1.5 * r) & (rad <= 2.2 * r)).astype(float)
    return disc / disc.sum() - ring / max(ring.sum(), 1.0)


def _edge_radius(cimg, col0, row0, r_max_px, r_init_px, frac=None):
    """Radius (px) at which the azimuthal mean profile of the contrast around (col0, row0) has fallen to `frac` of its
    central plateau (the edge of a uniform dark object). The plateau is the mean inside half of the current radius
    estimate; three iterations. None if the object has no dark plateau, no edge inside the window or is at the border."""
    frac = EDGE_FRAC if frac is None else frac
    n = cimg.shape[0]
    rw = int(r_max_px) + 2
    r0, c0 = int(round(row0)), int(round(col0))
    if r0 - rw < 0 or c0 - rw < 0 or r0 + rw >= n or c0 + rw >= n:
        return None
    sub = cimg[r0 - rw:r0 + rw + 1, c0 - rw:c0 + rw + 1]
    yy, xx = np.mgrid[-rw:rw + 1, -rw:rw + 1]
    g = np.hypot(yy, xx)
    nb = rw + 1
    idx = np.minimum(g.astype(int), nb - 1).ravel()
    prof = np.bincount(idx, sub.ravel(), nb) / np.maximum(np.bincount(idx, minlength=nb), 1)
    r_est = max(float(r_init_px), 2.0)
    for _ in range(3):
        plateau = float(sub[g <= max(0.5 * r_est, 1.2)].mean())
        if plateau >= 0.0:
            return None
        half = frac * plateau
        above = prof > half
        k = None
        for j in range(1, nb):
            if above[j] and (j + 1 >= nb or above[j + 1]):
                k = j
                break
        if k is None:
            return None
        p_a, p_b = float(prof[k - 1]), float(prof[k])
        t = (half - p_a) / (p_b - p_a) if p_b != p_a else 0.0
        r_est = (k - 1 + 0.5) + float(np.clip(t, 0.0, 1.0))
    return float(r_est)


def _extent(cs, r0, c0, sig_s, px_nm, w):
    """Extent of the disturbance around a peak (r0, c0) of the smoothed relative-contrast image `cs`: mask of
    |cs| > EXT_SIGMA x sig_s (dark edge and bright fringe both count), closed by 1 px, holes filled (a weak cube is a
    thin dark outline with an almost transparent interior), component under the peak (or the nearest one within 3 px).
    Window half width w px. Returns None if there is no component of >= 4 px, else a dict with the equivalent diameter
    of the area (nm), the aspect ratio (second moments), the mask and its window offsets, and the tile-border flag."""
    n = cs.shape[0]
    a0, a1 = max(r0 - w, 0), min(r0 + w + 1, n)
    b0, b1 = max(c0 - w, 0), min(c0 + w + 1, n)
    win = cs[a0:a1, b0:b1]
    msk = np.abs(win) > EXT_SIGMA * sig_s
    msk = ndi.binary_closing(msk, structure=np.ones((3, 3), dtype=bool))
    msk = ndi.binary_fill_holes(msk)
    lab, _ = ndi.label(msk)
    pr, pc = r0 - a0, c0 - b0
    l0 = int(lab[pr, pc])
    if l0 == 0:
        sub = lab[max(pr - 3, 0):pr + 4, max(pc - 3, 0):pc + 4]
        vals = sub[sub > 0]
        if vals.size == 0:
            return None
        l0 = int(np.bincount(vals).argmax())
    reg = lab == l0
    rp = measure.regionprops(reg.astype(int))[0]
    area = float(rp.area)
    if area < 4.0:
        return None
    major = max(float(rp.axis_major_length), 1.0)
    minor = max(float(rp.axis_minor_length), 1.0)
    minr, minc, maxr, maxc = rp.bbox
    border = bool(a0 + minr <= 1 or b0 + minc <= 1 or a0 + maxr >= n - 1 or b0 + maxc >= n - 1)
    return {"d_nm": 2.0 * math.sqrt(area / math.pi) * px_nm, "aspect": major / minor, "area": area, "mask": reg,
            "a0": a0, "a1": a1, "b0": b0, "b1": b1, "border": border}


def _detect(img, px_nm, lo_nm, hi_nm, round_task=False):
    """Dark particles of one tile. Returns (list of dicts with pixel centroid (col,row), size and aspect measures,
    noise of the smoothed contrast, number of raw peaks). round_task: size and aspect from the extent of the
    disturbance (`_extent`) and the matched-filter peak as position; otherwise the half-depth outline (rods)."""
    n = img.shape[0]
    c = _flat(img)
    cs = ndi.gaussian_filter(c, 1.0)
    sig_s = 1.4826 * float(np.median(np.abs(cs - np.median(cs)))) + 1e-9
    # scale grid wider than the wanted range on both sides, so that too-small / too-large particles peak at an
    # interior scale and can be rejected
    d_lo = max(0.55 * lo_nm / VOL_FACTOR, 2.0 * px_nm)
    d_hi = max(1.35 * hi_nm / VOL_FACTOR, 2.0 * d_lo)
    k = max(3, int(math.ceil(math.log(d_hi / d_lo) / math.log(SCALE_STEP))) + 1)
    ds = np.geomspace(d_lo, d_hi, k)
    zs = []
    for d in ds:
        r = max(0.5 * d / px_nm, 1.5)
        f = signal.fftconvolve(c, _kernel(r), mode="same")
        core = f[40:-40, 40:-40]
        s = 1.4826 * float(np.median(np.abs(core - np.median(core)))) + 1e-12
        zs.append(f / s)
    zs = np.array(zs)
    zmap = zs.min(axis=0)
    zmap[:3, :] = 0.0
    zmap[-3:, :] = 0.0
    zmap[:, :3] = 0.0
    zmap[:, -3:] = 0.0
    md = max(2, int(0.4 * lo_nm / VOL_FACTOR / px_nm))
    pk = feature.peak_local_max(-zmap, min_distance=md, threshold_abs=Z_THR, exclude_border=False)
    order = np.argsort(zmap[pk[:, 0], pk[:, 1]])
    pk = pk[order]
    used = np.zeros((n, n), dtype=bool)
    dets = []
    wmax = int(min(1.6 * hi_nm / px_nm, 70))
    for (r0, c0) in pk:
        if used[r0, c0]:
            continue
        zprof = zs[:, max(r0 - 1, 0):r0 + 2, max(c0 - 1, 0):c0 + 2].min(axis=(1, 2))
        kk = int(np.argmin(zprof))
        interior = 0 < kk < len(ds) - 1
        d_k = float(ds[kk])
        if interior:                                   # parabola through the three scales (log-diameter axis)
            a_, b_, c_ = float(zprof[kk - 1]), float(zprof[kk]), float(zprof[kk + 1])
            den = a_ - 2.0 * b_ + c_
            if den > 1e-9:
                d_k = float(ds[kk] * SCALE_STEP ** float(np.clip(0.5 * (a_ - c_) / den, -0.5, 0.5)))
        r_k = max(0.5 * d_k / px_nm, 1.5)
        W = int(max(wmax, 3 * r_k))
        if round_task:
            edge_r = r0 <= r_k + 2 or c0 <= r_k + 2 or r0 >= n - r_k - 3 or c0 >= n - r_k - 3
            ext = _extent(cs, r0, c0, sig_s, px_nm, W)
            sl = (slice(max(r0 - int(r_k), 0), r0 + int(r_k) + 1), slice(max(c0 - int(r_k), 0), c0 + int(r_k) + 1))
            used[sl] = True
            if ext is None:
                dets.append({"col": float(c0), "row": float(r0), "eq": float(VOL_FACTOR * d_k), "d_area": float(d_k),
                             "aspect": 1.0, "rect": 0.85, "edge": bool(edge_r), "area_px": float(np.pi * r_k * r_k),
                             "z": float(zmap[r0, c0]), "weak": True, "interior": bool(interior), "d_mf": float(d_k)})
                continue
            if ext["d_nm"] <= 1.5 * hi_nm:                 # a blob much larger than wanted must not hide its neighbours
                used[ext["a0"]:ext["a1"], ext["b0"]:ext["b1"]] |= ext["mask"]
            dets.append({"col": float(c0), "row": float(r0), "eq": float(ext["d_nm"]), "d_area": float(ext["d_nm"]),
                         "aspect": float(ext["aspect"]), "rect": 0.85, "edge": bool(edge_r or ext["border"]),
                         "area_px": float(ext["area"]), "z": float(zmap[r0, c0]), "weak": False,
                         "interior": bool(interior), "d_mf": float(d_k)})
            continue
        a0, a1 = max(r0 - W, 0), min(r0 + W + 1, n)
        b0, b1 = max(c0 - W, 0), min(c0 + W + 1, n)
        win = cs[a0:a1, b0:b1]
        rr, cc_ = np.ogrid[a0:a1, b0:b1]
        near = (rr - r0) ** 2 + (cc_ - c0) ** 2 <= max(0.6 * r_k, 1.5) ** 2
        depth = float(win[near].min())
        thr = 0.5 * depth
        lab, _ = ndi.label(win < thr)
        l0 = lab[r0 - a0, c0 - b0]
        if l0 == 0:
            region = near.copy()
        else:
            region = lab == l0
        reg_ok = depth < -2.0 * sig_s and region.sum() >= 4
        used[a0:a1, b0:b1] |= ndi.binary_dilation(region, iterations=1) if reg_ok else near
        used[max(r0 - int(r_k), 0):r0 + int(r_k) + 1, max(c0 - int(r_k), 0):c0 + int(r_k) + 1] = True
        edge = r0 <= r_k + 2 or c0 <= r_k + 2 or r0 >= n - r_k - 3 or c0 >= n - r_k - 3
        if reg_ok:
            rp = measure.regionprops(region.astype(int))[0]
            area = float(rp.area)
            major = max(float(rp.axis_major_length), 1.0)
            minor = max(float(rp.axis_minor_length), 1.0)
            aspect = major / minor
            cy, cx = rp.centroid
            col, row = float(cx + b0), float(cy + a0)
            minr, minc, maxr, maxc = rp.bbox
            if a0 + minr <= 1 or b0 + minc <= 1 or a0 + maxr >= n - 1 or b0 + maxc >= n - 1:
                edge = True
            d_area = 2.0 * math.sqrt(area / math.pi) * px_nm
            rect = _rectangularity(rp.coords) if (area >= 20 and aspect < 2.2) else 0.85
            if aspect >= 2.2:
                length = major / 1.1547 * px_nm
                width = area * px_nm * px_nm / max(length, 1e-9)
                eq = (1.5 * width * width * length) ** (1.0 / 3.0)
            else:
                # round-ish: the size is the edge radius of the azimuthal profile (fraction EDGE_FRAC of the central
                # plateau, i.e. the edge of a uniform dark object)
                r_edge = _edge_radius(cs, col, row, 0.8 * hi_nm / px_nm + 4.0, 0.5 * d_area / px_nm)
                if r_edge is None:
                    eq = VOL_FACTOR * d_k
                    reg_ok = False                 # size not measurable: treated as a weak peak (never selected)
                else:
                    eq = VOL_FACTOR * 2.0 * r_edge * px_nm
        else:
            aspect, eq, d_area, rect, area = 1.0, VOL_FACTOR * d_k, d_k, 0.85, float(np.pi * r_k * r_k)
            col, row = float(c0), float(r0)
        dets.append({"col": col, "row": row, "eq": float(eq), "d_area": float(d_area), "aspect": float(aspect),
                     "rect": float(rect), "edge": bool(edge), "area_px": float(area), "z": float(zmap[r0, c0]),
                     "weak": bool(not reg_ok), "interior": bool(interior), "d_mf": float(d_k)})
    return dets, sig_s, int(len(pk))


# ----------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------
def _tile_centres(half_nm, fov_nm):
    """Centre offsets (nm) along one axis so that tiles of the given field of view cover [-half, half] with >= 25 %
    overlap."""
    reach = half_nm - 0.5 * fov_nm
    if reach <= 0:
        return [0.0]
    n = int(math.ceil(2 * reach / (0.70 * fov_nm))) + 1
    return [float(v) for v in np.linspace(-reach, reach, n)]


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), debug=False, **params):
    m = microscope
    info = {"ok": False, "positions_nm": [], "n_images": 0}
    o = m.optics
    mag0 = o.magnification.value
    i0 = float(o.intensity)
    p0 = _stage_xy_nm(m)
    try:
        _run(m, size_nm, aspect, bool(debug), info, p0, i0, mag0)
    except Exception as ex:                                  # never stop on an exception: report and restore
        info["error"] = repr(ex)
    try:
        o.magnification.value = mag0
        o.intensity = i0
        _move_stage_nm(m, p0)
        info["restored"] = ["magnification", "intensity", "stage x,y"]
        info["not_touched"] = ["defocus", "beam shift/tilt", "spot size", "stage tilt", "stage z"]
    except Exception as ex:
        info["restore_error"] = repr(ex)
    info["n_found"] = len(info["positions_nm"])
    return info


def _needle_length(d):
    """Length (nm) of the cylinder of volume-equivalent diameter d["eq"] and aspect ratio d["aspect"]:
    pi/4 w^2 L = pi/6 eq^3 with w = L / aspect  ->  L = eq (aspect^2 / 1.5)^(1/3)."""
    a = max(float(d["aspect"]), 1.0)
    return float(d["eq"]) * (a * a / 1.5) ** (1.0 / 3.0)


def _merge_views(cand, pxw, needles=False):
    """Merge the detections of one particle seen in overlapping tiles. The position is that of the most central
    non-weak view (smallest distortion, far from the tile border); the size and the aspect are the MEAN over all
    non-weak views, because every view has an independent shot-noise error of the edge-radius size (its spread is
    comparable to the width of the wanted size range), so n views reduce it by sqrt(n).
    Needles: one long thin rod gives several intensity peaks along its length (and in neighbouring tiles), which lie
    up to about half a rod length apart. They are one object, so the merge radius is half of the shorter estimated
    rod length (a point-like object keeps the old radius 0.6 x eq). The per-view sizes are kept in `eq_views`."""
    if not cand:
        return []
    cand = sorted(cand, key=lambda d: d["centrality"])
    xy = np.array([[d["x"], d["y"]] for d in cand])
    eqs = np.array([d["eq"] for d in cand])
    lens = np.array([_needle_length(d) if needles else 0.0 for d in cand])
    taken = np.zeros(len(cand), dtype=bool)
    kept = []
    for i, d in enumerate(cand):
        if taken[i]:
            continue
        dist = np.hypot(xy[:, 0] - xy[i, 0], xy[:, 1] - xy[i, 1])
        rad = np.maximum(0.6 * np.minimum(d["eq"], eqs), 2.5 * pxw)
        if needles and not d["weak"]:
            rad = np.maximum(rad, 0.5 * np.minimum(lens[i], lens))
        grp = [j for j in np.where((dist < rad) & ~taken)[0]]
        taken |= dist < rad
        good = [cand[j] for j in grp if not cand[j]["weak"]]
        rep = dict(good[0]) if good else dict(d)
        if good:
            rep["eq"] = float(np.mean([g["eq"] for g in good]))
            rep["aspect"] = float(np.mean([g["aspect"] for g in good]))
        rep["eq_views"] = [float(g["eq"]) for g in good]
        rep["n_views"] = int(len(grp))
        rep["n_good_views"] = int(len(good))
        kept.append(rep)
    return kept


def _size_scatter(kept):
    """Relative one-view scatter of the size estimate, measured from the objects seen in >= 2 overlapping views:
    the median of std(eq_views) / mean(eq_views) over those objects (ddof 1). Returns (scatter, n_objects)."""
    rel = []
    for d in kept:
        v = d.get("eq_views") or []
        if len(v) >= 2 and float(np.mean(v)) > 0:
            rel.append(float(np.std(v, ddof=1) / np.mean(v)))
    if len(rel) < 8:
        return None, len(rel)
    return float(np.median(rel)), len(rel)


def _axis_calibration(m, p0, link, nt, t_leg, step):
    """Image-to-stage axes from SINGLE-AXIS steps (+x, +y, -x, -y), each registered against the image taken just
    before it. The stage undershoots every step by a random fraction per axis, but a move along one axis has only a
    tiny lateral error, whereas a diagonal move picks up the scale errors of both axes as a large lateral error.
    Returns (mm, zs, n_img): mm = image px (col, row) per commanded stage nm, columns for stage x and y; None if the
    two axes could not be measured."""
    legs = ((step, 0.0), (0.0, step), (-step, 0.0), (0.0, -step))
    pos = p0.copy()
    prev = link
    shifts, zs = [], []
    n_img = 0
    for d in legs:
        pos = pos + np.array(d)
        _move_stage_nm(m, pos)
        im, _ = _acq(m, nt, t_leg)
        n_img += 1
        cur = _reg_image(im)
        s, _, z = _xcorr(prev, cur, max_shift=int(0.4 * nt))
        shifts.append(s)
        zs.append(float(z))
        if len(shifts) <= 2 and z < Z_MIN:
            return None, zs, n_img                         # the first two legs are indispensable
        prev = cur
    ok = [z >= Z_MIN for z in zs]
    sx = shifts[0] if not ok[2] else 0.5 * (shifts[0] - shifts[2])
    sy = shifts[1] if not ok[3] else 0.5 * (shifts[1] - shifts[3])
    mm = np.array([sx / step, sy / step]).T
    return mm, zs, n_img


def _run(m, size_nm, aspect, debug, info, p0, i0, mag0):
    o = m.optics
    lo, hi = float(size_nm[0]), float(size_nm[1])
    a_lo, a_hi = float(aspect[0]), float(aspect[1])
    needles = a_lo >= 2.0
    n_img = 0

    # --- 1. beam spread and reference frame at the start magnification --------------------------------------------
    i1, lit, _ = _spread_beam(m, i0)
    info["intensity_start_mag"] = i1
    info["lit_start_mag"] = lit
    r0_raw, px0 = _acq(m, 512, 0.2)
    n_img += 1
    info["start_mean_counts"] = float(r0_raw.mean())
    r0 = _reg_image(r0_raw)

    # --- 2. magnification, spread at the working magnification, link frame -----------------------------------------
    nom0 = float(mag0.nominal)
    mags = [v for v in list(o.magnification.available_values) if 0.4 * nom0 <= float(v.nominal) <= 2.5 * nom0
            and float(v.nominal) >= 0.55 * nom0]
    px_t = lo / 5.0
    px1024_0 = 0.5 * px0
    mags.sort(key=lambda v: abs(math.log(px1024_0 * nom0 / float(v.nominal) / px_t)))
    chosen = None
    i_w, cnt_w = i1, 0.0
    for v in mags[:4]:
        o.magnification.value = v
        i_w, lit_w, cnt_w = _spread_beam(m, i1)
        if lit_w:
            chosen = v
            break
    if chosen is None:
        info["error"] = "could not light the field at any candidate magnification"
        info["n_images"] = n_img
        return
    info["magnification"] = float(chosen.nominal)
    info["intensity_working_mag"] = i_w
    _move_stage_nm(m, p0)
    nt = 1024
    test_raw, _ = _acq(m, nt, 0.5)                           # count rate from a real 1024 px test frame
    n_img += 1
    rate = max(float(test_raw.mean()) / 0.5, 1.0)            # mean counts per 1024-px pixel per second
    rate_max = max(float(ndi.gaussian_filter(test_raw, 4.0).max()) / 0.5, rate)   # brightest part of the beam
    # the camera saturates near SATURATION counts per pixel (a 9 s frame is clipped): one frame may only fill
    # FILL of it at the brightest pixel, the dose is raised by summing several frames per tile
    t_exp = float(np.clip(FILL * SATURATION / rate_max, T_MIN, T_MAX))
    reps = int(np.clip(math.ceil(COUNT_AIM / (rate * t_exp)), 1, N_REP_MAX))
    info["exposure_s"] = t_exp
    info["frames_per_tile"] = reps
    info["count_rate_per_px_s"] = rate
    info["counts_per_px_per_tile"] = float(rate * t_exp * reps)
    link_raw, pxw = _acq_sum(m, nt, t_exp, reps)
    n_img += reps
    info["px_nm"] = pxw
    fov = pxw * nt
    link = _reg_image(link_raw)

    # --- 3. stage axes at the working magnification (single-axis steps) --------------------------------------------
    step = AXIS_STEP_FRAC * fov
    mm, zs, n_leg = _axis_calibration(m, p0, link, nt, min(t_exp, 2.0), step)
    n_img += n_leg
    info["axis_calibration_z"] = zs
    if mm is None:
        info["error"] = "stage axes could not be measured (no common features between frames)"
        info["n_images"] = n_img
        return
    ux = mm[:, 0] / (np.linalg.norm(mm[:, 0]) + 1e-12)          # unit image directions of the stage x and y axes
    uy = mm[:, 1] / (np.linalg.norm(mm[:, 1]) + 1e-12)
    u, sv, vt = np.linalg.svd(np.array([ux, uy]).T)
    orth = u @ vt
    info["axes_orthogonality_deg"] = float(math.degrees(math.acos(float(np.clip(abs(ux @ uy), 0.0, 1.0)))))
    info["axes_angle_x_deg"] = float(math.degrees(math.atan2(ux[1], ux[0])))
    info["axes_angle_y_deg"] = float(math.degrees(math.atan2(uy[1], uy[0])))
    info["stage_scale"] = float(np.mean(np.linalg.svd(mm)[1]) * pxw)   # real image shift / commanded stage move
    info["axes_matrix"] = [[float(v) for v in row] for row in orth]
    info["image_rotation_deg"] = float(math.degrees(math.atan2(orth[1, 0], orth[0, 0])))
    unit_a = -orth.T                                            # frame nm per image px, in units of pixel size
    kmat = pxw * orth.T @ mm                                    # frame nm per commanded stage nm
    a_w = unit_a * pxw
    a_w_inv = np.linalg.inv(a_w)

    # link frame -> R0 (cross-magnification image offset)
    coarse = max(px0, pxw)
    r0c = transform.rescale(r0, px0 / coarse, order=1, anti_aliasing=True) if px0 < coarse else r0
    lkc = transform.rescale(link, pxw / coarse, order=1, anti_aliasing=True) if pxw < coarse else link
    a_c = unit_a * coarse
    c_link = p0.copy()
    xmag_z = 0.0
    big, small, small_is_link = (r0c, lkc, True) if r0c.shape[0] >= lkc.shape[0] else (lkc, r0c, False)
    if small.shape[0] >= 40:
        cc = feature.match_template(big, small)
        pr, pc = np.unravel_index(int(np.argmax(cc)), cc.shape)
        keep = np.ones(cc.shape, dtype=bool)
        keep[max(pr - 7, 0):pr + 8, max(pc - 7, 0):pc + 8] = False
        floor = cc[keep]
        xmag_z = float((cc.max() - floor.mean()) / (floor.std() + 1e-12))
        rr, cc_col = _subpixel_peak(cc)
        t_small = np.array([cc_col + 0.5 * (small.shape[1] - 1), rr + 0.5 * (small.shape[0] - 1)])
        c_big = np.array([0.5 * (big.shape[1] - 1), 0.5 * (big.shape[0] - 1)])
        if xmag_z >= 8.0:
            if small_is_link:
                c_link = p0 + a_c @ (t_small - c_big)
            else:
                c_link = p0 - a_c @ (t_small - c_big)
    info["xmag_z"] = xmag_z
    info["xmag_offset_nm"] = [float(v) for v in (c_link - p0)]

    # --- 4. tiles --------------------------------------------------------------------------------------------------
    half = HALF_REGION_NM + MARGIN_NM
    xs = _tile_centres(half, fov)
    ys = _tile_centres(half, fov)
    order = []
    for iy, yv in enumerate(ys):
        row = [(xv, yv) for xv in xs]
        order += row if iy % 2 == 0 else row[::-1]
    tiles = [{"cmd": p0.copy(), "c": c_link.copy(), "reg": link, "raw": link_raw, "z": 99.0}]
    reg_log = []
    k_inv = np.linalg.inv(kmat)
    for off in order:
        if abs(off[0]) < 1e-6 and abs(off[1]) < 1e-6:
            continue                                # the link frame is already the centre tile
        cmd = p0 + k_inv @ np.array(off)
        _move_stage_nm(m, cmd)
        raw, _ = _acq_sum(m, nt, t_exp, reps)
        n_img += reps
        reg = _reg_image(raw)
        near = min(tiles, key=lambda t: float(np.linalg.norm(t["cmd"] - cmd)))
        c_pred = near["c"] + kmat @ (cmd - near["cmd"])
        ests, wts = [], []
        for t in tiles:
            s_pred = a_w_inv @ (t["c"] - c_pred)
            frac = max(0.0, 1 - abs(s_pred[0]) / nt) * max(0.0, 1 - abs(s_pred[1]) / nt)
            if frac < 0.15:
                continue
            s_ref, zq = _pair_shift(t["reg"], reg, s_pred)
            if s_ref is None:
                reg_log.append([float(frac), float(zq), None])
                continue
            ests.append(t["c"] - a_w @ s_ref)
            wts.append(min(zq, 40.0) * frac)
            reg_log.append([float(frac), float(zq), float(np.linalg.norm(a_w @ (s_ref - s_pred)))])
        if ests:
            c_k = np.average(np.array(ests), axis=0, weights=np.array(wts))
        else:
            c_k = c_pred
            info["unregistered_tiles"] = info.get("unregistered_tiles", 0) + 1
        tiles.append({"cmd": cmd, "c": c_k, "reg": reg, "raw": raw, "z": float(max(wts)) if wts else 0.0})
    info["n_tiles"] = len(tiles)
    info["registration_min_z"] = float(min([r[1] for r in reg_log])) if reg_log else None
    info["n_images"] = n_img

    # --- 5. detection, mosaic, selection ----------------------------------------------------------------------------
    cand = []
    n_raw = 0
    use_rim = bool(needles or RIM_ROUND)
    n_rim = 0
    rim_fr = []
    for t in tiles:
        dets, sig, npk = _detect(t["raw"], pxw, lo, hi, bool(USE_EXTENT_SIZE and not needles))
        n_raw += npk
        t["sigma"] = sig
        rim_d = None
        if use_rim:
            try:
                rim_d, fr = _rim_distance(t["raw"], pxw)
                rim_fr.append(float(fr))
            except Exception as ex:                          # never stop: no veto for this tile, say so
                info["rim_error"] = repr(ex)
                rim_d = None
        for d in dets:
            if d["edge"]:
                continue
            if rim_d is not None:
                rr_i = int(np.clip(round(d["row"]), 0, nt - 1))
                cc_i = int(np.clip(round(d["col"]), 0, nt - 1))
                if rim_d[rr_i, cc_i] <= RIM_LIM_NM:
                    n_rim += 1
                    continue
            q = np.array([d["col"] - 0.5 * (nt - 1), d["row"] - 0.5 * (nt - 1)])
            x = t["c"] + a_w @ q
            d["x"], d["y"] = float(x[0]), float(x[1])
            d["centrality"] = float(np.max(np.abs(q)))
            cand.append(d)
    info["n_raw_peaks"] = n_raw
    info["rim_applied"] = use_rim
    info["n_rim_dropped"] = int(n_rim)
    info["rim_mask_fraction"] = rim_fr
    kept = _merge_views(cand, pxw, needles)
    info["n_candidates"] = len(kept)
    info["size_estimator"] = ("outline length x width (rods)" if needles else
                              ("extent of the disturbance" if USE_EXTENT_SIZE else "half-maximum edge radius"))
    info["mean_views_per_candidate"] = float(np.mean([d["n_views"] for d in kept])) if kept else 0.0
    info["noise_sigma"] = [float(t["sigma"]) for t in tiles]
    # Needles: the size comes from the outline of a rod only ~3-4 px wide and is noisy. The acceptance window is
    # widened by the scatter of the one-view size estimate, MEASURED from objects seen in >= 2 overlapping views
    # (an object whose estimate scatters by s is accepted when the estimate lies within s of the wanted range);
    # the widening is capped at 25 % (beyond it the extra candidates are mostly other objects) and is 10 % when
    # fewer than 8 objects were seen twice. Round particles keep the exact window (widening it lowered F1 offline).
    if needles:
        scat, n_pairs = _size_scatter(kept)
        widen = 0.10 if scat is None else float(np.clip(scat, 0.05, 0.25))
        tol_lo, tol_hi = max(1.0 - NEEDLE_K_LO * widen, 0.5), 1.0 + widen
        info["needle_size_scatter"] = scat
        info["needle_scatter_objects"] = int(n_pairs)
        info["needle_window_nm"] = [tol_lo * lo, tol_hi * hi]
    else:
        tol_lo, tol_hi = 1.0, 1.0
    sel = []
    n_single = 0
    for d in kept:
        if abs(d["x"] - p0[0]) > HALF_REGION_NM or abs(d["y"] - p0[1]) > HALF_REGION_NM:
            continue
        if not (tol_lo * lo <= d["eq"] <= tol_hi * hi):
            continue
        if needles:
            if d["weak"] or d["aspect"] < a_lo:
                continue
            if d["n_views"] < NEEDLE_MIN_VIEWS:
                n_single += 1
                continue
        else:
            if d["weak"] or d["aspect"] > 1.25 * a_hi:
                continue
        sel.append(d)
    info["positions_nm"] = [[d["x"], d["y"]] for d in sel]
    info["n_weak_selected"] = int(sum(1 for d in sel if d["weak"]))
    info["needle_min_views"] = NEEDLE_MIN_VIEWS if needles else None
    info["n_rejected_single_view"] = int(n_single)
    info["note"] = ("positions are the candidates passing the matched-filter threshold, the size window and the "
                    "aspect window; particles of 10-30 nm are below the detection limit of the amplitude "
                    "contrast at this dose, so for such tasks the list has little evidence behind it"
                    if hi <= 30.0 and not needles else "see docstring")
    info["ok"] = True
    if debug:
        info["debug_candidates"] = [dict(d) for d in kept]
