"""find_particles: locate particles of a given size / shape class within +-3 um of the start position.

Physics and procedure
- Thin oxide / metal particles on carbon give almost no amplitude contrast in focus (MgO, ZnO are light), so the
  image is taken strongly under-focused: Fresnel fringes outline every particle edge (phase contrast). A long
  exposure (4 s) is used so that shot noise is small against the fringe contrast (the camera noise falls as
  1 / sqrt(exposure), measured on the twin).
  Defocus (relative to the start): the fringe period is sqrt(2 lambda df), with lambda from the accelerating voltage
  (read from the instrument; 200 kV is assumed and flagged if it is not reported). At the default -3 um and 2.94 nm/px
  the period is 3.4 nm = 1.2 px at 300 kV (the voltage the twin reports; 3.9 nm = 1.3 px at 200 kV), below Nyquist
  (2 px), so a weak outline (a light cube) is a dotted line that the threshold breaks up. When the smallest wanted
  dimension is at least FRINGE_ROOM fringe periods (large compact particles, e.g. a 40-120 nm round query) the
  defocus is increased until the period is FRINGE_PERIOD_PX = 1.7 px (about -6.3 um at 300 kV and 2.94 nm/px, -5 um
  at 200 kV); the doublet becomes thicker (about 9 nm instead of 7 nm, measured), which is why small particles and thin
  rods keep -3 um. The pixel size used here comes from a small probe image; it is scaled with the size of the image
  the camera actually returned (it may differ from the size requested), and the period used is returned. Evidence is
  from the twin only (full runs on one round 40-120 nm specimen, F1 about 0.60 at -5 and -6.3 um against about 0.50
  at -3 um; the F1 is flat between -5 and -8 um); the two constants are geometric choices, not fitted per seed, and
  are returned with the result (defocus_applied_um, fringe_period_nm, acceleration_voltage_v).
- The condenser (C2 intensity) is set so that the beam floods the whole camera field (checked on a small image).
- The +-3 um area is covered by a raster of tiles at 20 kx (1024 px). The step is 2/3 of the measured field of view
  (n x pixel size read from the image metadata) times step_frac = 0.70, i.e. 30 % overlap (0.667 left about 5 % of the
  box unseen because the stage travels less than commanded; the registration works at this overlap through the
  ~20 neighbour and diagonal links). The number of tiles per side is NOT fixed: after the
  first image the field of view is known, and the raster is made as large as needed so that the outermost tile edge
  still reaches the +-3 um box when the stage travels only TRAVEL_MIN (75 %, the lower end of the usual 75-105 %
  travel) of the commanded step. (At 20 kx and the 3.0 um field of the twin this is a 3 x 3 raster.) After the
  registration the area of the +-3 um box that is really covered by the registered tiles is measured and returned
  (box_coverage); a shortfall below 95 % is flagged in `notes`. The stage does not travel exactly as commanded, so
  tiles are placed by phase correlation of their overlaps, not by the stage readback. The skill waits SETTLE_S after
  every stage move so that mechanical / thermal drift after a micron-sized move does not smear the 4 s exposure.
- Registration must not depend on any single link: at 30 % overlap an overlap that is mostly support film (a hole of
  1-2 um without particles, in 5-7 of 9 tiles) has no features, and then the highest phase-correlation peak is noise
  (secondary peaks of 8-11 sigma with a normalised correlation up to 0.3 were seen, true links have 0.3-0.6). A run of
  the previous version lost its y axis this way (4 links dropped, no usable y step, no positions). Now, for every
  neighbour pair (right, up and the two diagonals, ~20 links for 9 tiles) the phase-correlation peaks are searched only
  where the shift length is a possible stage move (REG_FRAC 0.35-1.25 of the commanded step: a zero shift is
  fixed-pattern noise, a far wrap-around alias is not a move; the stage travels 75-105 % of a commanded step, and
  54-82 % was measured on single moves of one raster), and the top peaks with their wrap-around aliases are scored by
  the normalised correlation on the real overlap. The candidates are NOT trusted one by one: the stage-axis hypothesis
  (image shift for +1 step in stage x and in stage y; the two nearly orthogonal on the camera, ORTHO_TOL_DEG) that the
  largest number of links can follow (direction within 8 deg for pure steps, 25 deg for diagonals, length within 0.5-1.7
  of the prediction because the travel varies from move to move) is chosen, and every link takes its best candidate
  consistent with it. All links are then solved together by weighted least squares and a link whose residual is far
  above the others is dropped; step directions more than 3 deg from the median are discarded, and when too few pure
  steps survive the axis directions are fitted to all registered tile origins. Residuals, dropped links, the vote and
  the source of the axis directions are returned; if the axes still cannot be measured an error and no positions are
  returned (no orientation is guessed). The orthogonality and the length range are priors for choosing among peaks
  only: the tile positions themselves are the measured shifts.
- The camera axes are rotated and mirrored against the stage axes. The raster is a spiral of pure stage-x and pure
  stage-y steps, so the image displacement of each step gives the camera direction of that stage axis (independent of
  the travel error); the two directions form the image->stage matrix. If either direction cannot be measured the skill
  returns an error and no positions (it does not guess an orientation).
- Particles: |local deviation| > K_SIGMA x (robust noise sigma of that tile) marks fringes, closing + hole filling
  gives particle areas; outline pieces of one weak cube are merged by a coarser closing, but a body with an absorbing
  core (deviation deeper than SOLID_SIGMA noise sigmas) is never merged with its neighbours.
- Sizes: the thresholded fringe mask is larger than the particle. The edge signal of a particle under strong defocus
  is a band (bright + dark fringe) whose thickness t is MEASURED from the images: for every hole-filled body with an
  unlit interior (a ring) t = (edge-signal area) / (perimeter); the median over all ring-like bodies of all tiles is
  the population value t_nm (returned). Two geometric pictures are used, depending on what can be seen of the body:
  (a) A ring-like compact body (its interior is resolved as unlit, so both lobes of the doublet are seen and the true
  edge runs through the middle of the band): the mask is larger than the particle by t_b / 2 per side, i.e. t_b per
  linear dimension, where t_b is the band thickness measured on that body itself (edge-signal area / perimeter,
  limited to 0.5-1.5 x the population value because the perimeter of a small body is only a few pixels).
  (b) Rods and compact bodies without a resolved interior (the interior and the band cannot be separated): the
  assumption is that the mask boundary lies one band thickness t OUTSIDE the true edge, i.e. t per side and 2 t per
  linear dimension. This is a geometric assumption about where hole filling puts the mask boundary; it has been
  checked only on this twin and not on a real instrument, where the doublet shape (and so the factor) may differ -
  the returned size_model string says so. An additive band (not a multiplicative factor) is used because the fringe
  width does not scale with the particle size; t itself is re-measured on every run and follows the defocus /
  voltage / camera. Rods: the second-moment lengths of a uniform strip are 1.155 x its true extents, so
  width = W/1.155 - 2 t, length = L/1.155 - 2 t, volume-equivalent diameter of a cylinder (1.5 w^2 l)^(1/3).
  Compact bodies: area-equivalent diameter dA minus the band, converted to the volume-equivalent diameter by the
  geometric factor 1.05 (1.10 for a cube, 1.00 for a sphere, (6/pi)^(1/3) and 1; the shape cannot be told from a
  thresholded mask, so the mid value is used and the error stays inside the wide size windows). The aspect of a
  compact body is its measured second-moment ratio L/W (<= ROD_ASP by definition), not a fixed 1.0.
  The mask dimensions are only known to about a pixel (edge of a thresholded mask), and size is a cubic / quadratic
  function of them, so each object gets an uncertainty interval of size and aspect (all dimensions moved by
  +-SLACK_PX = 1 pixel, in nm from the measured pixel size; for compact bodies the aspect is taken as measured).
  An object is returned when this interval overlaps the wanted window. Decision rule: adding one borderline object
  with hit probability p raises F1 only if p > F1/2 (about 0.3), and a one-pixel edge error moves a 20-40 nm object by
  10-25 % in size, so objects within one pixel of the window edge are returned; where the size distribution falls
  steeply (large rods) this admits some wrong objects, which is the price of not losing the right ones. If t cannot be
  measured (no ring-like body) the result carries size_model_measured=False and the uncorrected mask is used (flagged,
  not hidden). The compact / elongated split is a geometric rule: mask moment ratio L/W above ROD_ASP. Hole edges of
  the support (long lines, > L_MAX_NM) are dropped. All morphological lengths are given in nm and converted with the
  measured pixel size.
- Positions = start readback + image->stage matrix x (pixel offset from the first tile's centre) x pixel size.
  Limitation: the readback is the commanded position; the true start position differs by the stage travel error
  of earlier moves (tens to hundreds of nm), which no image can reveal.
- Restored at the end: stage x, y, condenser intensity, magnification and defocus (the applied defocus is relative,
  undone by writing the start readback back). The readbacks after the restore are returned in `restored`.
- Ignored on purpose, with the estimate of how much it matters: spherical aberration, astigmatism and image-rotation
  drift change the fringe shape by well under a pixel at 2.9 nm/px and a fringe width of a few nm (Cs at a 3 um
  defocus shifts a fringe by < 1 nm for the spatial frequencies involved). Drift: the twin shows < 0.3 nm over the run;
  a real stage after a micron-sized move may drift 0.1-1 nm/s, i.e. up to 2-4 nm (about 1 px) during one 4 s
  exposure, which smears a fringe by up to a pixel - it is reduced by the SETTLE_S wait and is inside the 1 px slack.
  Lens hysteresis: magnification and defocus are restored by writing the stored start values back; on a real
  instrument a magnification round trip leaves a small image-shift / focus residual (tens of nm at most), which does
  not matter here because positions come from the registered images and the focus is only used relative to start.
  The unknown start defocus (a few hundred nm) is ~15 % of the applied 3-5 um and changes the fringe width by ~7 %;
  because t is measured on the images it follows that change. At another voltage or defocus the fringe width changes,
  and t is re-measured.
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
K_SIGMA = 3.0          # fringe threshold in units of the robust noise sigma (3 = noise floor; higher values lost
                       # faint small particles in live runs, lower ones admit noise speckle)
SOLID_SIGMA = 12.0     # a body whose 5th-percentile deviation is deeper than this many noise sigmas has an absorbing
                       # core (mass-thickness contrast, tens of sigmas; a fringe stays within a few) and is never merged
                       # with neighbours by the coarse closing
ROD_ASP = 1.6          # moment ratio L/W of the mask above which a body is treated as elongated
SLACK_PX = 1.0         # one-sided uncertainty of every thresholded mask dimension, in pixels (a mask edge is
                       # known to about one pixel: threshold crossing + smoothing + closing)
L_MAX_NM = 300.0       # longer objects are support-film hole edges, not particles
RING_MIN_AREA_PX = 40.0   # a ring-like body must be at least this many pixels large (a clear hole in the mask)
RING_MIN_FRAC = 0.25      # ... and at least this fraction of it must lie below the edge threshold
MIN_RING_BODIES = 20      # fewer ring-like bodies than this: t is not measured (flagged)
BAND_CLIP = (0.5, 1.5)    # per-body band thickness is limited to this range x the population value
PX_REF_NM = 2.936      # pixel size at which the morphological lengths below were set (20 kx, 1024 px)
LINK_TOL_PX = 2.0      # a registration link is dropped when it disagrees with the joint solution by more than this
                       # (correct links agree to < 0.5 px in the stored runs; the limit is a noise allowance)
STEP_TOL_DEG = 3.0     # a raster step whose direction differs from the median direction of its axis by more is dropped
REG_FRAC = (0.35, 1.25)    # registration search: |image shift| of a link / nominal (commanded) shift. The stage travels
                           # 75-105 % of a commanded step (docstring), 54-82 % was measured on single moves of one raster
                           # (travel depends on position and history); 0.35-1.25 leaves room on both sides. A shift
                           # outside this range is not a stage move (a zero shift is fixed-pattern noise, a far alias
                           # is a wrap-around of the phase correlation).
REG_RATIO = (0.5, 1.7)     # a link must be this long relative to the length predicted by the axis hypothesis
PURE_TOL_DEG = 8.0         # direction tolerance of a pure-x / pure-y link against the axis hypothesis
DIAG_TOL_DEG = 25.0        # direction tolerance of a diagonal link (two moves with different travel add up)
ORTHO_TOL_DEG = 20.0       # the stage x and y axes are orthogonal on the camera within this (measured 0.003 deg on the
                           # twin; a real stage is within about a degree); only used to choose among candidate peaks
NCC_MIN = 0.06             # a link candidate needs at least this normalised correlation on its overlap (true links
                           # 0.3-0.6; the weak ones only vote with their small weight, the consensus decides)
PK_MIN = 8.0               # ... and a phase-correlation peak at least this many sigma of the correlation surface high
                           # (true links 50-200 sigma, noise peaks 6-11 sigma)
BOX_NM = 3000.0        # half width of the search box around the start position (task definition)
TRAVEL_MIN = 0.75      # lowest stage travel / commanded step that the raster must still survive
H_MAX = 3              # at most (2 H_MAX + 1)^2 tiles (dose / time limit)
SETTLE_S = 0.5         # wait after every stage move before the exposure
COVER_WARN = 0.95      # box coverage below this is flagged
DEFOCUS_DEFAULT_UM = -3.0   # compromise defocus (relative to start) when the wanted objects are small
FRINGE_PERIOD_PX = 1.7      # a Fresnel fringe period sqrt(2 lambda df) of at least this many pixels is sampled (Nyquist = 2)
FRINGE_ROOM = 7.5           # the smallest wanted dimension must hold two doublets (2 x 2 x band, band ~ 2 periods) and
                            # a visible interior: size >= FRINGE_ROOM x fringe period
VOLTAGE_ASSUMED_V = 200e3   # used (and flagged) only when the instrument does not report its accelerating voltage


def _wavelength_m(volts):
    """relativistic electron wavelength (m) at the accelerating voltage `volts`"""
    h, me, e, c = 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19, 2.99792458e8
    return h / math.sqrt(2.0 * me * e * volts * (1.0 + e * volts / (2.0 * me * c * c)))


def _choose_defocus_um(px_nm, volts, size_nm, aspect):
    """(defocus in um relative to the start, fringe period in nm, defocus at which the fringe is sampled in um).
    Under-focus fringes have the period sqrt(2 lambda df). At -3 um and 2.94 nm/px it is 3.4 nm = 1.2 px (300 kV) or
    1.3 px (200 kV), i.e. below Nyquist, and a weak outline appears as a dotted line that the threshold breaks up; a defocus with a period
    of FRINGE_PERIOD_PX pixels samples it. The price is a thicker doublet (about 2 periods per edge) that fills a small
    particle, so the well-sampled defocus is used only when the smallest wanted dimension (the lower size bound for a
    compact window, the rod width at the lower size bound and lower aspect for an elongated window) is at least
    FRINGE_ROOM fringe periods; otherwise DEFOCUS_DEFAULT_UM is kept."""
    lam = _wavelength_m(volts)
    period = FRINGE_PERIOD_PX * px_nm * 1e-9
    df_s = period * period / (2.0 * lam) * 1e6
    if aspect[1] <= ROD_ASP:
        smallest = float(size_nm[0])
    else:
        smallest = float(size_nm[0]) / (1.5 * max(float(aspect[0]), 1.0) ** 2) ** (1.0 / 3.0)
    if smallest >= FRINGE_ROOM * period * 1e9 and df_s > abs(DEFOCUS_DEFAULT_UM):
        return -df_s, period * 1e9, df_s
    return DEFOCUS_DEFAULT_UM, period * 1e9, df_s


def _grab(m, n, exp):
    im = m.acquisition.acquire_camera_image(CAM, n, exp)
    d = np.asarray(im.data, dtype=np.float64)
    px = float(im.metadata.binary_result.pixel_size.x)
    return d, px


def _spiral_grid(h):
    """grid indices (i, j) with |i|, |j| <= h in square-spiral order starting at (0, 0); consecutive points are
    neighbours, so every step is a pure stage-x or pure stage-y move (h = 1 gives the 3 x 3 spiral)."""
    out = [(0, 0)]
    x = y = 0
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    seg, d = 1, 0
    while len(out) < (2 * h + 1) ** 2:
        for _ in range(2):
            dx, dy = dirs[d % 4]
            for _ in range(seg):
                x += dx
                y += dy
                if abs(x) <= h and abs(y) <= h:
                    out.append((x, y))
            d += 1
        seg += 1
    return out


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


def _allowed_mask(n0, n1, lo, hi, cache):
    """boolean map over the phase-correlation surface: True where at least one wrap-around alias of the index has a
    shift length between lo and hi pixels (the physically possible stage travel, see REG_FRAC)."""
    key = (n0, n1, int(round(lo)), int(round(hi)))
    if key not in cache:
        ii = np.arange(n0)[:, None]
        jj = np.arange(n1)[None, :]
        ok = np.zeros((n0, n1), dtype=bool)
        for ci in (ii, ii - n0):
            for cj in (jj, jj - n1):
                mag = np.hypot(ci, cj)
                ok |= (mag >= lo) & (mag <= hi)
        cache[key] = ok
    return cache[key]


def _cands(a, b, lo, hi, cache, ntop=6, keep=4):
    """candidate displacements (drow, dcol) of image b relative to image a (feature at p in a is at p + shift in b),
    restricted to shift lengths between lo and hi pixels. Phase correlation gives the shift only modulo the image size,
    and at a small overlap the highest peak is not always the true one (a featureless overlap - support-film hole - gives
    only noise peaks), so the `ntop` highest peaks inside the allowed length range are kept, every wrap-around alias
    inside the range is scored by the normalised correlation on the real overlap, and the best `keep` distinct
    candidates are returned as (ncc, shift, peak height in sigma of the correlation surface), best first. No single
    candidate is trusted here: the consistent set over all links is chosen in _pick_axes."""
    fa = np.fft.fft2(a - a.mean()); fb = np.fft.fft2(b - b.mean())
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9
    c = np.real(np.fft.ifft2(r))
    c = ndi.gaussian_filter(c, 1.0, mode="wrap")
    n0, n1 = c.shape
    sd = c.std() + 1e-12
    allowed = _allowed_mask(n0, n1, lo, hi, cache)
    cm = np.where(allowed, c, -1e9)
    mx = ndi.maximum_filter(cm, size=7, mode="wrap")
    cand = np.argwhere((cm == mx) & (cm > 0))
    vals = cm[cand[:, 0], cand[:, 1]]
    order = np.argsort(vals)[::-1][:ntop]

    def sub(cn, c0, cp):
        den = cn - 2 * c0 + cp
        return 0.5 * (cn - cp) / den if den < 0 else 0.0
    out = []
    for o in order:
        if vals[o] / sd < PK_MIN:
            continue
        i, j = int(cand[o, 0]), int(cand[o, 1])
        di = sub(c[(i - 1) % n0, j], c[i, j], c[(i + 1) % n0, j])
        dj = sub(c[i, (j - 1) % n1], c[i, j], c[i, (j + 1) % n1])
        fi, fj = i + di, j + dj
        for ci in (fi, fi - n0):
            for cj in (fj, fj - n1):
                if lo <= math.hypot(ci, cj) <= hi:
                    out.append((_ncc_overlap(a, b, (ci, cj)), np.array([ci, cj]), float(vals[o] / sd)))
    out.sort(key=lambda t: -t[0])
    ded = []
    for t in out:
        if all(math.hypot(*(t[1] - u[1])) > 4.0 for u in ded):
            ded.append(t)
    return ded[:keep]


def _gate(pred, s, ang_tol_deg):
    """does candidate shift s agree with the predicted shift pred in direction (within ang_tol_deg) and in length (ratio
    within REG_RATIO)? The stage travel varies from move to move (measured: the x steps of one raster ranged over
    +-20 % of their mean), so the length is only loosely constrained; the direction is not."""
    lp = math.hypot(*pred)
    ls = math.hypot(*s)
    if lp < 1e-6 or ls < 1e-6:
        return False
    ratio = ls / lp
    if ratio < REG_RATIO[0] or ratio > REG_RATIO[1]:
        return False
    cosang = float(np.dot(pred, s)) / (lp * ls)
    return cosang >= math.cos(math.radians(ang_tol_deg))


def _link_score(links, sx, sy):
    """summed normalised correlation of the links that have a candidate consistent with the stage-axis hypothesis
    (sx, sy) = image shift for a +1 raster step in stage x / y; link (di, dj) predicts di * sx + dj * sy."""
    tot = 0.0
    for L in links:
        pred = L["d"][0] * sx + L["d"][1] * sy
        tol = PURE_TOL_DEG if (L["d"][0] == 0 or L["d"][1] == 0) else DIAG_TOL_DEG
        tot += max([cd[0] for cd in L["c"] if cd[0] >= NCC_MIN and _gate(pred, cd[1], tol)], default=0.0)
    return tot


def _pick_axes(links):
    """Find the stage-axis hypothesis (image shift per +1 step of stage x and of stage y) that the largest number of
    links agree with. Hypotheses are taken from the candidates of the pure-x and pure-y links; the two axes must be
    nearly orthogonal on the camera (ORTHO_TOL_DEG; measured 0.003 deg on the twin, a real stage is within about a
    degree). Every link then votes with its best candidate that is consistent in direction and length, so one link
    that registered on a spurious peak cannot decide the axes. Returns (score, sx, sy) or (0, None, None)."""
    hx = [cd for L in links if L["d"] == (1, 0) for cd in L["c"][:3] if cd[0] >= NCC_MIN]
    hy = [cd for L in links if L["d"] == (0, 1) for cd in L["c"][:3] if cd[0] >= NCC_MIN]
    best = (0.0, None, None)
    for cx in hx:
        for cy in hy:
            lx, ly = math.hypot(*cx[1]), math.hypot(*cy[1])
            if abs(float(np.dot(cx[1], cy[1]))) / (lx * ly) > math.sin(math.radians(ORTHO_TOL_DEG)):
                continue
            sc = _link_score(links, cx[1], cy[1])
            if sc > best[0]:
                best = (sc, cx[1], cy[1])
    return best


def _prep(d, pxn):
    """normalised, flattened image for correlation / detection (background scale 35 nm-ish smooth)"""
    bg = ndi.gaussian_filter(d, 40.0 * PX_REF_NM / pxn)
    x = d / np.maximum(bg, 1e-9) - 1.0
    return x


def _measure(sub_mask, sl, r, sig, pxn, band):
    rr, cc = np.nonzero(sub_mask)
    rr = rr + sl[0].start; cc = cc + sl[1].start
    area = len(rr)
    r0, c0 = rr.mean(), cc.mean()
    cov = np.cov(np.vstack([rr - r0, cc - c0])) if area > 2 else np.eye(2)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    L = 4.0 * math.sqrt(max(ev[0], 1e-6)) * pxn
    W = 4.0 * math.sqrt(max(ev[1], 1e-6)) * pxn
    dA = math.sqrt(4 * area * pxn ** 2 / math.pi)
    dark = float(r[rr, cc].mean() / sig)
    # edge-signal doublet thickness: area of the above-threshold edge pixels inside the body / its perimeter
    perim = float(sub_mask.sum() - ndi.binary_erosion(sub_mask).sum())
    nband = float((band[sl] & sub_mask).sum())
    t_nm = nband / max(perim, 1.0) * pxn
    ring = 1.0 - nband / max(float(area), 1.0)      # fraction of the body whose interior is not above threshold
    return r0, c0, area, L, W, dA, dark, t_nm, ring


def _classify(dA, L, W, dark, t_nm, measured, pxn, ring=0.0, tb=0.0):
    """(eqd, aspect, eqd_lo, eqd_hi, aspect_lo, aspect_hi) from the mask dimensions minus the measured band thickness,
    or None (not a particle). eqd = volume-equivalent diameter (nm); the _lo/_hi values are the same quantities with
    every mask dimension moved by +-SLACK_PX pixels. Elongated bodies and compact bodies without a resolved interior
    lose 2 t per dimension; a ring-like compact body loses its own band thickness tb per dimension (see the module
    docstring)."""
    if L > L_MAX_NM:
        return None
    t = 2.0 * t_nm if measured else 0.0
    sl = SLACK_PX * pxn
    asp = L / max(W, 1e-6)
    if asp > ROD_ASP:
        def rod(dd):
            w = max(W / 1.155 - t + dd, 2.0)
            ell = max(L / 1.155 - t + dd, w)
            return (1.5 * w * w * ell) ** (1.0 / 3.0), ell / w
        e0, a0 = rod(0.0)
        e1, a1 = rod(-sl)
        e2, a2 = rod(sl)
        w0 = max(W / 1.155 - t, 2.0)
        l0 = max(L / 1.155 - t, w0)
        a_lo = max(l0 - sl, 1.0) / (w0 + sl)
        a_hi = (l0 + sl) / max(w0 - sl, 2.0)
        return e0, a0, min(e1, e2), max(e1, e2), min(a_lo, a0), max(a_hi, a0)
    if measured and ring >= RING_MIN_FRAC and tb > 0:
        t = min(max(tb, BAND_CLIP[0] * t_nm), BAND_CLIP[1] * t_nm)
    d2 = max(dA - t, 2.0)
    a_c = max(asp, 1.0)
    return 1.05 * d2, a_c, 1.05 * max(d2 - sl, 2.0), 1.05 * (d2 + sl), a_c, a_c


def _disk(rad):
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    return (yy * yy + xx * xx) <= rad * rad


def _detect(x, px, k=None, close_fine_nm=11.7, close_coarse_nm=26.4, dark_au=-2.5, rod_asp=1.9):
    """Particles in one tile. Returns (row, col, dA, L, W, dark, t_nm, ring, area_px) (nm; dark = mean deviation / noise).
    Under-focus makes every particle edge a Fresnel fringe: |local deviation| > k sigma marks the edges, closing +
    hole filling turns them into particle areas. Large weak (light-element) cubes often show only their outline;
    their pieces are merged with a coarser closing. Size: projected area-equivalent diameter dA, scaled to the
    volume-equivalent diameter in _classify (after the measured edge-doublet thickness is removed)."""
    k = K_SIGMA if k is None else k
    pxn = px * 1e9
    sc = PX_REF_NM / pxn           # pixels per reference pixel
    close_fine = max(1, int(round(close_fine_nm / pxn)))
    close_coarse = max(2, int(round(close_coarse_nm / pxn)))
    s = ndi.gaussian_filter(x, 1.0 * sc)
    r = s - ndi.gaussian_filter(s, 12.0 * sc)
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    dev = ndi.gaussian_filter(np.abs(r), 1.0 * sc)
    edge = dev > k * sig
    fine = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(edge, iterations=close_fine)), iterations=1)
    fl, nf = ndi.label(fine)
    out = []
    if nf == 0:
        return out
    fsl = ndi.find_objects(fl)
    # A body with a solid dark core (rod, dense sphere, solid cube: deep minimum of the deviation) is a finished
    # particle and is never merged with a neighbour. Only fringe-only pieces (no core) are candidates for the coarse
    # merge. Without this rule a small rod standing beside a cube was fused with the cube into one compact object
    # and lost (seen on stored tiles: about 10 % of the wanted rods). Depth = 5th percentile of the deviation inside
    # the body in noise sigmas (a signal-to-noise measure).
    solid = set()
    for kk, sl in enumerate(fsl, start=1):
        if sl is None:
            continue
        sub = fl[sl] == kk
        if np.percentile(r[sl][sub], 5.0) < -SOLID_SIGMA * sig:
            solid.add(kk)
    weak_fine = fine & ~np.isin(fl, list(solid)) if solid else fine
    disk = _disk(close_coarse)
    pad = close_coarse + 1
    cf = ndi.binary_closing(np.pad(weak_fine, pad), structure=disk)[pad:-pad, pad:-pad]
    coarse = ndi.binary_opening(ndi.binary_fill_holes(cf), iterations=2)
    cl, nc = ndi.label(coarse)
    csl = ndi.find_objects(cl)
    members = {}
    for kk, sl in enumerate(fsl, start=1):
        if sl is None:
            continue
        if kk in solid:
            members.setdefault(0, []).append(kk)      # solid bodies stay single objects
            continue
        sub = fl[sl] == kk
        c_ids = cl[sl][sub]
        c_id = int(np.bincount(c_ids).argmax()) if c_ids.size else 0
        members.setdefault(c_id, []).append(kk)
    for c_id, ks in members.items():
        if c_id > 0 and len(ks) >= 2:
            sl = csl[c_id - 1]
            sub = cl[sl] == c_id
            r0, c0, area, L, W, dA, dark, tn, ring = _measure(sub, sl, r, sig, pxn, edge)
            if dark > dark_au and dA < 150:
                # outline pieces of one weak particle
                asp = L / max(W, 1e-6)
                if asp < rod_asp:
                    out.append((r0, c0, dA, L, W, dark, tn, ring, area))
                    continue
        for kk in ks:
            sl = fsl[kk - 1]
            sub = fl[sl] == kk
            if sub.sum() < 6:
                continue
            r0, c0, area, L, W, dA, dark, tn, ring = _measure(sub, sl, r, sig, pxn, edge)
            out.append((r0, c0, dA, L, W, dark, tn, ring, area))
    return out


def _read(getter):
    try:
        return getter()
    except Exception:
        return None


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), step_frac=0.70, n=1024, exposure=4.0,
        defocus_um=None, mag=20000, debug=False):
    m = microscope
    t0 = time.time()
    notes = []
    p0 = m.specimen.stage.position
    x0, y0 = p0.x, p0.y
    # remember what is changed, to restore it at the end
    mag0 = _read(lambda: m.optics.magnification.value)
    int0 = _read(lambda: m.optics.intensity)
    df0 = _read(lambda: m.optics.focusing.tem.defocus)
    try:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    except Exception as e:
        notes.append("magnification not set: %s" % type(e).__name__)
    # spread the beam so that the whole field is lit (the small probe image also gives the pixel size)
    px_probe = None
    n_probe = None
    try:
        d, px = _grab(m, 256, 0.05)
        px_probe = px
        n_probe = d.shape[1]            # the camera may return another size than requested: use the returned one
        lit = (d > 0.3 * np.percentile(d, 99)).mean()
        if lit < 0.97:
            for it in (0.6, 0.65, 0.55, 0.7, 0.3):
                m.optics.intensity = it
                d, px = _grab(m, 256, 0.05)
                if (d > 0.3 * np.percentile(d, 99)).mean() > 0.97:
                    break
            else:
                notes.append("field not fully lit")
    except Exception as e:
        notes.append("illumination not checked: %s" % type(e).__name__)
    # defocus: from the wavelength (accelerating voltage) and the pixel size at the working image size n
    volts = _read(lambda: float(m.source.acceleration_voltage))
    if volts is None:
        volts = _read(lambda: float(m.source.acceleration_voltage.value))
    if volts is not None and volts < 1e3:
        volts *= 1e3
    voltage_assumed = volts is None or not (2e4 <= volts <= 4e5)
    if voltage_assumed:
        volts = VOLTAGE_ASSUMED_V
        notes.append("accelerating voltage not read: %.0f kV assumed" % (volts / 1e3))
    fringe_nm = None
    if defocus_um is None:
        defocus_um = DEFOCUS_DEFAULT_UM
        if px_probe is not None and n_probe:
            px_n = px_probe * float(n_probe) / n   # same field of view, n pixels across
            defocus_um, fringe_nm, _ = _choose_defocus_um(px_n * 1e9, volts, size_nm, aspect)
        else:
            notes.append("pixel size unknown before the raster: default defocus used")
    try:
        m.optics.focusing.tem.defocus = (df0 if df0 is not None else 0.0) + defocus_um * 1e-6
    except Exception as e:
        notes.append("defocus not set: %s" % type(e).__name__)

    tiles = []
    px = None
    step_nm = None
    grid_h = 1
    grid = [(0, 0)]
    try:
        # raster as a square spiral: every step is a pure stage-x or pure stage-y move, so the image displacement
        # of each step gives the direction of that stage axis on the camera (the travel length is not exact).
        # The first tile is taken at the start position; the raster size follows from the measured field of view.
        kg = 0
        while kg < len(grid):
            (i, j) = grid[kg]
            kg += 1
            try:
                if step_nm is not None:
                    m.specimen.stage.absolute_move(StagePosition(x=x0 + i * step_nm * 1e-9, y=y0 + j * step_nm * 1e-9))
                    time.sleep(SETTLE_S)
                d, px = _grab(m, n, exposure)
            except Exception as e:
                notes.append("tile %s failed: %s" % (str((i, j)), type(e).__name__))
                continue
            if step_nm is None:
                fov_nm = n * px * 1e9
                step_nm = step_frac * fov_nm            # 2/3 of the measured field of view
                grid_h = 1
                while grid_h < H_MAX and grid_h * step_nm * TRAVEL_MIN + 0.5 * fov_nm < BOX_NM:
                    grid_h += 1
                if grid_h * step_nm * TRAVEL_MIN + 0.5 * fov_nm < BOX_NM:
                    notes.append("raster limited to %d x %d tiles: the +-%.0f nm box may not be covered" %
                                 (2 * grid_h + 1, 2 * grid_h + 1, BOX_NM))
                grid = _spiral_grid(grid_h)
                kg = 1
            tiles.append(dict(ij=(i, j), x=_prep(d, px * 1e9)))
    finally:
        # restore stage, condenser, magnification and focus
        try:
            m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
        except Exception as e:
            notes.append("stage not restored: %s" % type(e).__name__)
        if int0 is not None:
            try:
                m.optics.intensity = int0
            except Exception as e:
                notes.append("intensity not restored: %s" % type(e).__name__)
        if mag0 is not None:
            try:
                m.optics.magnification.value = mag0
            except Exception as e:
                notes.append("magnification not restored: %s" % type(e).__name__)
        if df0 is not None:
            try:
                m.optics.focusing.tem.defocus = df0
            except Exception as e:
                notes.append("defocus not restored: %s" % type(e).__name__)
    restored = {"defocus_start_m": df0, "defocus_end_m": _read(lambda: m.optics.focusing.tem.defocus),
                "intensity_start": int0, "intensity_end": _read(lambda: m.optics.intensity),
                "stage_start_nm": [x0 * 1e9, y0 * 1e9],
                "stage_end_nm": _read(lambda: [m.specimen.stage.position.x * 1e9, m.specimen.stage.position.y * 1e9])}
    if len(tiles) < 2 or px is None:
        return {"positions_nm": [], "error": "fewer than 2 tiles acquired", "notes": notes, "restored": restored,
                "n_tiles": len(tiles), "seconds": time.time() - t0}
    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, step_nm, debug)
    cov = res.get("box_coverage")
    if cov is not None and cov < COVER_WARN:
        notes.append("only %.0f %% of the +-%.0f nm box is covered by registered tiles" % (100.0 * cov, BOX_NM))
    res["notes"] = notes
    res["restored"] = restored
    res["step_nm"] = step_nm
    res["raster_tiles_per_side"] = 2 * grid_h + 1
    res["pixel_nm"] = px * 1e9
    res["size_model"] = ("elongated / non-hollow bodies: mask minus 2 x measured edge-band thickness (t per side; the "
                         "factor 2 is a geometric assumption checked on the twin only); ring-like compact bodies: mask "
                         "minus their own measured band thickness; accepted when the +-%.1f px interval overlaps the "
                         "window (see docstring), K_SIGMA=%.1f" % (SLACK_PX, K_SIGMA))
    res["defocus_applied_um"] = defocus_um
    res["fringe_period_nm"] = fringe_nm
    res["acceleration_voltage_v"] = volts
    res["voltage_assumed"] = voltage_assumed
    res["seconds"] = time.time() - t0
    if debug:
        res["tiles"] = [(t["ij"], t["x"].astype(np.float32)) for t in tiles]
        res["px"] = px; res["x0y0"] = (x0, y0)
    return res


def _lsq(eqs, N):
    """weighted least squares for the tile origins (row, col) with tile 0 fixed at 0; eqs = (k, l, s, w) meaning
    origin[l] - origin[k] = s."""
    A = np.zeros((len(eqs) * 2 + 2, N * 2)); b = np.zeros(len(eqs) * 2 + 2)
    for e, (k, l, s, wt) in enumerate(eqs):
        for c in range(2):
            A[2 * e + c, 2 * l + c] = wt; A[2 * e + c, 2 * k + c] = -wt; b[2 * e + c] = wt * s[c]
    A[-2, 0] = 1; A[-1, 1] = 1
    off, *_ = np.linalg.lstsq(A, b, rcond=None)
    return off.reshape(N, 2)


def _solve_links(eqs, N, tol_px=LINK_TOL_PX, max_drop=8):
    """joint solution of all links; the link that disagrees most with the solution is dropped while its residual is
    above max(tol_px, 3 x median residual) and enough links remain to connect the tiles. Returns the origins, the
    links kept, the number dropped and the residuals (px) of the links kept."""
    act = list(eqs)
    dropped = 0
    while True:
        off = _lsq(act, N)
        res = [float(np.hypot(*(off[l] - off[k] - s))) for (k, l, s, wt) in act]
        if not res:
            break
        w = int(np.argmax(res))
        tol = max(tol_px, 3.0 * float(np.median(res)))
        if res[w] <= tol or len(act) <= N - 1 or dropped >= max_drop:
            break
        act.pop(w)
        dropped += 1
    return off, act, dropped, res


def _axis_dir(vecs):
    """mean direction of unit step vectors after discarding steps more than STEP_TOL_DEG from the median angle.
    Returns (unit vector, number kept, number used, spread in deg of the kept ones)."""
    if not vecs:
        return None, 0, 0, 0.0
    ang = np.array([math.atan2(v[0], v[1]) for v in vecs])
    ref = np.arctan2(np.median(np.sin(ang)), np.median(np.cos(ang)))
    dev = np.degrees(np.angle(np.exp(1j * (ang - ref))))
    keep = np.abs(dev) <= STEP_TOL_DEG
    if not keep.any():
        return None, 0, len(vecs), 0.0
    u = np.sum([vecs[i] for i in range(len(vecs)) if keep[i]], axis=0)
    return u / np.hypot(*u), int(keep.sum()), len(vecs), float(np.std(dev[keep]))


def _coverage(off, linked, Rimg, pxn, n, edge):
    """fraction of the +-BOX_NM box (stage frame, relative to the first tile centre) that lies inside at least one
    registered tile (further than `edge` pixels from the tile border)."""
    g = np.linspace(-BOX_NM + 25.0, BOX_NM - 25.0, 60)
    gx, gy = np.meshgrid(g, g)
    v = np.stack([gx.ravel(), gy.ravel()], axis=1)
    p = (v @ Rimg) / pxn + (n - 1) / 2.0            # pixel (row, col) in the frame of tile 0, centre-referenced
    cov = np.zeros(len(v), dtype=bool)
    for k in linked:
        q = p - off[k]
        cov |= (q.min(axis=1) >= edge) & (q.max(axis=1) <= n - 1 - edge)
    return float(cov.mean())


def _axis_lsq(tiles, off, linked):
    """fallback camera directions of the stage axes: least-squares fit of the registered tile origins to
    origin(i, j) = i * a + j * b over all linked tiles (the raster indices are commanded stage steps). Returns unit
    vectors (ux, uy) or (None, None) when the linked tiles do not span both axes."""
    ks = sorted(linked)
    G = np.array([[tiles[k]["ij"][0], tiles[k]["ij"][1]] for k in ks], dtype=float)
    if len(ks) < 3 or np.linalg.matrix_rank(G) < 2:
        return None, None
    O = np.array([off[k] - off[0] for k in ks])
    ab, *_ = np.linalg.lstsq(G, O, rcond=None)
    na, nb = np.hypot(*ab[0]), np.hypot(*ab[1])
    if na < 1 or nb < 1:
        return None, None
    return ab[0] / na, ab[1] / nb


def _analyse(tiles, px, n, x0, y0, size_nm, aspect, step_nm, debug=False):
    """stitch the tiles, detect and classify particles; positions in stage nm."""
    pxn = px * 1e9

    # pairwise shifts between neighbours -> positions (robust joint least squares)
    idx = {t["ij"]: k for k, t in enumerate(tiles)}
    step_px = step_nm / pxn
    cache = {}
    links = []
    for k, t in enumerate(tiles):
        i, j = t["ij"]
        for dd in ((1, 0), (0, 1), (1, 1), (1, -1)):
            nb = (i + dd[0], j + dd[1])
            if nb in idx:
                nom = step_px * math.hypot(dd[0], dd[1])
                cds = _cands(t["x"], tiles[idx[nb]]["x"], REG_FRAC[0] * nom, REG_FRAC[1] * nom, cache)
                links.append({"k": k, "l": idx[nb], "d": dd, "c": cds})
    # the stage-axis hypothesis that most links agree with decides which candidate of every link is the true one
    vote, sx, sy = _pick_axes(links)
    eqs = []
    if sx is not None:
        for L in links:
            pred = L["d"][0] * sx + L["d"][1] * sy
            tol = PURE_TOL_DEG if (L["d"][0] == 0 or L["d"][1] == 0) else DIAG_TOL_DEG
            ok = [cd for cd in L["c"] if cd[0] >= NCC_MIN and _gate(pred, cd[1], tol)]
            if ok:
                # feature at p in tile k is at p+s in tile nb -> origin of nb = origin of k - s
                eqs.append((L["k"], L["l"], -ok[0][1], ok[0][0]))
    N = len(tiles)
    off, eqs_kept, n_dropped, link_res = _solve_links(eqs, N)
    linked = {0}
    for _ in range(N):
        for (k, l, s, wt) in eqs_kept:
            if k in linked or l in linked:
                linked |= {k, l}

    # camera <-> stage axes from the pure-axis steps between consecutive tiles of the spiral
    vx, vy = [], []
    for k in range(1, N):
        if k not in linked or (k - 1) not in linked:
            continue
        di = tiles[k]["ij"][0] - tiles[k - 1]["ij"][0]
        dj = tiles[k]["ij"][1] - tiles[k - 1]["ij"][1]
        v = off[k] - off[k - 1]
        nv = np.hypot(*v)
        if nv < 1:
            continue
        if di != 0 and dj == 0:
            vx.append(np.sign(di) * v / nv)
        elif dj != 0 and di == 0:
            vy.append(np.sign(dj) * v / nv)
    ux, kx, tx, spx = _axis_dir(vx)
    uy, ky, ty, spy = _axis_dir(vy)
    axis_source = "pure steps"
    if (ux is None or uy is None) and len(linked) >= 3:
        # not enough usable pure steps: fit the directions to all registered tile origins instead
        lx, ly = _axis_lsq(tiles, off, linked)
        if lx is not None and ly is not None:
            ux, uy = lx, ly
            axis_source = "least squares over tiles"
    base = {"n_tiles": len(tiles), "n_tiles_linked": len(linked), "links": len(eqs), "links_dropped": n_dropped,
            "links_candidates_found": sum(1 for L in links if L["c"]), "links_possible": len(links),
            "axis_vote_ncc_sum": float(vote),
            "link_residual_px_max": float(max(link_res)) if link_res else None,
            "link_residual_px_median": float(np.median(link_res)) if link_res else None,
            "axis_steps": [kx, ky], "axis_steps_seen": [tx, ty], "axis_spread_deg": [spx, spy],
            "axis_source": axis_source}
    if ux is None or uy is None or len(linked) < 2:
        base.update({"positions_nm": [], "error": "camera/stage axes could not be measured (tiles not registered)"})
        return base
    B = np.vstack([ux, uy])  # rows: camera (row, col) direction of stage +x, +y
    # deviation of the two measured camera directions from orthogonality (a measurement; the matrix below is the
    # nearest orthogonal one)
    base["axis_skew_deg"] = float(math.degrees(math.asin(max(0.0, min(1.0, abs(float(ux @ uy)))))))
    U, _, Vt = np.linalg.svd(B)
    Rimg = U @ Vt  # stage vector -> image vector (row, col) is v_stage @ Rimg; inverse is the transpose
    edge = 10
    base["box_coverage"] = _coverage(off, sorted(linked), Rimg, pxn, n, edge)
    dets = []
    for k, t in enumerate(tiles):
        if k not in linked:
            continue
        for det in _detect(t["x"], px):
            dets.append((k,) + tuple(det))
    # population edge-doublet thickness from ring-like bodies (hole-filled bodies whose interior is not above threshold)
    ring_t = [d[7] for d in dets if d[9] > RING_MIN_AREA_PX and d[8] > RING_MIN_FRAC and d[3] < 4.0 * 1e3]
    t_pop = float(np.median(ring_t)) if len(ring_t) >= MIN_RING_BODIES else None
    measured = t_pop is not None
    found = []
    for d in dets:
        k, r, c = d[0], d[1], d[2]
        ca = _classify(d[3], d[4], d[5], d[6], t_pop if measured else 0.0, measured, pxn, d[8], d[7])
        if ca is None:
            continue
        eqd, a, e_lo, e_hi, a_lo, a_hi = ca
        de = min(r, c, n - 1 - r, n - 1 - c)
        if de < edge:
            continue
        pr = off[k, 0] + r - (n - 1) / 2.0
        pc = off[k, 1] + c - (n - 1) / 2.0
        v = np.array([pr, pc]) * pxn @ Rimg.T
        found.append((v[0], v[1], eqd, a, de, e_lo, e_hi, a_lo, a_hi) + tuple(d[3:]))
    # merge duplicates from overlaps: keep the copy farthest from its tile edge
    found.sort(key=lambda f: -f[4])
    kept = []
    for f in found:
        if all(math.hypot(f[0] - g[0], f[1] - g[1]) > max(0.5 * max(f[2], g[2]), 12.0) for g in kept):
            kept.append(f)
    pos = []
    n_box = n_best = 0
    hist_edges = [0, 10, 20, 30, 40, 60, 120, 1e9]
    hist = [0] * (len(hist_edges) - 1)
    n_elong = 0
    for f in kept:
        vx_, vy_, eqd, a = f[:4]
        e_lo, e_hi, a_lo, a_hi = f[5:9]
        if abs(vx_) > BOX_NM or abs(vy_) > BOX_NM:
            continue
        n_box += 1
        for hb in range(len(hist)):
            if hist_edges[hb] <= eqd < hist_edges[hb + 1]:
                hist[hb] += 1
        n_elong += int(a > ROD_ASP)
        # accept when the +-SLACK_PX uncertainty interval of the size and of the aspect overlaps the wanted window
        if not (e_hi >= size_nm[0] and e_lo <= size_nm[1] and a_hi >= aspect[0] and a_lo <= aspect[1]):
            continue
        if size_nm[0] <= eqd <= size_nm[1] and aspect[0] <= a <= aspect[1]:
            n_best += 1
        pos.append([x0 * 1e9 + vx_, y0 * 1e9 + vy_])
    res = dict(base)
    # scalar diagnostics (inside the +-3 um box): candidate size histogram, how many were returned only through the
    # uncertainty interval
    res.update({"candidates_in_box": n_box, "candidates_by_eqd_nm": dict(zip(["<10", "10-20", "20-30", "30-40", "40-60", "60-120", ">120"], hist)),
                "candidates_elongated": n_elong, "returned_best_estimate_inside": n_best, "returned_total": len(pos)})
    res.update({"positions_nm": pos, "n_detected": len(kept), "edge_doublet_nm": t_pop, "size_model_measured": measured,
                "n_ring_bodies": len(ring_t), "n_merged_duplicates": len(found) - len(kept),
                "image_to_stage": Rimg.T.tolist(),
                "rotation_deg": float(math.degrees(math.atan2(Rimg[0, 1], Rimg[0, 0])))})
    if len(linked) < len(tiles):
        res["notes_tiles"] = "%d of %d tiles could not be registered and were skipped" % (len(tiles) - len(linked), len(tiles))
    if debug:
        res["detections"] = [[x0 * 1e9 + f[0], y0 * 1e9 + f[1]] + [float(v) for v in f[2:]] for f in kept]
    return res
