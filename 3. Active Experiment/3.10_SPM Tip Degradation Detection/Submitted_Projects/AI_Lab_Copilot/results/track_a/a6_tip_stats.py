"""A6: tip-estimate statistics per scan (worker side of a6_tip_bench.py).

Two jobs per generated scan:
  A. radius per line by four rules (finalize split at the detector alarm, same split + 18 nm, 2 nm everywhere,
     finalize logic with the true onset as split) and the Villarrubia block fits against the true radius.
  B. causal window statistics: window [a, b) against the reference [a - 256, a), image levelled on rows [0, b)
     only, tips estimated on each part separately (segment_tip constants: kernel half-width 16 nm, 2 sigma).

Statistics (window W, reference R; Tw, Tr their Villarrubia estimates):
  dR          fit_radius(Tw) - fit_radius(Tr)                 (the present "block fit minus reference" idea)
  cert_w      fraction of W pixels certified by Tw (certainty_map); cert_lr = log ratio to the same on R
  top_res     median over prominent tops of W of the rms gap between the top's patch and Tw (/ clip depth,
              clip = max(5 thresh, 0.25 relief of W));
              small = every top is a copy of the tip. top_res_lr = log ratio to the same on R with Tr
  top_res_old same tops of W against the OLD tip Tr; old_minus_own = top_res_old - top_res
  curv_sd     sd of log top curvature (fast axis) over the tops of W; curv_sd_d = minus the same on R
  open_old    fraction of W pixels with W - open(W, Tr) > 2 thresh: features narrower than the old tip allows
  open_rev    fraction of R pixels with R - open(R, Tw) > 2 thresh: the old image is inconsistent with Tw
  lobe_x      highest second-apex lobe of the big-kernel (42 nm) estimate of W (height above the valley on the
              path from the apex, offsets shallower than 0.6 relief), minus the same on R, in units of thresh
  ghost       corr of high-passed W with itself shifted by the lobe offset of W's estimate, minus the same
              correlation on R at that offset
Truth per window (not used by any statistic): tip sensitivity of the scene D(y) = mean_x of the 1-D dilation of
the true surface by a 15 nm tip minus by a 2 nm tip; soft = mean D on W / mean D on R.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from copilot.detect import segment_tip as st
from copilot.tip import villarrubia as v

REF = 256
WIN = 128
LOBE_NM = 42.0


def noise_thresh(trace: np.ndarray, retrace: np.ndarray) -> float:
    """2 sigma of the per-sample trace-retrace noise, as segment_tip."""
    sigma = float(np.median([st.combine_channels(a, b)[1] for a, b in zip(trace[::8], retrace[::8])]))
    return max(st.THRESH_SIGMAS * sigma, 1e-6)


# ------------------------------------------------------------------ A: radius rules with diagnostics

def recon_radius(image: np.ndarray, thresh: float, step: float, px: float, split: int) -> tuple[np.ndarray, list]:
    """Radius per line exactly as segment_tip.reconstruct (radius part), plus per-block diagnostics.

    Blocks: (a, b, r_block, pinned, r_ref, pinned_ref, value).
    """
    n = image.shape[0]
    split = int(min(max(split, 1), n))
    h = max(2, int(round(st.HALF_NM / px)))
    radius = np.full(n, st.R0_NM)
    blocks = []
    if split >= n:
        return radius, blocks

    def est(rows):
        return v.estimate_tip(rows, 2 * h + 1, thresh, height_step=step)[0]

    def rad(rows, tip):
        relief = float(np.percentile(rows, 99.5) - np.percentile(rows, 0.5))
        return st.fit_radius(tip, px, thresh, 0.6 * relief)

    ref_rows = image[max(0, split - st.REF_LINES):split]
    ref = rad(ref_rows, est(ref_rows))
    values = []
    segs = st.segments(n, split)[1:]
    for a, b in segs:
        rb, pinned = rad(image[a:b], est(image[a:b]))
        if max(ref[0], rb) >= st._RGRID[-1] or min(ref[1], pinned) < 4:
            val = st.FALLBACK_NM
        else:
            val = float(np.clip(st.R0_NM + rb - ref[0], st.R0_NM, st.MAX_RADIUS_NM))
        values.append(val)
        blocks.append((a, b, rb, pinned, ref[0], ref[1], val))
    lines = np.concatenate([np.full(b - a, val) for (a, b), val in zip(segs, values)])
    radius[split:] = st.isotonic_increasing(lines)
    return radius, blocks


# ------------------------------------------------------------------ B: window statistics

def excess_map(tip: np.ndarray, floor: float) -> np.ndarray:
    """Lobe height per offset d: T(d) minus the lowest T on the straight path from the apex to d.

    A single-apex (radially non-increasing) estimate gives <= 0 everywhere; a second apex gives its height above
    the valley between the two apexes. Offsets with T(d) <= -floor (never touched) get -inf.
    """
    h = tip.shape[0] // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    best = np.full(tip.shape, np.inf)
    for t in np.linspace(0.1, 0.9, 17):
        best = np.minimum(best, tip[np.rint(h + t * yy).astype(int), np.rint(h + t * xx).astype(int)])
    ex = tip - best
    ex[(tip <= -floor) | (np.hypot(yy, xx) > h - 2)] = -np.inf  # kernel rim: poorly bounded in a 128-line window
    return ex


def lobe_excess(tip: np.ndarray, px: float, floor: float) -> tuple[float, int, int]:
    """(excess, du, dv): highest lobe of the estimate outside r0 = max(2 px, 4 nm) (see excess_map)."""
    h = tip.shape[0] // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    ex = excess_map(tip, floor)
    ex[np.hypot(yy, xx) < max(2.0, 4.0 / px)] = -np.inf
    i = int(np.argmax(ex))
    if not np.isfinite(ex.flat[i]):
        return 0.0, 0, 0
    return float(ex.flat[i]), int(xx.flat[i]), int(yy.flat[i])


def shift_corr(img: np.ndarray, du: int, dv: int) -> float:
    """Correlation of a high-passed image with itself shifted by (du columns, dv rows)."""
    size = 2 * max(abs(du), abs(dv)) + 3
    hp = img - ndimage.uniform_filter(img, size=size, mode="nearest")
    ny, nx = hp.shape
    if abs(dv) >= ny - 4 or abs(du) >= nx - 4:
        return np.nan
    a = hp[max(0, -dv):ny - max(0, dv), max(0, -du):nx - max(0, du)]
    b = hp[max(0, dv):ny + min(0, dv), max(0, du):nx + min(0, du)]
    a, b = a.ravel(), b.ravel()
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return np.nan
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def tops(img: np.ndarray, h: int, depth: float, max_n: int = 300) -> np.ndarray:
    """(y, x) of local maxima (window 2h+1) at least `depth` above the window minimum, away from the borders."""
    mx = ndimage.maximum_filter(img, size=2 * h + 1, mode="nearest")
    mn = ndimage.minimum_filter(img, size=2 * h + 1, mode="nearest")
    ok = (img == mx) & (img - mn > depth)
    ok[:h], ok[-h:], ok[:, :h], ok[:, -h:] = False, False, False, False
    yx = np.argwhere(ok)
    if len(yx) > max_n:
        prom = (img - mn)[ok]
        yx = yx[np.argsort(-prom)[:max_n]]
    return yx


def top_residual(img: np.ndarray, yx: np.ndarray, tip: np.ndarray, clip: float) -> float:
    """Median over tops of rms(max(patch, -clip) - max(tip, -clip)) over the tip region above -clip, / clip."""
    if len(yx) < 3:
        return np.nan
    h = tip.shape[0] // 2
    t = np.maximum(tip, -clip)
    mask = tip > -clip
    if mask.sum() < 2:
        return np.nan
    out = []
    for y, x in yx:
        p = img[y - h:y + h + 1, x - h:x + h + 1] - img[y, x]
        out.append(np.sqrt(np.mean((np.maximum(p, -clip) - t)[mask] ** 2)))
    return float(np.median(out)) / clip


def curv_sd(img: np.ndarray, yx: np.ndarray, px: float) -> float:
    """sd of log curvature (fast-axis second difference over +-m px, m*px ~ 3 nm) at the tops."""
    m = max(1, int(round(3.0 / px)))
    c = []
    for y, x in yx:
        if m <= x < img.shape[1] - m:
            c.append(-(img[y, x + m] + img[y, x - m] - 2 * img[y, x]) / (m * px) ** 2)
    c = np.array(c)
    c = c[c > 0]
    return float(np.std(np.log(c))) if c.size >= 5 else np.nan


def window_stats(trace: np.ndarray, retrace: np.ndarray, a: int, b: int, px: float,
                 keep: bool = False) -> dict:
    """All statistics of window [a, b) against [a - REF, a); only rows [0, b) are read."""
    image = st.level_image(trace[:b], retrace[:b])
    thresh = noise_thresh(trace[:b], retrace[:b])
    step = v.default_step(image)
    W, R = image[a:b], image[max(0, a - REF):a]
    h = max(2, int(round(st.HALF_NM / px)))
    Tw = v.estimate_tip(W, 2 * h + 1, thresh, height_step=step)[0]
    Tr = v.estimate_tip(R, 2 * h + 1, thresh, height_step=step)[0]
    out: dict = {}

    def relief(x):
        return float(np.percentile(x, 99.5) - np.percentile(x, 0.5))

    rw, pw = st.fit_radius(Tw, px, thresh, 0.6 * relief(W))
    rr, pr = st.fit_radius(Tr, px, thresh, 0.6 * relief(R))
    out.update(r_w=rw, r_r=rr, dR=rw - rr, pin_w=pw, pin_r=pr, thresh=thresh)
    cw = float(v.certainty_map(W, Tw, thresh, step).mean())
    cr = float(v.certainty_map(R, Tr, thresh, step).mean())
    out.update(cert_w=cw, cert_lr=float(np.log((cw + 1e-4) / (cr + 1e-4))))
    clip = max(5.0 * thresh, 0.25 * relief(W))
    yw, yr = tops(W, h, clip), tops(R, h, clip)
    tw, tr = top_residual(W, yw, Tw, clip), top_residual(R, yr, Tr, clip)
    two = top_residual(W, yw, Tr, clip)
    out.update(n_tops_w=len(yw), n_tops_r=len(yr), top_res=tw, top_res_lr=float(np.log(tw / tr)),
               top_res_old=two, old_minus_own=two - tw)
    cw_, cr_ = curv_sd(W, yw, px), curv_sd(R, yr, px)
    out.update(curv_sd=cw_, curv_sd_d=cw_ - cr_)
    out["open_old"] = float(np.mean(W - v.opening(W, Tr, step) > 2 * thresh))
    out["open_rev"] = float(np.mean(R - v.opening(R, Tw, step) > 2 * thresh))
    hg = int(np.ceil(LOBE_NM / px))
    Gw = v.estimate_tip(W, 2 * hg + 1, thresh, height_step=step)[0]
    Gr = v.estimate_tip(R, 2 * hg + 1, thresh, height_step=step)[0]
    ew, du, dv = lobe_excess(Gw, px, 0.6 * relief(W))
    er, _, _ = lobe_excess(Gr, px, 0.6 * relief(R))
    out.update(lobe_x=(ew - er) / thresh, lobe_w=ew / thresh, lobe_du=du, lobe_dv=dv)
    out["ghost"] = shift_corr(W, du, dv) - shift_corr(R, du, dv)
    if keep:
        out["_arrays"] = {"W": W, "R": R, "Tw": Tw, "Tr": Tr, "Gw": Gw, "Gr": Gr, "thresh": thresh,
                          "floor_w": 0.6 * relief(W), "floor_r": 0.6 * relief(R)}
    return out


def tip_sensitivity(surface: np.ndarray, px: float) -> np.ndarray:
    """D(y): mean over x of the fast-axis dilation of the true surface by a 15 nm tip minus by a 2 nm tip."""
    h = int(np.ceil(30.0 / px))
    u = np.abs(np.arange(-h, h + 1)) * px
    s = np.asarray(surface, np.float64)
    out = []
    for R in (15.0, 2.0):
        k = -st._depth(u, R)[None, :]
        out.append(v.dilate(s, k))
    return (out[0] - out[1]).mean(axis=1)


def oracle_ghost(trace: np.ndarray, retrace: np.ndarray, a: int, b: int, du: int, dv: int) -> float:
    """Ghost correlation at the TRUE lobe offset (diagnostic only)."""
    image = st.level_image(trace[:b], retrace[:b])
    return shift_corr(image[a:b], du, dv) - shift_corr(image[max(0, a - REF):a], du, dv)
