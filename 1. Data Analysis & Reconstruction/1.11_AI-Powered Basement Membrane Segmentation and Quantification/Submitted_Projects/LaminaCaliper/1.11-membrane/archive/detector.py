"""Membrane DETECTOR from the two-line signature (no mask, no training).

Score at one position and one of 12 directions:
  profile +/-150 nm through the position (1-px steps, linear interpolation),
  smoothed by 1 px; darkest point on the left in [-110, -25] nm and on the
  right in [25, 110] nm (must be a true local minimum, not at the search edge);
  bright level = max within +/-20 nm; depths = bright - each minimum.
  score = min(depth_left, depth_right) / sigma  if separation in [60, 200] nm,
  else 0.  sigma = noise from raw pixels (noise_px) of the whole image.
Score map = best score over directions (also keeps separation, direction).
Coarse grid every 4 px, then full resolution near grid hits.
Detection = score >= 3 (fixed, as in the measurement), small closing,
skeleton, pieces shorter than 500 nm removed. Band = disk of radius
separation/2 around each kept skeleton pixel.
"""
import time

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize, disk

from separation import noise_px

HALF_NM = 150
LEFT, RIGHT, CENTRE = (-110, -25), (25, 110), 20
SEP_RANGE = (60, 200)
N_DIR = 12
GRID = 4
THRESH = 3.0
MIN_LEN_NM = 500
CAP_S = 600
CHUNK = 40000


def score_points(img, px, sig, r, c):
    n = int(round(HALF_NM / px))
    t = np.arange(-n, n + 1, dtype=float)
    tn = t * px
    iL = np.flatnonzero((tn >= LEFT[0]) & (tn <= LEFT[1]))
    iR = np.flatnonzero((tn >= RIGHT[0]) & (tn <= RIGHT[1]))
    iC = np.flatnonzero(np.abs(tn) <= CENTRE)
    best = np.zeros(len(r), np.float32)
    bsep = np.zeros(len(r), np.float32)
    bdir = np.zeros(len(r), np.int8)
    for k, a in enumerate(np.arange(N_DIR) * np.pi / N_DIR):
        nr, nc = np.sin(a), np.cos(a)
        for s0 in range(0, len(r), CHUNK):
            rr = r[s0:s0 + CHUNK, None] + t[None, :] * nr
            cc = c[s0:s0 + CHUNK, None] + t[None, :] * nc
            P = ndi.map_coordinates(img, [rr.ravel(), cc.ravel()], order=1,
                                    mode="nearest").reshape(rr.shape)
            P = ndi.gaussian_filter1d(P, 1.0, axis=1)
            ar = np.arange(len(P))
            jL = np.argmin(P[:, iL], 1)
            jR = np.argmin(P[:, iR], 1)
            vL, vR = P[ar, iL[jL]], P[ar, iR[jR]]
            cen = P[:, iC].max(1)
            sep = tn[iR[jR]] - tn[iL[jL]]
            sc = np.minimum(cen - vL, cen - vR) / sig
            ok = ((jL > 0) & (jL < len(iL) - 1) & (jR > 0) & (jR < len(iR) - 1)
                  & (sep >= SEP_RANGE[0]) & (sep <= SEP_RANGE[1]))
            sc = np.where(ok, sc, 0)
            upd = sc > best[s0:s0 + CHUNK]
            best[s0:s0 + CHUNK][upd] = sc[upd]
            bsep[s0:s0 + CHUNK][upd] = sep[upd]
            bdir[s0:s0 + CHUNK][upd] = k
    return best, bsep, bdir


def detect(img, px, sig=None):
    t0 = time.time()
    img = img.astype(np.float32)
    H, W = img.shape
    sig = noise_px(img) if sig is None else sig
    m = int(np.ceil(HALF_NM / px))
    gr, gc = np.meshgrid(np.arange(m, H - m, GRID), np.arange(m, W - m, GRID), indexing="ij")
    s, _, _ = score_points(img, px, sig, gr.ravel().astype(float), gc.ravel().astype(float))
    t_coarse = time.time() - t0
    # full resolution near coarse hits
    hit = np.zeros((H, W), bool)
    hit[gr.ravel()[s >= THRESH], gc.ravel()[s >= THRESH]] = True
    cand = ndi.binary_dilation(hit, structure=np.ones((2 * GRID + 1, 2 * GRID + 1)))
    cand[:m] = cand[-m:] = False
    cand[:, :m] = cand[:, -m:] = False
    rr, cc = np.nonzero(cand)
    score = np.zeros((H, W), np.float32)
    sepm = np.zeros((H, W), np.float32)
    dirm = np.full((H, W), -1, np.int8)
    capped = False
    step = 200000
    for s0 in range(0, len(rr), step):
        if time.time() - t0 > CAP_S:
            capped = True
            break
        b, sp, dr = score_points(img, px, sig, rr[s0:s0 + step].astype(float),
                                 cc[s0:s0 + step].astype(float))
        score[rr[s0:s0 + step], cc[s0:s0 + step]] = b
        sepm[rr[s0:s0 + step], cc[s0:s0 + step]] = sp
        dirm[rr[s0:s0 + step], cc[s0:s0 + step]] = dr
    det = ndi.binary_closing(score >= THRESH, structure=disk(2))
    skel = skeletonize(det)
    lab, n = ndi.label(skel, structure=np.ones((3, 3)))
    sizes = ndi.sum(skel, lab, np.arange(1, n + 1)) * px
    keep_ids = np.flatnonzero(sizes >= MIN_LEN_NM) + 1
    skel_k = np.isin(lab, keep_ids)
    # separation at skeleton pixels: take the local max-score neighbour's value
    sep_s = ndi.maximum_filter(np.where(score >= THRESH, sepm, 0), size=5)
    band = np.zeros((H, W), bool)
    rad = np.clip(np.round(sep_s / 2 / px), 1, None).astype(int)
    for rv in np.unique(rad[skel_k]):
        band |= ndi.binary_dilation(skel_k & (rad == rv), structure=disk(int(rv)))
    lab_k = np.where(skel_k, lab, 0)
    return dict(score=score, sep=sepm, dir=dirm, det=det, skel=skel_k, lab=lab_k,
                band=band, sigma=sig, n_cand=len(rr), capped=capped,
                t_coarse=t_coarse, t_total=time.time() - t0, comp_len=dict(zip(keep_ids, sizes[keep_ids - 1])))


def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else np.nan


# ---------------------------------------------------------------------------
# Version 2: average along the line over STRIP_NM before scoring, and use a
# sigma measured on the same averaged image (texture + noise at the signature
# scale). Threshold stays 3 sigma; post-processing as in version 1.
# ---------------------------------------------------------------------------
STRIP_NM = 200
SIG_SCALE_NM = 40


def _shift0(A, o):
    """B[i] = A[i + o] along axis 0, NaN where undefined."""
    B = np.full_like(A, np.nan)
    if o > 0:
        B[:-o] = A[o:]
    elif o < 0:
        B[-o:] = A[:o]
    else:
        B[:] = A
    return B


def _score_rotated(A, px):
    n = int(round(HALF_NM / px))
    offs = np.arange(-n, n + 1)
    tn = offs * px
    oL = offs[(tn >= LEFT[0]) & (tn <= LEFT[1])]
    oR = offs[(tn >= RIGHT[0]) & (tn <= RIGHT[1])]
    oC = offs[np.abs(tn) <= CENTRE]

    def run_min(os_):
        best = np.full_like(A, np.inf)
        arg = np.zeros(A.shape, np.int16)
        bad = np.zeros(A.shape, bool)
        for o in os_:
            v = _shift0(A, o)
            bad |= np.isnan(v)
            u = v < best
            best = np.where(u, v, best)
            arg = np.where(u, o, arg)
        return best, arg, bad

    vL, aL, bL = run_min(oL)
    vR, aR, bR = run_min(oR)
    cen = np.full_like(A, -np.inf)
    bC = np.zeros(A.shape, bool)
    for o in oC:
        v = _shift0(A, o)
        bC |= np.isnan(v)
        cen = np.fmax(cen, v)
    sep = (aR - aL) * px
    ok = (~(bL | bR | bC) & (aL != oL[0]) & (aL != oL[-1]) & (aR != oR[0]) & (aR != oR[-1])
          & (sep >= SEP_RANGE[0]) & (sep <= SEP_RANGE[1]))
    depth = np.minimum(cen - vL, cen - vR)
    return np.where(ok, depth, 0).astype(np.float32), np.where(ok, sep, 0).astype(np.float32)


def detect_v2(img, px):
    t0 = time.time()
    img = img.astype(np.float32)
    H, W = img.shape
    Dm = int(np.ceil(np.hypot(H, W))) + 2
    i, j = np.meshgrid(np.arange(Dm) - Dm / 2, np.arange(Dm) - Dm / 2, indexing="ij")
    rr0, cc0 = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    score = np.zeros((H, W), np.float32)
    sepm = np.zeros((H, W), np.float32)
    dirm = np.full((H, W), -1, np.int8)
    sigmas = []
    L = max(1, int(round(STRIP_NM / px)))
    for k, a in enumerate(np.arange(N_DIR) * np.pi / N_DIR):
        ca, sa = np.cos(a), np.sin(a)
        # rotated frame: axis 0 = profile direction (ca, sa), axis 1 = along the line
        r = H / 2 + i * ca - j * sa
        c = W / 2 + i * sa + j * ca
        R = ndi.map_coordinates(img, [r, c], order=1, cval=0.0)
        V = ndi.map_coordinates(np.ones_like(img), [r, c], order=0, cval=0.0)
        A = ndi.uniform_filter1d(R, L, axis=1)
        Vf = ndi.uniform_filter1d(V, L, axis=1)
        A[Vf < 0.999] = np.nan                                  # strip leaves the image
        A = ndi.gaussian_filter1d(A, 1.0, axis=0)
        hp = A - ndi.gaussian_filter1d(A, SIG_SCALE_NM / px, axis=0)
        h = hp[np.isfinite(hp)]
        sig_k = 1.4826 * np.median(np.abs(h - np.median(h)))
        sigmas.append(sig_k)
        d, sp = _score_rotated(A, px)
        s = d / sig_k
        # back to the original frame: original (r0, c0) -> rotated (i, j)
        dr, dc = rr0 - H / 2, cc0 - W / 2
        ii = dr * ca + dc * sa + Dm / 2
        jj = -dr * sa + dc * ca + Dm / 2
        sb = ndi.map_coordinates(s, [ii, jj], order=0, cval=0)
        pb = ndi.map_coordinates(sp, [ii, jj], order=0, cval=0)
        u = sb > score
        score[u], sepm[u], dirm[u] = sb[u], pb[u], k
    m = int(np.ceil((HALF_NM + STRIP_NM / 2) / px))
    score[:m] = score[-m:] = 0
    score[:, :m] = score[:, -m:] = 0
    det = ndi.binary_closing(score >= THRESH, structure=disk(2))
    skel = skeletonize(det)
    lab, n = ndi.label(skel, structure=np.ones((3, 3)))
    sizes = ndi.sum(skel, lab, np.arange(1, n + 1)) * px
    keep_ids = np.flatnonzero(sizes >= MIN_LEN_NM) + 1
    skel_k = np.isin(lab, keep_ids)
    sep_s = ndi.maximum_filter(np.where(score >= THRESH, sepm, 0), size=5)
    band = np.zeros((H, W), bool)
    rad = np.clip(np.round(sep_s / 2 / px), 1, None).astype(int)
    for rv in np.unique(rad[skel_k]):
        band |= ndi.binary_dilation(skel_k & (rad == rv), structure=disk(int(rv)))
    return dict(score=score, sep=sepm, dir=dirm, det=det, skel=skel_k,
                lab=np.where(skel_k, lab, 0), band=band, sigma=float(np.median(sigmas)),
                n_cand=0, capped=time.time() - t0 > CAP_S, t_coarse=0.0,
                t_total=time.time() - t0,
                comp_len=dict(zip(keep_ids, sizes[keep_ids - 1])))
