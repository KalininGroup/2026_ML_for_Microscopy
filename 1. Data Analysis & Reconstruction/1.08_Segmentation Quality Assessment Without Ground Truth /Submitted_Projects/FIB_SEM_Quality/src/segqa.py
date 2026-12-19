"""segqa - no-reference quality assessment for 2D segmentation candidates.

One scalar Q per (image, candidate mask). Higher Q = better. No ground truth,
no reference mask, no cohort statistics enter Q.

Components, signs fixed a priori (see team log P-009):
  bge  boundary gradient evidence      (+)
  cnr  class contrast to noise         (+)
  rca  reverse-classification accuracy (+)  [self-learnability variant]
  shp  shape and topology plausibility (+)
Q = mean(bge, cnr, rca, shp), equal weights, each component in [0, 1].

Secondary, reported but never inside Q:
  cons mean Dice agreement with the other candidates of the same image.

The module is class-agnostic: any number of integer label values, any dtype,
2D only. Degenerate and corrupt inputs are flagged by name, not scored.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import sobel
from skimage.segmentation import find_boundaries
from sklearn.linear_model import LogisticRegression

# ---------------------------------------------------------------- validation

MIN_CLASS_PX = 50          # a class smaller than this is ignored by cnr/rca
SPECK_FRAC = 0.0005        # component area below this fraction of the image
MAX_CLASSES = 64           # more label values than this means a broken mask


class MaskRejected(Exception):
    """Raised when a candidate mask cannot be scored at all."""


def validate(image: np.ndarray, mask: np.ndarray) -> list[str]:
    """Return a list of named flags. Raises MaskRejected on fatal problems.

    Fatal: shape mismatch, non-2D, non-finite image, too many label values.
    Flag only: degenerate masks that are technically scoreable.
    """
    flags: list[str] = []
    if image.ndim != 2 or mask.ndim != 2:
        raise MaskRejected(f"not_2d image{image.shape} mask{mask.shape}")
    if image.shape != mask.shape:
        raise MaskRejected(f"shape_mismatch image{image.shape} mask{mask.shape}")
    if not np.all(np.isfinite(image)):
        raise MaskRejected("nonfinite_image")
    vals = np.unique(mask)
    if vals.size > MAX_CLASSES:
        raise MaskRejected(f"too_many_classes n={vals.size}")
    if vals.size == 1:
        flags.append("degenerate_single_class")
    if float(np.ptp(image)) == 0.0:
        flags.append("constant_image")
    # a mask whose components outnumber a sane segmentation is noise
    ncomp = 0
    for v in vals:
        ncomp += int(ndi.label(mask == v)[1])
    if ncomp > 0.002 * mask.size and ncomp > 200:
        flags.append("noise_mask")
    return flags


# ------------------------------------------------------------------ features

def _norm_image(image: np.ndarray) -> np.ndarray:
    """Robust per-image scaling to roughly [0, 1]. No cohort statistics."""
    x = image.astype(np.float64, copy=True)
    lo, hi = np.percentile(x, [1.0, 99.0])
    if hi <= lo:
        lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _ecdf_rank(a: np.ndarray) -> np.ndarray:
    """Map an array to its own empirical CDF value in [0, 1]."""
    flat = a.ravel()
    order = np.argsort(flat, kind="stable")
    ranks = np.empty(flat.size, dtype=np.float64)
    ranks[order] = np.arange(flat.size, dtype=np.float64)
    return (ranks / max(flat.size - 1, 1)).reshape(a.shape)


def feat_bge(img: np.ndarray, mask: np.ndarray) -> float:
    """Boundary gradient evidence.

    Mean self-ECDF of gradient magnitude over label boundaries. 0.5 means the
    boundaries sit on gradients no stronger than a random pixel; 1.0 means
    every boundary pixel is on the strongest gradients in the image.
    Rescaled so chance (0.5) maps to 0.
    """
    grad = sobel(ndi.gaussian_filter(img, 1.0))
    gr = _ecdf_rank(grad)
    bnd = find_boundaries(mask, mode="inner")
    if bnd.sum() < 10:
        return 0.0
    raw = float(gr[bnd].mean())
    return float(np.clip((raw - 0.5) * 2.0, 0.0, 1.0))


def feat_cnr(img: np.ndarray, mask: np.ndarray) -> float:
    """Class contrast to noise: eta squared of intensity explained by label."""
    vals, counts = np.unique(mask, return_counts=True)
    keep = vals[counts >= MIN_CLASS_PX]
    if keep.size < 2:
        return 0.0
    sel = np.isin(mask, keep)
    x = img[sel]
    g = mask[sel]
    total = float(((x - x.mean()) ** 2).sum())
    if total <= 0:
        return 0.0
    between = 0.0
    for v in keep:
        xi = x[g == v]
        between += xi.size * (xi.mean() - x.mean()) ** 2
    return float(np.clip(between / total, 0.0, 1.0))


def _pixel_features(img: np.ndarray) -> np.ndarray:
    """Appearance features only. No pixel coordinates: a coordinate feature
    would let the classifier memorise an arbitrary shape and would destroy the
    image-evidence meaning of the reverse-classification score."""
    g1 = ndi.gaussian_filter(img, 1.0)
    g2 = ndi.gaussian_filter(img, 2.0)
    g4 = ndi.gaussian_filter(img, 4.0)
    grad = sobel(g1)
    m3 = ndi.uniform_filter(img, 3)
    s3 = np.sqrt(np.maximum(ndi.uniform_filter(img * img, 3) - m3 * m3, 0))
    m9 = ndi.uniform_filter(img, 9)
    s9 = np.sqrt(np.maximum(ndi.uniform_filter(img * img, 9) - m9 * m9, 0))
    return np.stack([img, g1, g2, g4, grad, s3, s9], axis=-1)


def _macro_dice(true: np.ndarray, pred: np.ndarray, classes: np.ndarray) -> float:
    ds = []
    for c in classes:
        t = true == c
        p = pred == c
        denom = t.sum() + p.sum()
        if denom == 0:
            continue
        ds.append(2.0 * np.logical_and(t, p).sum() / denom)
    return float(np.mean(ds)) if ds else 0.0


def feat_rca(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
             n_px: int = 16000, tiles: int = 4):
    """Reverse-classification accuracy, self-learnability variant.

    Train a cheap pixel classifier on the candidate mask as if it were truth,
    with spatially disjoint tile folds, and measure how well it reproduces the
    mask on held-out tiles. A mask that image appearance cannot explain is not
    learnable and scores low. Returns (score, per-pixel disagreement map).

    This is inspired by reverse classification accuracy (Valindria et al.,
    IEEE Trans. Med. Imaging 36 (2017) 1597), which trains on the candidate
    segmentation and tests against a labelled reference atlas. No atlas is
    available here, so the test set is held-out tiles of the same image.
    """
    h, w = img.shape
    vals, counts = np.unique(mask, return_counts=True)
    keep = vals[counts >= MIN_CLASS_PX]
    dis = np.zeros((h, w), dtype=np.float32)
    if keep.size < 2:
        return 0.0, dis

    feats = _pixel_features(img)
    ty = np.minimum((np.arange(h) * tiles) // h, tiles - 1)
    tx = np.minimum((np.arange(w) * tiles) // w, tiles - 1)
    tile_id = (ty[:, None] * tiles + tx[None, :])
    parity = (tile_id // tiles + tile_id % tiles) % 2   # checkerboard of tiles

    sel = np.isin(mask, keep)
    idx = np.flatnonzero(sel.ravel())
    if idx.size > n_px:
        idx = rng.choice(idx, size=n_px, replace=False)
    X = feats.reshape(-1, feats.shape[-1])[idx]
    y = mask.ravel()[idx]
    p = parity.ravel()[idx]

    scores = []
    for fold in (0, 1):
        tr = p != fold
        te = ~tr
        if tr.sum() < 100 or te.sum() < 100:
            continue
        if np.unique(y[tr]).size < 2:
            continue
        clf = LogisticRegression(max_iter=200, C=1.0)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        scores.append(_macro_dice(y[te], pred, keep))
    if not scores:
        return 0.0, dis

    # full-image disagreement map from a classifier trained on fold 0 tiles
    clf = LogisticRegression(max_iter=200, C=1.0)
    tr = p != 0
    if np.unique(y[tr]).size >= 2:
        clf.fit(X[tr], y[tr])
        full = clf.predict(feats.reshape(-1, feats.shape[-1])).reshape(h, w)
        dis = (full != mask).astype(np.float32)
    return float(np.clip(np.mean(scores), 0.0, 1.0)), dis


def feat_shp(mask: np.ndarray) -> float:
    """Shape and topology plausibility, from absolute priors only.

    Three bounded terms, averaged:
      1 - speck pixel fraction      (fragmentation)
      mean isoperimetric quotient   (boundary raggedness)
      component-count plausibility  (1 / (1 + log1p(excess components)))
    """
    vals = np.unique(mask)
    area_min = SPECK_FRAC * mask.size
    speck_px = 0
    n_comp = 0
    quots = []
    for v in vals:
        m = mask == v
        lab, n = ndi.label(m)
        n_comp += n
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel())[1:]
        speck_px += int(sizes[sizes < area_min].sum())
        area = float(m.sum())
        per = float(find_boundaries(m, mode="inner").sum())
        if per > 0 and area > MIN_CLASS_PX:
            quots.append(min(4.0 * np.pi * area / (per ** 2), 1.0))
    frag = 1.0 - speck_px / float(mask.size)
    smooth = float(np.mean(quots)) if quots else 0.0
    excess = max(n_comp - vals.size, 0)
    topo = 1.0 / (1.0 + np.log1p(excess))
    return float(np.clip((frag + smooth + topo) / 3.0, 0.0, 1.0))


# --------------------------------------------------------------- public API

COMPONENTS = ("bge", "cnr", "rca", "shp")


def score_candidate(image: np.ndarray, mask: np.ndarray, seed: int = 0,
                    want_map: bool = False) -> dict:
    """Score one candidate mask against one image. No reference is used."""
    flags = validate(image, mask)
    img = _norm_image(image)
    m = mask.astype(np.int32)
    rng = np.random.default_rng(seed)
    rca, dis = feat_rca(img, m, rng)
    out = {
        "bge": feat_bge(img, m),
        "cnr": feat_cnr(img, m),
        "rca": rca,
        "shp": feat_shp(m),
        "flags": ";".join(flags),
    }
    out["Q"] = float(np.mean([out[c] for c in COMPONENTS]))
    if flags:
        out["Q"] = float("nan")          # flagged candidates are not ranked
    if want_map:
        out["suspicion"] = suspicion_map(img, m, dis)
    return out


def suspicion_map(img: np.ndarray, mask: np.ndarray, dis: np.ndarray,
                  tile: int = 32) -> np.ndarray:
    """Per-tile suspicion in [0, 1]: where is this segmentation least supported
    by the image? Combines local reverse-classification disagreement with local
    boundary gradient evidence."""
    h, w = mask.shape
    grad = _ecdf_rank(sobel(ndi.gaussian_filter(img, 1.0)))
    bnd = find_boundaries(mask, mode="inner")
    th, tw = max(h // tile, 1), max(w // tile, 1)
    out = np.zeros((th, tw), dtype=np.float32)
    for i in range(th):
        for j in range(tw):
            sl = (slice(i * tile, (i + 1) * tile), slice(j * tile, (j + 1) * tile))
            d = float(dis[sl].mean()) if dis.size else 0.0
            b = bnd[sl]
            if b.sum() >= 5:
                e = float(grad[sl][b].mean())
                out[i, j] = np.clip(0.5 * d + 0.5 * (1.0 - e), 0.0, 1.0)
            else:
                # no predicted boundary in this tile: boundary evidence says
                # nothing, so the tile is judged on classifier disagreement
                out[i, j] = np.clip(d, 0.0, 1.0)
    return np.kron(out, np.ones((tile, tile), dtype=np.float32))[:h, :w]


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Macro Dice between two integer masks over their shared label values."""
    classes = np.union1d(np.unique(a), np.unique(b))
    return _macro_dice(a, b, classes)


def consensus(masks: list[np.ndarray]) -> list[float]:
    """Secondary metric: mean Dice of each mask to the others. Never in Q."""
    n = len(masks)
    out = []
    for i in range(n):
        ds = [dice(masks[i], masks[j]) for j in range(n) if j != i]
        out.append(float(np.mean(ds)) if ds else float("nan"))
    return out
