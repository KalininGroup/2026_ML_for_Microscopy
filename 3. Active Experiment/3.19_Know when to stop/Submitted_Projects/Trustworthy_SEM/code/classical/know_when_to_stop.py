"""Microscopy Hackathon 3, challenge 3.19: "Know when to stop".

Estimate the eutectic-carbide area fraction from SEM views of a region,
attach a calibrated uncertainty, and decide whether to accept the
measurement, request another recorded view, or abstain/flag it unreliable.

Design (see README.md and the solution plan):
  * Classical per-view estimators (binary Otsu, fixed/fitted threshold, a
    two-component Gaussian-mixture soft-mask fraction, and -- v2 -- a
    per-image 3-class multi-Otsu whose darkest class is taken as
    carbide). No deep learning: 12 regions / 3 specimens cannot support
    it and evaluation is leave-one-specimen-out.
  * V2 primary estimator: 3-class multi-Otsu on the low-dwell SE view,
    darkest class = carbide, light Gaussian smoothing (sigma 0.7), no
    fitted parameters. Rationale (a modelling hypothesis, see README
    caveats): the specimens contain more than two phases, so a binary
    threshold must merge carbide with a neighbouring phase or split it;
    the middle class absorbs the intermediate phase. On the 12 real
    regions this gives 7.54 pp MAE vs 15.67 pp for binary Otsu on
    low-dwell BSE -- but it was found by exploring all 12 regions, so
    that number is exploratory (selection bias), not a clean held-out
    estimate. The BSE binary-Otsu starter control is retained.
  * Uncertainty features computed from the image alone (threshold
    sensitivity, ambiguous-pixel mass, mode separation, noise,
    multi-Otsu sensitivity / middle-class mass), plus inter-view
    disagreement once several views are seen. On real data these rank
    error only weakly (Spearman ~0.24 for SE/BSE multi-Otsu
    disagreement, ~0 for sensitivity; class separation as defined
    here ~0.43 on the 12 regions, reported but not used for
    acceptance, to avoid further selection on the same data).
  * Leave-one-specimen-out calibration mapping an uncertainty score to
    expected absolute fraction error. The v2 policy calibrates the
    SE/BSE multi-Otsu disagreement on training specimens only; an
    additional fixed disagreement gate (<= 0.10) is reported as an
    EXPLORATORY frontier point because that threshold was chosen after
    seeing all 12 regions.
  * Sequential stopping policies replayed over recorded views, paying
    the starter's dwell-based proxy cost: dwell_us * crop_pixel_count.
    V1 starts from low-dwell BSE and may buy further views; v2 starts
    from low-dwell BSE, requests the cheap low-dwell SE view, estimates
    from SE multi-Otsu, then accepts or flags (high-dwell views did not
    improve the point estimate on real data, so v2 does not buy them).
  * Baselines: training-mean fraction, always-low, always-high
    (low + high charged), always-all-4, SE v2 accept-all, and
    equal-budget random upgrades (budget matched to the v1 policy).

Only numpy / scipy / PIL are required. Otsu and the 1-D GMM are
implemented here so scikit-image / scikit-learn are not needed.

Data adapters:
  * ``load_processed(root)``  -- official starter layout:
        root/index.json
        root/images/<roi>__<view>.npy     view in {bse_low, bse_high,
        root/labels/<roi>.npy              se_low, se_high}
  * ``load_manifest(csv)``    -- explicit CSV adapter (specimen, region,
        detector, dwell, image[, mask, dwell_s, cost]).
  * ``discover_dataset(root)``-- heuristic folder walk for other layouts.
  * ``make_synthetic_dataset()`` -- clearly-labelled synthetic demo data
        with the same shape (3 specimens x 4 regions x 4 views).

Real-data fetching: ``fetch_selected_members`` retrieves only the
selected members of the Zenodo archive via HTTP Range requests and
``prepare_raw`` converts them to the starter's processed layout
(central crop, binary magenta-carbide mask). Dataset: Bachmann et al.,
Zenodo 21931379, CC BY 4.0.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

VIEWS = ("bse_low", "bse_high", "se_low", "se_high")
START_VIEW = "bse_low"          # starter: initial observation
PRIMARY_VIEW_V2 = "se_low"      # v2: cheap SE view carrying the estimate
DEFAULT_TOLERANCE = 0.05        # starter: 5 percentage points
MULTIOTSU_SIGMA = 0.7           # v2 smoothing (MAE 8.76/7.54/7.60 pp at
                                # sigma 0/0.7/1.5 on real data: insensitive)
# EXPLORATORY: chosen after exploring all 12 real regions. Not fitted
# leave-one-specimen-out; never quote gate results as held-out evidence.
EXPLORATORY_GATE = 0.10
IMAGE_SUFFIXES = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".npy"}


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------

@dataclass
class View:
    """One recorded observation of a region."""
    name: str                    # e.g. "bse_low"
    detector: str                # "BSE" / "SE"
    dwell: str                   # "low" / "high"
    dwell_s: float               # numeric dwell, seconds
    image: np.ndarray | None = None
    path: Path | None = None

    def load(self) -> np.ndarray:
        if self.image is None:
            if self.path is None:
                raise ValueError(f"view {self.name} has no image or path")
            self.image = load_image(self.path)
        return self.image

    def cost(self, n_pixels: int) -> float:
        """Starter proxy cost: dwell microseconds x crop pixel count.

        Returned in units of us*Mpixel (i.e. divided by 1e6) so numbers
        stay readable; multiply by 1e6 for the starter's raw units.
        """
        return self.dwell_s * 1e6 * n_pixels / 1e6


@dataclass
class Region:
    specimen: str
    region_id: str
    views: dict[str, View] = field(default_factory=dict)
    mask: np.ndarray | None = None
    true_fraction: float | None = None

    @property
    def n_pixels(self) -> int:
        for v in self.views.values():
            return int(np.prod(v.load().shape[:2]))
        if self.mask is not None:
            return int(np.prod(self.mask.shape[:2]))
        raise ValueError(f"region {self.region_id} has no views or mask")

    def truth(self) -> float | None:
        if self.true_fraction is not None:
            return self.true_fraction
        if self.mask is not None:
            return float(np.asarray(self.mask).astype(bool).mean())
        return None


def view_name(detector: str, dwell: str) -> str:
    return f"{detector.lower()}_{dwell.lower()}"


def parse_detector_dwell(text: str) -> tuple[str | None, str | None]:
    """Parse detector (SE/BSE) and dwell category (low/high) from text."""
    t = text.lower()
    detector = None
    if re.search(r"(?<![a-z])bse(?![a-z])|backscatter", t):
        detector = "BSE"
    elif re.search(r"(?<![a-z])se(?![a-z])|secondary", t):
        detector = "SE"
    dwell = None
    if re.search(r"(?<![a-z])high(?![a-z])", t):
        dwell = "high"
    elif re.search(r"(?<![a-z])low(?![a-z])", t):
        dwell = "low"
    return detector, dwell


DEFAULT_DWELL_S = {"low": 0.4e-6, "high": 10e-6}  # fallback only; prefer metadata


def load_image(path: str | Path) -> np.ndarray:
    """Load a grayscale image as a float array (png/tif/jpg/npy)."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("L"))


# --------------------------------------------------------------------------
# Dataset adapters
# --------------------------------------------------------------------------

def load_processed(root: str | Path) -> list[Region]:
    """Load the official starter processed layout (index.json + npy)."""
    root = Path(root)
    doc = json.loads((root / "index.json").read_text())
    regions = []
    for entry in doc["regions"]:
        roi, specimen = entry["roi"], entry["specimen"]
        views = {}
        for name, meta in entry["views"].items():
            detector, dwell = parse_detector_dwell(name.replace("_", " "))
            views[name] = View(
                name=name, detector=detector or "?", dwell=dwell or "?",
                dwell_s=float(meta["dwell_s"]),
                path=root / "images" / f"{roi}__{name}.npy",
            )
        label_path = root / "labels" / f"{roi}.npy"
        mask = np.load(label_path, allow_pickle=False).astype(bool) \
            if label_path.exists() else None
        regions.append(Region(specimen=specimen, region_id=roi,
                              views=views, mask=mask))
    return regions


def load_manifest(csv_path: str | Path) -> list[Region]:
    """Explicit CSV adapter.

    Required columns: specimen, region, detector, dwell, image.
    Optional: mask, dwell_s. Paths are relative to the CSV file.
    """
    csv_path = Path(csv_path)
    base = csv_path.parent
    regions: dict[tuple[str, str], Region] = {}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (row["specimen"], row["region"])
            region = regions.setdefault(
                key, Region(specimen=key[0], region_id=key[1]))
            detector, dwell = row["detector"].upper(), row["dwell"].lower()
            dwell_s = float(row["dwell_s"]) if row.get("dwell_s") \
                else DEFAULT_DWELL_S[dwell]
            name = view_name(detector, dwell)
            region.views[name] = View(
                name=name, detector=detector, dwell=dwell, dwell_s=dwell_s,
                path=base / row["image"])
            if row.get("mask") and region.mask is None:
                region.mask = load_image(base / row["mask"]) > 0
    return list(regions.values())


def discover_dataset(root: str | Path) -> list[Region]:
    """Heuristic folder walk for non-starter layouts.

    Recognises specimen/region from path components like
    ``specimen_X/region_Y/...`` or falls back to the first two directory
    levels; detector/dwell are parsed from filenames. Files with
    "mask" or "label" in the name are treated as masks.
    """
    root = Path(root)
    regions: dict[tuple[str, str], Region] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        rel = path.relative_to(root)
        parts = [p.lower() for p in rel.parts]
        specimen = region_id = None
        for part in rel.parts:
            m = re.match(r"(?:specimen|sample)[_-]?(.+)", part, re.I)
            if m and specimen is None:
                specimen = m.group(1)
            m = re.match(r"(?:region|roi)[_-]?(.+)", part, re.I)
            if m and region_id is None:
                region_id = m.group(1)
        dirs = rel.parts[:-1]
        if specimen is None and dirs:
            specimen = dirs[0]
        if region_id is None and len(dirs) > 1:
            region_id = dirs[1]
        if specimen is None or region_id is None:
            continue
        key = (str(specimen), str(region_id))
        region = regions.setdefault(
            key, Region(specimen=key[0], region_id=key[1]))
        if "mask" in parts[-1] or "label" in parts[-1]:
            if region.mask is None:
                region.mask = load_image(path) > 0
            continue
        detector, dwell = parse_detector_dwell(path.name)
        if detector is None or dwell is None:
            continue
        name = view_name(detector, dwell)
        region.views[name] = View(
            name=name, detector=detector, dwell=dwell,
            dwell_s=DEFAULT_DWELL_S[dwell], path=path)
    return [r for r in regions.values() if r.views]


# --------------------------------------------------------------------------
# Per-view estimators
# --------------------------------------------------------------------------

def normalize(image: np.ndarray) -> np.ndarray:
    """Per-image 1st/99th percentile normalisation to [0, 1] (starter)."""
    a = np.asarray(image, dtype=float)
    lo, hi = np.percentile(a, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def _histogram(a: np.ndarray, bins: int = 256):
    counts, edges = np.histogram(a, bins=bins, range=(0.0, 1.0))
    centers = 0.5 * (edges[1:] + edges[:-1])
    return counts.astype(float), centers


def otsu_threshold(a: np.ndarray) -> float:
    """Otsu threshold of a normalised image (own implementation)."""
    counts, centers = _histogram(a)
    p = counts / max(counts.sum(), 1.0)
    w = np.cumsum(p)
    mu = np.cumsum(p * centers)
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return float(centers[int(np.argmax(between))])


def threshold_fraction(a: np.ndarray, threshold: float, bright: bool) -> float:
    frac_bright = float((a > threshold).mean())
    return frac_bright if bright else 1.0 - frac_bright


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Scale an image to 8-bit grey levels for multi-Otsu.

    8-bit-range images pass through unchanged (this reproduces the v2
    exploration exactly); [0, 1] floats are scaled by 255; wider ranges
    (e.g. 16-bit) go through the starter percentile normalisation.
    """
    x = np.asarray(image, dtype=float)
    if x.size and float(x.max()) <= 1.5:
        x = x * 255.0
    elif x.size and float(x.max()) > 255.0:
        x = normalize(x) * 255.0
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def multiotsu_thresholds(image_u8: np.ndarray) -> tuple[int, int]:
    """3-class Otsu thresholds (t1, t2): classes <=t1, (t1, t2], >t2.

    Maximises between-class variance over the 256-bin histogram.
    Unsupervised per image: no fitted parameters.
    """
    hist = np.bincount(image_u8.ravel(), minlength=256).astype(float)
    p = hist / max(hist.sum(), 1.0)
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_total = mu[-1]
    best_var, best_t1, best_t2 = -1.0, 0, 1
    for t1 in range(5, 245):
        w0, m0 = omega[t1], mu[t1]
        if w0 <= 0:
            continue
        w1 = omega[t1 + 1:] - w0
        m1 = mu[t1 + 1:] - m0
        w2 = 1.0 - omega[t1 + 1:]
        m2 = mu_total - mu[t1 + 1:]
        var = (
            w0 * (m0 / w0 - mu_total) ** 2
            + w1 * (m1 / np.maximum(w1, 1e-12) - mu_total) ** 2
            + w2 * (m2 / np.maximum(w2, 1e-12) - mu_total) ** 2
        )
        var[(w1 <= 0) | (w2 <= 0)] = -1.0
        j = int(np.argmax(var))
        if var[j] > best_var:
            best_var, best_t1, best_t2 = float(var[j]), t1, t1 + 1 + j
    return best_t1, best_t2


def multiotsu_dark_estimate(image: np.ndarray,
                            smooth_sigma: float = MULTIOTSU_SIGMA) -> dict:
    """V2 estimator: darkest-class fraction from 3-class Otsu.

    The darkest class is taken as eutectic carbide -- a fixed modelling
    assumption (see module docstring / README caveats), NOT a polarity
    fitted per fold. Returns the fraction plus uncertainty features:
    threshold sensitivity (+/-10 grey levels), middle-class mass, and
    dark/middle class-mean separation in pooled-sigma units.
    """
    x = _to_uint8(image).astype(float)
    if smooth_sigma:
        x = ndimage.gaussian_filter(x, smooth_sigma)
    x_u8 = np.clip(np.round(x), 0, 255).astype(np.uint8)
    t1, t2 = multiotsu_thresholds(x_u8)
    hist = np.bincount(x_u8.ravel(), minlength=256).astype(float)
    p = hist / max(hist.sum(), 1.0)
    levels = np.arange(256, dtype=float)

    def class_stats(lo: int, hi: int) -> tuple[float, float, float]:
        w = p[lo:hi + 1]
        mass = float(w.sum())
        if mass <= 0:
            return mass, float(lo), 1.0
        mean = float((w * levels[lo:hi + 1]).sum() / mass)
        var = float((w * (levels[lo:hi + 1] - mean) ** 2).sum() / mass)
        return mass, mean, math.sqrt(max(var, 1.0))

    dark_mass, dark_mu, dark_sd = class_stats(0, t1)
    mid_mass, mid_mu, mid_sd = class_stats(t1 + 1, t2)
    separation = (mid_mu - dark_mu) / math.sqrt(
        0.5 * (dark_sd ** 2 + mid_sd ** 2))
    return {
        "fraction": float(dark_mass),
        "t1": t1, "t2": t2,
        "middle_fraction": float(mid_mass),
        "sensitivity": float(
            abs((x_u8 <= t1 + 10).mean()
                - (x_u8 <= max(t1 - 10, 0)).mean()) / 2.0),
        "separation": float(separation),
    }


def gmm2(a: np.ndarray, iters: int = 200) -> dict:
    """Two-component 1-D Gaussian mixture on intensities (histogram EM).

    Returns component weights/means/sigmas (sorted by mean) and the
    posterior-weighted soft fraction of the bright component, plus the
    ambiguous-pixel mass (posterior in [0.3, 0.7]).
    """
    counts, centers = _histogram(a)
    w = counts / max(counts.sum(), 1.0)
    # Initialise from intensity quartiles.
    cdf = np.cumsum(w)
    q = lambda p: float(centers[np.searchsorted(cdf, p)])
    mu = np.array([q(0.25), q(0.75)])
    if mu[1] - mu[0] < 1e-3:
        mu = np.array([max(mu[0] - 0.05, 0.0), min(mu[1] + 0.05, 1.0)])
    var = np.array([0.01, 0.01])
    pi = np.array([0.5, 0.5])
    x = centers
    for _ in range(iters):
        # E-step (histogram-weighted)
        pdf = np.stack([
            pi[k] * np.exp(-0.5 * (x - mu[k]) ** 2 / var[k])
            / math.sqrt(2 * math.pi * var[k]) for k in range(2)])
        resp = pdf / np.maximum(pdf.sum(axis=0, keepdims=True), 1e-300)
        nk = (resp * w).sum(axis=1)
        pi_new = nk / max(nk.sum(), 1e-12)
        mu_new = (resp * w * x).sum(axis=1) / np.maximum(nk, 1e-12)
        var_new = (resp * w * (x - mu_new[:, None]) ** 2).sum(axis=1) \
            / np.maximum(nk, 1e-12)
        var_new = np.maximum(var_new, 1e-5)
        if np.max(np.abs(mu_new - mu)) < 1e-7:
            mu, var, pi = mu_new, var_new, pi_new
            break
        mu, var, pi = mu_new, var_new, pi_new
    order = np.argsort(mu)
    mu, var, pi = mu[order], var[order], pi[order]
    pdf = np.stack([
        pi[k] * np.exp(-0.5 * (x - mu[k]) ** 2 / var[k])
        / math.sqrt(2 * math.pi * var[k]) for k in range(2)])
    resp = pdf / np.maximum(pdf.sum(axis=0, keepdims=True), 1e-300)
    soft_bright = float((resp[1] * w).sum())
    ambiguous = float(w[(resp[1] >= 0.3) & (resp[1] <= 0.7)].sum())
    separation = float(abs(mu[1] - mu[0])
                       / math.sqrt(0.5 * (var[0] + var[1])))
    return {"mu": mu, "sigma": np.sqrt(var), "pi": pi,
            "soft_bright": soft_bright, "ambiguous": ambiguous,
            "separation": separation}


@dataclass
class ViewEstimate:
    view: str
    fraction: float                 # v1 primary estimate (binary Otsu);
                                    # v2 uses fractions["multiotsu_dark"]
    fractions: dict[str, float]     # all estimators
    features: dict[str, float]      # uncertainty features
    score: float                    # combined uncertainty score


def estimate_view(image: np.ndarray, view: str, bright: bool = True,
                  fixed_threshold: float = 0.5,
                  fitted_threshold: float | None = None) -> ViewEstimate:
    """Estimate carbide fraction + uncertainty features for one view.

    ``bright`` says whether carbide is the brighter phase for the binary
    estimators; it must be fitted on training specimens only (see
    ``fit_polarity``). The v2 ``multiotsu_dark`` estimator ignores
    ``bright``: darkest class = carbide is its fixed assumption, and it
    operates on raw grey levels (not the percentile normalisation), as
    in the original v2 exploration.
    """
    a = normalize(image)
    t_otsu = otsu_threshold(a)
    g = gmm2(a)
    multi = multiotsu_dark_estimate(image)
    fractions = {
        "otsu": threshold_fraction(a, t_otsu, bright),
        "fixed": threshold_fraction(a, fixed_threshold, bright),
        "gmm_soft": g["soft_bright"] if bright else 1.0 - g["soft_bright"],
        "multiotsu_dark": multi["fraction"],
    }
    if fitted_threshold is not None:
        fractions["fitted"] = threshold_fraction(a, fitted_threshold, bright)

    # Uncertainty features (image-only; no labels involved).
    delta = 0.04
    sensitivity = abs(
        threshold_fraction(a, t_otsu + delta, bright)
        - threshold_fraction(a, t_otsu - delta, bright)) / 2.0
    # Noise: robust scale of high-frequency residual.
    sub = a[::2, ::2]  # noise feature does not need full resolution
    residual = sub - ndimage.gaussian_filter(sub, 1.0)
    noise = float(1.4826 * np.median(np.abs(residual - np.median(residual))))
    features = {
        "threshold_sensitivity": float(sensitivity),
        "ambiguous_mass": float(g["ambiguous"]),
        "mode_separation": float(g["separation"]),
        "noise": noise,
        "contrast": float(a.std()),
        "otsu_threshold": float(t_otsu),
        # V2 multi-Otsu uncertainty features (image-only).
        "multiotsu_sensitivity": float(multi["sensitivity"]),
        "multiotsu_middle_fraction": float(multi["middle_fraction"]),
        "multiotsu_separation": float(multi["separation"]),
        "multiotsu_t1": multi["t1"] / 255.0,
        "multiotsu_t2": multi["t2"] / 255.0,
    }
    # Combined score: expected-error-like magnitude. Sensitivity and
    # ambiguity are in fraction units; poor mode separation inflates it.
    sep_penalty = 1.0 + max(0.0, 1.5 - g["separation"]) * 0.5
    score = float(math.hypot(sensitivity, 0.5 * g["ambiguous"]) * sep_penalty)
    return ViewEstimate(view=view, fraction=fractions["otsu"],
                        fractions=fractions, features=features, score=score)


def fit_polarity(regions: list[Region], view: str = START_VIEW) -> bool:
    """Choose bright/dark carbide polarity on training regions only."""
    errs = {True: [], False: []}
    for r in regions:
        truth = r.truth()
        if truth is None or view not in r.views:
            continue
        a = normalize(r.views[view].load())
        t = otsu_threshold(a)
        for bright in (True, False):
            errs[bright].append(abs(threshold_fraction(a, t, bright) - truth))
    if not errs[True]:
        return True
    return bool(np.mean(errs[True]) <= np.mean(errs[False]))


def fit_polarities(regions: list[Region]) -> dict[str, bool]:
    """Per-view carbide polarity fitted on training regions (starter)."""
    return {v: fit_polarity(regions, v) for v in VIEWS}


_FITTED_CACHE: dict[tuple, float] = {}


def fit_fitted_threshold(regions: list[Region], view: str,
                         bright: bool) -> float:
    """Starter-style fitted threshold: grid search maximising mean IoU
    over training regions for one view."""
    cache_key = (tuple(sorted(r.region_id for r in regions)), view, bright)
    if cache_key in _FITTED_CACHE:
        return _FITTED_CACHE[cache_key]
    pairs = [(normalize(r.views[view].load())[::4, ::4],
              np.asarray(r.mask, dtype=bool)[::4, ::4])  # stride: IoU grid search
             for r in regions if view in r.views and r.mask is not None]
    if not pairs:
        return 0.5
    best_t, best_iou = 0.5, -1.0
    for t in np.linspace(0.1, 0.9, 17):
        ious = []
        for a, mask in pairs:
            pred = (a > t) == bright
            union = np.count_nonzero(pred | mask)
            ious.append(np.count_nonzero(pred & mask) / union if union else 1.0)
        if float(np.mean(ious)) > best_iou:
            best_iou, best_t = float(np.mean(ious)), float(t)
    _FITTED_CACHE[cache_key] = best_t
    return best_t


def combine_estimates(estimates: list[ViewEstimate]) -> tuple[float, float, float]:
    """Combine per-view estimates -> (fraction, score, disagreement).

    Inverse-uncertainty weighting; disagreement (spread across views)
    inflates the combined score.
    """
    if len(estimates) == 1:
        e = estimates[0]
        return e.fraction, e.score, 0.0
    fracs = np.array([e.fraction for e in estimates])
    weights = 1.0 / (np.array([e.score for e in estimates]) ** 2 + 1e-4)
    weights = weights / weights.sum()
    fraction = float((weights * fracs).sum())
    disagreement = float(fracs.max() - fracs.min())
    base = float(np.sqrt((weights ** 2
                          * np.array([e.score for e in estimates]) ** 2).sum()))
    score = float(math.hypot(base, 0.5 * disagreement))
    return fraction, score, disagreement


# --------------------------------------------------------------------------
# Calibration: uncertainty score -> expected absolute error
# --------------------------------------------------------------------------

class Calibrator:
    """Monotone binned mapping from uncertainty score to expected |error|.

    Few parameters by design (<=4 bins, isotonic-style cumulative max).
    Fit on training specimens only.
    """

    def __init__(self):
        self.edges: np.ndarray | None = None
        self.values: np.ndarray | None = None
        self.fallback = 0.05

    def fit(self, scores, abs_errors) -> "Calibrator":
        scores = np.asarray(scores, dtype=float)
        abs_errors = np.asarray(abs_errors, dtype=float)
        if len(scores) == 0:
            return self
        self.fallback = float(np.mean(abs_errors))
        n_bins = min(4, max(1, len(scores) // 4))
        order = np.argsort(scores)
        bins = np.array_split(order, n_bins)
        edges, values = [], []
        for b in bins:
            if len(b) == 0:
                continue
            edges.append(float(scores[b].max()))
            values.append(float(np.mean(abs_errors[b])))
        values = list(np.maximum.accumulate(values))  # enforce monotone
        self.edges, self.values = np.array(edges), np.array(values)
        return self

    def predict(self, score: float) -> float:
        if self.edges is None:
            return self.fallback
        idx = int(np.searchsorted(self.edges, score, side="left"))
        idx = min(idx, len(self.values) - 1)
        return float(self.values[idx])


_ESTIMATE_CACHE: dict[tuple, ViewEstimate] = {}


def _region_estimates(region: Region, bright,
                      fitted: dict[str, float] | None = None
                      ) -> dict[str, ViewEstimate]:
    """Per-view estimates, cached (images are static; folds/sweeps reuse)."""
    out = {}
    for name, v in region.views.items():
        ft = (fitted or {}).get(name)
        b = bright.get(name, True) if isinstance(bright, dict) else bright
        key = (region.specimen, region.region_id, name, b, ft)
        if key not in _ESTIMATE_CACHE:
            _ESTIMATE_CACHE[key] = estimate_view(
                v.load(), name, bright=b, fitted_threshold=ft)
        out[name] = _ESTIMATE_CACHE[key]
    return out


def _calibration_states(regions: list[Region], bright: bool,
                        fitted: dict[str, float] | None = None):
    """(score, abs_error) for single views and canonical prefixes."""
    scores, errors = [], []
    order = [START_VIEW, "bse_high", "se_low", "se_high"]
    for r in regions:
        truth = r.truth()
        if truth is None:
            continue
        ests = _region_estimates(r, bright, fitted)
        for name, e in ests.items():
            scores.append(e.score)
            errors.append(abs(e.fraction - truth))
        seen: list[ViewEstimate] = []
        for name in order:
            if name not in ests:
                continue
            seen.append(ests[name])
            if len(seen) > 1:
                frac, score, _ = combine_estimates(seen)
                scores.append(score)
                errors.append(abs(frac - truth))
    return scores, errors


# --------------------------------------------------------------------------
# Stopping policy + acquisition replay
# --------------------------------------------------------------------------

def _next_view(region: Region, seen: list[str]) -> str | None:
    """Pick the next view by expected benefit per unit cost.

    Heuristic benefit: detector switch adds composition contrast (1.0),
    dwell upgrade cuts noise (0.7), both together (1.2); divided by
    sqrt(cost) so the very expensive high-dwell views must earn it.
    """
    remaining = [n for n in region.views if n not in seen]
    if not remaining:
        return None
    seen_detectors = {region.views[n].detector for n in seen}
    seen_dwells = {region.views[n].dwell for n in seen}
    n_pixels = region.n_pixels
    best, best_value = None, -1.0
    for name in remaining:
        v = region.views[name]
        benefit = 0.2
        if v.detector not in seen_detectors:
            benefit += 0.8
        if v.dwell == "high" and "high" not in seen_dwells:
            benefit += 0.5
        value = benefit / math.sqrt(max(v.cost(n_pixels), 1e-9))
        if value > best_value:
            best, best_value = name, value
    return best


def replay_policy(region: Region, bright: bool, calibrator: Calibrator,
                  tolerance: float = DEFAULT_TOLERANCE,
                  fitted: dict[str, float] | None = None,
                  estimates: dict[str, ViewEstimate] | None = None) -> dict:
    """Sequential accept / request / flag policy over recorded views.

    Starts from low-dwell BSE. Returns the final decision record plus a
    per-step decision trace. Labels are used only to score the trace,
    never to make decisions.
    """
    ests = estimates or _region_estimates(region, bright, fitted)
    start = START_VIEW if START_VIEW in region.views else \
        min(region.views, key=lambda n: region.views[n].cost(region.n_pixels))
    seen: list[str] = []
    trace: list[dict] = []
    cost = 0.0
    decision = "flag"
    fraction = score = expected = disagreement = float("nan")
    while True:
        nxt = start if not seen else _next_view(region, seen)
        if nxt is None:
            break
        seen.append(nxt)
        cost += region.views[nxt].cost(region.n_pixels)
        fraction, score, disagreement = combine_estimates(
            [ests[n] for n in seen])
        expected = calibrator.predict(score)
        remaining = [n for n in region.views if n not in seen]
        if expected <= tolerance:
            decision = "accept"
        elif (len(seen) >= 2 and expected > 2.5 * tolerance
              and disagreement > tolerance):
            # Early abstain: views strongly disagree and calibrated error
            # is far above tolerance; buying high-dwell views is unlikely
            # to rescue the measurement, so stop spending.
            decision = "flag"
        elif remaining:
            decision = "request"
        else:
            decision = "flag"
        truth = region.truth()
        trace.append({
            "specimen": region.specimen, "region": region.region_id,
            "step": len(seen), "views_seen": "+".join(seen),
            "estimate": round(fraction, 4), "uncertainty_score": round(score, 4),
            "expected_error": round(expected, 4),
            "disagreement": round(disagreement, 4),
            "decision": decision,
            "next_view": (_next_view(region, seen) or "") if decision == "request" else "",
            "cumulative_cost": round(cost, 4),
            "true_fraction": None if truth is None else round(truth, 4),
            "true_error": None if truth is None else round(abs(fraction - truth), 4),
        })
        if decision != "request":
            break
    return {"specimen": region.specimen, "region": region.region_id,
            "estimate": fraction, "accepted": decision == "accept",
            "decision": decision, "views_seen": seen, "cost": cost,
            "true_fraction": region.truth(), "trace": trace}


def _v2_disagreement(ests: dict[str, ViewEstimate]) -> float:
    """|SE-low - BSE-low| multi-Otsu disagreement (v2 uncertainty score)."""
    return abs(ests[PRIMARY_VIEW_V2].fractions["multiotsu_dark"]
               - ests[START_VIEW].fractions["multiotsu_dark"])


def _v2_calibration_states(regions: list[Region], bright,
                           fitted: dict[str, float] | None = None):
    """(disagreement, |SE multi-Otsu error|) on training regions only.

    Used to fit the v2 calibrator leave-one-specimen-out: the mapping
    from SE/BSE disagreement to expected absolute error of the SE-low
    multi-Otsu estimate. Held-out regions never enter this fit.
    """
    scores, errors = [], []
    for r in regions:
        truth = r.truth()
        if truth is None or PRIMARY_VIEW_V2 not in r.views \
                or START_VIEW not in r.views:
            continue
        ests = _region_estimates(r, bright, fitted)
        scores.append(_v2_disagreement(ests))
        errors.append(abs(
            ests[PRIMARY_VIEW_V2].fractions["multiotsu_dark"] - truth))
    return scores, errors


def replay_policy_v2(region: Region, calibrator: Calibrator | None = None,
                     tolerance: float = DEFAULT_TOLERANCE,
                     gate: float | None = None,
                     estimates: dict[str, ViewEstimate] | None = None,
                     bright=True,
                     fitted: dict[str, float] | None = None) -> dict:
    """V2 stopping policy: BSE-low (starter start) -> request SE-low ->
    estimate from SE 3-class multi-Otsu (darkest class) -> accept/flag.

    Acceptance, two modes:
      * calibrated (default): accept if the leave-one-specimen-out
        calibrator's expected |error| for this region's SE/BSE
        disagreement is <= tolerance. The calibrator must be fitted on
        training specimens only (see ``_v2_calibration_states``).
      * gate (``gate`` given): accept if disagreement <= gate. The
        headline gate (EXPLORATORY_GATE = 0.10) was chosen after seeing
        all 12 real regions, so gate results are EXPLORATORY, not
        held-out evidence.

    The policy deliberately does not buy high-dwell views: on real data
    SE-high multi-Otsu was worse (9.21 pp) than SE-low (7.54 pp) and
    averaging views did not help, while high dwell costs ~25x a low
    view. Flagging instead of spending is the "know when to stop"
    decision. Labels are used only to score the trace.
    """
    ests = estimates or _region_estimates(region, bright, fitted)
    truth = region.truth()
    trace: list[dict] = []
    cost = 0.0

    # Step 1: starter initial view. No v2 estimate yet (needs SE), so
    # the only decision is to request the cheap SE-low view.
    cost += region.views[START_VIEW].cost(region.n_pixels)
    bse_est = ests[START_VIEW].fractions["multiotsu_dark"]
    trace.append({
        "specimen": region.specimen, "region": region.region_id,
        "step": 1, "views_seen": START_VIEW,
        "estimate": round(bse_est, 4),
        "estimator": "bse_low multiotsu_dark (pre-SE)",
        "uncertainty_score": None, "expected_error": None,
        "disagreement": None, "decision": "request",
        "next_view": PRIMARY_VIEW_V2, "gate_threshold": gate,
        "cumulative_cost": round(cost, 4),
        "true_fraction": None if truth is None else round(truth, 4),
        "true_error": None if truth is None else round(abs(bse_est - truth), 4),
    })

    # Step 2: SE-low acquired; v2 estimate + disagreement; accept/flag.
    cost += region.views[PRIMARY_VIEW_V2].cost(region.n_pixels)
    fraction = ests[PRIMARY_VIEW_V2].fractions["multiotsu_dark"]
    disagreement = _v2_disagreement(ests)
    if gate is not None:
        expected = None
        decision = "accept" if disagreement <= gate else "flag"
        estimator = "se_low multiotsu_dark (exploratory gate)"
    else:
        expected = calibrator.predict(disagreement) \
            if calibrator is not None else float("nan")
        decision = "accept" if expected <= tolerance else "flag"
        estimator = "se_low multiotsu_dark (LOSO-calibrated)"
    trace.append({
        "specimen": region.specimen, "region": region.region_id,
        "step": 2, "views_seen": f"{START_VIEW}+{PRIMARY_VIEW_V2}",
        "estimate": round(fraction, 4), "estimator": estimator,
        "uncertainty_score": round(disagreement, 4),
        "expected_error": None if expected is None else round(expected, 4),
        "disagreement": round(disagreement, 4), "decision": decision,
        "next_view": "", "gate_threshold": gate,
        "cumulative_cost": round(cost, 4),
        "true_fraction": None if truth is None else round(truth, 4),
        "true_error": None if truth is None else round(abs(fraction - truth), 4),
    })
    return {"specimen": region.specimen, "region": region.region_id,
            "estimate": fraction, "accepted": decision == "accept",
            "decision": decision,
            "views_seen": [START_VIEW, PRIMARY_VIEW_V2], "cost": cost,
            "true_fraction": truth, "trace": trace}


def v2_region_rows(regions: list[Region]) -> list[dict]:
    """Per-region v2 diagnostic rows (all regions; exploratory view).

    SE/BSE multi-Otsu estimates, disagreement, sensitivity and costs.
    This is a diagnostic table over whatever regions are passed in --
    if that is all 12 real regions, summaries of it carry the
    selection-bias caveat (the estimator was found on these regions).
    """
    rows = []
    for r in regions:
        ests = _region_estimates(r, True, None)
        truth = r.truth()
        se = ests[PRIMARY_VIEW_V2]
        row = {
            "specimen": r.specimen, "region": r.region_id,
            "true_fraction": truth,
            "se_low_multiotsu": se.fractions["multiotsu_dark"],
            "bse_low_multiotsu": ests[START_VIEW].fractions["multiotsu_dark"],
            "se_high_multiotsu": ests["se_high"].fractions["multiotsu_dark"]
            if "se_high" in ests else None,
            "bse_high_multiotsu": ests["bse_high"].fractions["multiotsu_dark"]
            if "bse_high" in ests else None,
            "disagreement": _v2_disagreement(ests),
            "se_sensitivity": se.features["multiotsu_sensitivity"],
            "se_middle_fraction": se.features["multiotsu_middle_fraction"],
            "se_separation": se.features["multiotsu_separation"],
            "cost_two_low_views": (
                r.views[START_VIEW].cost(r.n_pixels)
                + r.views[PRIMARY_VIEW_V2].cost(r.n_pixels)),
        }
        row["se_error_pp"] = None if truth is None else \
            100 * abs(row["se_low_multiotsu"] - truth)
        rows.append(row)
    return rows


def gate_frontier(regions: list[Region],
                  gates=(0.03, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20,
                         0.25, 1.0),
                  tolerance: float = DEFAULT_TOLERANCE) -> list[dict]:
    """EXPLORATORY disagreement-gate frontier over the given regions.

    Accept iff |SE-BSE| multi-Otsu disagreement <= gate (both cheap
    low-dwell views always paid for). Computed over all passed regions
    with no held-out split: on the real 12 this is the frontier the
    0.10 gate was read from, so it is exploratory, not held-out
    evidence. Reports pooled metrics (as in the v2 exploration note)
    and specimen-macro metrics (starter protocol).
    """
    rows = v2_region_rows(regions)
    out = []
    for gate in gates:
        results = [{
            "specimen": row["specimen"], "region": row["region"],
            "estimate": row["se_low_multiotsu"],
            "accepted": row["disagreement"] <= gate,
            "decision": "accept" if row["disagreement"] <= gate else "flag",
            "views_seen": [START_VIEW, PRIMARY_VIEW_V2],
            "cost": row["cost_two_low_views"],
            "true_fraction": row["true_fraction"], "trace": [],
        } for row in rows]
        macro = summarise(results, tolerance)
        accepted = [r for r in results if r["accepted"]
                    and r["true_fraction"] is not None]
        errors = [abs(r["estimate"] - r["true_fraction"]) for r in accepted]
        out.append({
            "gate": gate,
            "n_accepted": len(accepted), "n_regions": len(results),
            "coverage_pooled": len(accepted) / len(results) if results
            else float("nan"),
            "mae_pp_pooled": 100 * float(np.mean(errors)) if errors
            else float("nan"),
            "wrong_stop_pooled": float(np.mean(
                [e > tolerance for e in errors])) if errors else float("nan"),
            "coverage_macro": macro["coverage"],
            "mae_pp_macro": macro["mae_pp"],
            "wrong_stop_macro": macro["wrong_stop_rate"],
            "mean_cost": macro["mean_cost"],
        })
    return out


def _fixed_result(region: Region, views: list[str], estimate: float) -> dict:
    cost = sum(region.views[n].cost(region.n_pixels) for n in views)
    return {"specimen": region.specimen, "region": region.region_id,
            "estimate": estimate, "accepted": True, "decision": "accept",
            "views_seen": views, "cost": cost,
            "true_fraction": region.truth(), "trace": []}


def strategy_results(train: list[Region], test: list[Region], bright: bool,
                     calibrator: Calibrator, tolerance: float,
                     fitted: dict[str, float] | None = None,
                     random_seeds=range(20),
                     calibrator_v2: Calibrator | None = None
                     ) -> dict[str, list[dict]]:
    """Run policies + baselines on held-out regions of one fold.

    Strategies: v1 baselines (training_mean / always_low = BSE binary
    Otsu starter control / always_high / always_all4), policy_v1
    (calibrated binary-Otsu policy), se_v2_accept_all (SE multi-Otsu,
    accept everything after the two cheap views), policy_v2_calibrated
    (LOSO-calibrated disagreement acceptance; calibrator_v2 fitted on
    training specimens only), gate_0.10_exploratory (fixed disagreement
    gate chosen on all 12 real regions -- EXPLORATORY, not held-out),
    and equal-budget random upgrades (budget matched to policy_v1).
    """
    train_truths = [r.truth() for r in train if r.truth() is not None]
    train_mean = float(np.mean(train_truths)) if train_truths else 0.0
    gate_name = f"gate_{EXPLORATORY_GATE:.2f}_exploratory"
    out: dict[str, list[dict]] = {
        "training_mean": [], "always_low": [], "always_high": [],
        "always_all4": [], "policy_v1": [], "se_v2_accept_all": [],
        "policy_v2_calibrated": [], gate_name: [],
    }
    per_region_ests = {}
    for r in test:
        ests = _region_estimates(r, bright, fitted)
        per_region_ests[r.region_id] = ests
        out["training_mean"].append(_fixed_result(r, [], train_mean))
        low = ests[START_VIEW]
        out["always_low"].append(_fixed_result(r, [START_VIEW], low.fraction))
        high_views = [START_VIEW, "bse_high"]
        frac, _, _ = combine_estimates([ests[n] for n in high_views])
        out["always_high"].append(_fixed_result(r, high_views, frac))
        all_views = [n for n in VIEWS if n in ests]
        frac, _, _ = combine_estimates([ests[n] for n in all_views])
        out["always_all4"].append(_fixed_result(r, all_views, frac))
        out["policy_v1"].append(replay_policy(
            r, bright, calibrator, tolerance, fitted, estimates=ests))
        two_low = [START_VIEW, PRIMARY_VIEW_V2]
        out["se_v2_accept_all"].append(_fixed_result(
            r, two_low, ests[PRIMARY_VIEW_V2].fractions["multiotsu_dark"]))
        out["policy_v2_calibrated"].append(replay_policy_v2(
            r, calibrator=calibrator_v2, tolerance=tolerance,
            estimates=ests))
        out[gate_name].append(replay_policy_v2(
            r, tolerance=tolerance, gate=EXPLORATORY_GATE, estimates=ests))

    # Equal-budget random upgrades: random subset upgraded to high-dwell
    # BSE with total extra cost no greater than the v1 policy's extra
    # cost (kept as in v1 for comparability; the v2 policy's extra
    # budget is only the cheap SE view, which cannot buy a high-dwell
    # upgrade at all).
    start_cost = {r.region_id: r.views[START_VIEW].cost(r.n_pixels)
                  for r in test}
    extra_budget = sum(res["cost"] - start_cost[res["region"]]
                       for res in out["policy_v1"])
    random_results: list[dict] = []
    for seed in random_seeds:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(test)).tolist()
        chosen, spent = set(), 0.0
        for i in order:
            r = test[i]
            upgrade_cost = r.views["bse_high"].cost(r.n_pixels)
            if spent + upgrade_cost <= extra_budget + 1e-9:
                chosen.add(i)
                spent += upgrade_cost
        for i, r in enumerate(test):
            ests = per_region_ests[r.region_id]
            if i in chosen:
                views = [START_VIEW, "bse_high"]
                frac, _, _ = combine_estimates([ests[n] for n in views])
            else:
                views = [START_VIEW]
                frac = ests[START_VIEW].fraction
            random_results.append(_fixed_result(r, views, frac))
    out["random_upgrades"] = random_results
    return out


def summarise(results: list[dict], tolerance: float) -> dict:
    """Metrics for one strategy: MAE (pp, accepted), coverage,
    wrong-stop rate (accepted but error > tolerance), mean cost.

    Macro-averages across specimens, per the starter protocol.
    """
    specimens = sorted({r["specimen"] for r in results})
    per_spec = []
    for spec in specimens:
        rows = [r for r in results if r["specimen"] == spec]
        accepted = [r for r in rows if r["accepted"]
                    and r["true_fraction"] is not None]
        errors = [abs(r["estimate"] - r["true_fraction"]) for r in accepted]
        per_spec.append({
            "mae_pp": 100 * float(np.mean(errors)) if errors else float("nan"),
            "coverage": len(accepted) / len(rows) if rows else float("nan"),
            "wrong_stop_rate": (float(np.mean([e > tolerance for e in errors]))
                                if errors else float("nan")),
            "mean_cost": float(np.mean([r["cost"] for r in rows])),
            "n": len(rows), "n_accepted": len(accepted),
        })
    def macro(key):
        vals = [p[key] for p in per_spec if not math.isnan(p[key])]
        return float(np.mean(vals)) if vals else float("nan")
    unique = {(r["specimen"], r["region"]) for r in results}
    unique_accepted = {(r["specimen"], r["region"]) for r in results
                       if r["accepted"]}
    return {"mae_pp": macro("mae_pp"), "coverage": macro("coverage"),
            "wrong_stop_rate": macro("wrong_stop_rate"),
            "mean_cost": macro("mean_cost"),
            "n_regions": len(unique),
            "n_accepted": len(unique_accepted),
            "per_specimen": {s: p for s, p in zip(specimens, per_spec)}}


def evaluate_loso(regions: list[Region],
                  tolerance: float = DEFAULT_TOLERANCE) -> dict:
    """Leave-one-specimen-out evaluation of policy + baselines."""
    specimens = sorted({r.specimen for r in regions})
    pooled: dict[str, list[dict]] = {}
    traces: list[dict] = []
    fold_info = []
    for held in specimens:
        train = [r for r in regions if r.specimen != held]
        test = [r for r in regions if r.specimen == held]
        bright = fit_polarities(train)
        fitted = {v: fit_fitted_threshold(train, v, bright[v]) for v in VIEWS}
        scores, errors = _calibration_states(train, bright, fitted)
        calibrator = Calibrator().fit(scores, errors)
        # V2 calibrator: disagreement -> expected SE multi-Otsu error,
        # fitted on training specimens only (no held-out leakage). The
        # estimator choice itself (SE + 3-class + darkest) was made on
        # all 12 regions -- that selection bias is documented, and is
        # not removed by this LOSO calibration.
        v2_scores, v2_errors = _v2_calibration_states(train, bright, fitted)
        calibrator_v2 = Calibrator().fit(v2_scores, v2_errors)
        fold_info.append({"held_out": held, "bright_carbide_by_view": bright,
                          "fitted_thresholds": fitted,
                          "calibration_edges": (calibrator.edges.tolist()
                                                if calibrator.edges is not None else []),
                          "calibration_values": (calibrator.values.tolist()
                                                 if calibrator.values is not None else []),
                          "v2_calibration_edges": (calibrator_v2.edges.tolist()
                                                   if calibrator_v2.edges is not None else []),
                          "v2_calibration_values": (calibrator_v2.values.tolist()
                                                    if calibrator_v2.values is not None else []),
                          "v2_train_mae_pp": 100 * float(np.mean(v2_errors))
                          if v2_errors else float("nan")})
        results = strategy_results(train, test, bright, calibrator,
                                   tolerance, fitted,
                                   calibrator_v2=calibrator_v2)
        for name, rows in results.items():
            pooled.setdefault(name, []).extend(rows)
        for res in results["policy_v2_calibrated"]:
            traces.extend(res["trace"])
    summary = {name: summarise(rows, tolerance)
               for name, rows in pooled.items()}
    traces_v1 = [row for res in pooled.get("policy_v1", [])
                 for row in res["trace"]]
    return {"summary": summary, "traces": traces, "traces_v1": traces_v1,
            "folds": fold_info, "results": pooled, "tolerance": tolerance}


# --------------------------------------------------------------------------
# Synthetic demo data (NOT real measurements)
# --------------------------------------------------------------------------

def make_synthetic_dataset(seed: int = 0, size: int = 192) -> list[Region]:
    """Synthetic stand-in with the real data's shape.

    3 specimens x 4 regions x 4 views (SE/BSE x low/high dwell), known
    carbide fractions, detector/dwell-dependent contrast and noise.
    Specimens differ in contrast so cross-specimen transfer is tested.

    The synthetic contrast model mirrors the v2 hypothesis so the demo
    exercises the same pipeline mechanics: THREE phases (dark carbide,
    intermediate phase, bright matrix). In SE the darkest mode is well
    separated; in BSE carbide and the intermediate phase sit close
    together (specimen-dependent shift), so a binary threshold merges
    them and overestimates carbide, while 3-class multi-Otsu on SE can
    isolate the darkest class. This is a kinder, cleaner world than
    the real cross-specimen shift. Clearly synthetic: never present
    these numbers as real results.
    """
    rng = np.random.default_rng(seed)
    # specimen -> (base carbide fraction, contrast scale, BSE shift)
    specimen_params = {"SynthA": (0.30, 1.0, 0.00),
                       "SynthB": (0.42, 0.8, 0.05),
                       "SynthC": (0.24, 0.6, -0.04)}
    regions: list[Region] = []
    for specimen, (base_frac, contrast, bse_shift) in specimen_params.items():
        for i in range(4):
            target = float(np.clip(base_frac + rng.normal(0, 0.05), 0.08, 0.7))
            field = ndimage.gaussian_filter(
                rng.normal(size=(size, size)), sigma=size / 24)
            mask = field >= np.quantile(field, 1 - target)  # carbide
            # Intermediate phase: separate field, ~25% of the region,
            # not overlapping carbide.
            field2 = ndimage.gaussian_filter(
                rng.normal(size=(size, size)), sigma=size / 32)
            intermediate = (~mask) & (
                field2 >= np.quantile(field2[~mask], 0.62))
            views = {}
            for detector in ("BSE", "SE"):
                for dwell, dwell_s, noise in (("low", 0.4e-6, 0.045),
                                              ("high", 10e-6, 0.02)):
                    # Phase means (carbide dark, intermediate, matrix).
                    # SE separates carbide; BSE crowds carbide and the
                    # intermediate phase together.
                    if detector == "SE":
                        mus = np.array([0.20, 0.48, 0.72])
                    else:
                        mus = np.array([0.38, 0.46, 0.72]) + bse_shift
                    mus = 0.5 + (mus - 0.5) * contrast
                    mus = mus + rng.normal(0, 0.015, 3)  # etching variation
                    img = np.full((size, size), mus[2])
                    img[intermediate] = mus[1]
                    img[mask] = mus[0]
                    img = ndimage.gaussian_filter(img, 0.8)
                    img = img + rng.normal(0, noise, img.shape)
                    # Mild illumination gradient on some views.
                    if rng.random() < 0.4:
                        grad = np.linspace(-0.03, 0.03, size)[None, :]
                        img = img + grad
                    img8 = np.clip(img * 255, 0, 255).astype(np.uint8)
                    name = view_name(detector, dwell)
                    views[name] = View(name=name, detector=detector,
                                       dwell=dwell, dwell_s=dwell_s,
                                       image=img8)
            regions.append(Region(
                specimen=specimen, region_id=f"{specimen}_region{i + 1}",
                views=views, mask=mask))
    return regions


# --------------------------------------------------------------------------
# Real-data fetching (Zenodo subset via HTTP Range) and preparation
# --------------------------------------------------------------------------

ZENODO_URL = ("https://zenodo.org/api/records/21931379/files/"
              "HCCI%20Dataset%20.zip/content")
ARCHIVE_BYTES = 4_300_445_667


class _RangeReader(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests.

    Lets zipfile read the central directory and selected members of the
    4.3 GB archive without downloading it whole. Refuses to proceed if
    the server does not honour ranges.
    """

    def __init__(self, url: str):
        super().__init__()
        self.url, self.pos, self.size = url, 0, None
        self.bytes_received = 0
        self._cache_start, self._cache = 0, b""
        self._fetch(0, 0)

    def _fetch(self, start: int, end: int) -> bytes:
        # Zenodo intermittently returns 502/503/504 on range requests
        # (seen from Colab); retry those with backoff instead of failing
        # the whole download.
        import time
        last_exc = None
        for attempt in range(6):
            try:
                return self._fetch_once(start, end)
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504):
                    raise
                last_exc = exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last_exc = exc
            wait = min(60, 5 * 2 ** attempt)
            print(f"range fetch retry {attempt + 1}/6 in {wait}s "
                  f"({last_exc})", flush=True)
            time.sleep(wait)
        raise last_exc

    def _fetch_once(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(self.url, headers={
            "Range": f"bytes={start}-{end}",
            "Accept-Encoding": "identity",
            "User-Agent": "microscopy-3-19-know-when-to-stop/0.1",
        })
        with urllib.request.urlopen(req, timeout=120) as resp:
            if resp.status != 206:
                raise RuntimeError(
                    f"HTTP {resp.status}: server did not honour Range; "
                    "not downloading the full 4.3 GB archive")
            m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                             resp.headers.get("Content-Range", ""))
            if not m or (int(m[1]), int(m[2])) != (start, end):
                raise RuntimeError("Unexpected Content-Range header")
            if self.size is not None and self.size != int(m[3]):
                raise RuntimeError("Archive size changed during download")
            self.size = int(m[3])
            data = resp.read(end - start + 2)
            if len(data) != end - start + 1:
                raise IOError("Truncated range response")
            self.bytes_received += len(data)
            return data

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = offset if whence == 0 else \
            self.pos + offset if whence == 1 else self.size + offset
        if pos < 0:
            raise ValueError("negative seek")
        self.pos = pos
        return pos

    def read(self, size=-1):
        count = self.size - self.pos if size is None or size < 0 \
            else min(size, self.size - self.pos)
        if count <= 0:
            return b""
        parts = []
        while count:
            offset = self.pos - self._cache_start
            if not 0 <= offset < len(self._cache):
                self._cache_start = self.pos
                self._cache = self._fetch(
                    self.pos, min(self.size - 1, self.pos + max(count, 1 << 20) - 1))
                offset = 0
            part = self._cache[offset:offset + count]
            parts.append(part)
            self.pos += len(part)
            count -= len(part)
        return b"".join(parts)


def fetch_selected_members(selection_csv: str | Path, raw_dir: str | Path,
                           url: str = ZENODO_URL) -> dict:
    """Download only the 48 selected image/mask pairs (+ metadata files)
    from the Zenodo archive via HTTP Range. Returns transfer info."""
    raw_dir = Path(raw_dir)
    with Path(selection_csv).open(newline="") as f:
        rows = list(csv.DictReader(f))
    members = ["Classes.txt"]
    for row in rows:
        members += [f"Images/{row['file_id']}.png",
                    f"Masks/{row['file_id']}_Mask.png"]
    checksums = {}
    reader = _RangeReader(url)
    if reader.size != ARCHIVE_BYTES:
        raise RuntimeError(f"Unexpected archive size {reader.size}")
    with reader, zipfile.ZipFile(reader) as z:
        for i, member in enumerate(members, 1):
            info = z.getinfo(member)
            if info.file_size > 100 * 2 ** 20:
                raise ValueError(f"Unexpected oversized member {member}")
            target = raw_dir / member
            if target.exists() and target.stat().st_size == info.file_size:
                payload = target.read_bytes()  # resume: already fetched
                print(f"[{i}/{len(members)}] {member} (cached)", flush=True)
                checksums[member] = hashlib.sha256(payload).hexdigest()
                continue
            payload = z.read(info)  # zipfile validates CRC
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            checksums[member] = hashlib.sha256(payload).hexdigest()
            print(f"[{i}/{len(members)}] {member}", flush=True)
    (raw_dir / "checksums.json").write_text(json.dumps(checksums, indent=2))
    return {"members": len(members),
            "bytes_received": reader.bytes_received}


CARBIDE_RGB = (255, 0, 255)  # EutecticCarbides_all in Classes.txt


def prepare_raw(raw_dir: str | Path, selection_csv: str | Path,
                out_dir: str | Path, crop: int = 1024) -> Path:
    """Convert fetched raw members to the starter processed layout.

    Verifies the four masks of a region are identical and frames match,
    then applies the same central crop to every view and the label.
    """
    from PIL import Image
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    with Path(selection_csv).open(newline="") as f:
        rows = list(csv.DictReader(f))
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["roi"], []).append(row)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(exist_ok=True)
    index = []
    for roi, group in sorted(grouped.items()):
        images, reference = {}, None
        for row in group:
            fid = row["file_id"]
            with Image.open(raw_dir / f"Images/{fid}.png") as im:
                image = np.asarray(im.convert("RGB"))
            with Image.open(raw_dir / f"Masks/{fid}_Mask.png") as im:
                rgb = np.asarray(im.convert("RGB"))
            if image.shape != rgb.shape:
                raise ValueError(f"Image/mask shape mismatch for {fid}")
            if reference is not None and not np.array_equal(reference, rgb):
                raise ValueError(f"Masks differ across views in {roi}")
            reference = rgb
            images[row["view"]] = image[..., 0]
        h, w = reference.shape[:2]
        side_h, side_w = (h, w) if crop == 0 else (min(crop, h), min(crop, w))
        top, left = (h - side_h) // 2, (w - side_w) // 2
        sl = np.s_[top:top + side_h, left:left + side_w]
        mask = np.all(reference == CARBIDE_RGB, axis=-1)[sl]
        for view, image in images.items():
            np.save(out_dir / "images" / f"{roi}__{view}.npy", image[sl])
        np.save(out_dir / "labels" / f"{roi}.npy", mask)
        index.append({
            "roi": roi, "specimen": group[0]["specimen"],
            "crop_yxhw": [top, left, side_h, side_w],
            "original_hw": [h, w],
            "views": {r["view"]: {"file_id": int(r["file_id"]),
                                  "dwell_s": float(r["dwell_s"])}
                      for r in group},
        })
    (out_dir / "index.json").write_text(
        json.dumps({"synthetic": False, "regions": index}, indent=2) + "\n")
    return out_dir


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------

def write_outputs(evaluation: dict, regions: list[Region],
                  out_dir: str | Path, label: str) -> dict[str, Path]:
    """Write results table CSV, v2 decision trace CSV, exploratory gate
    frontier CSV, per-region v2 CSV, and cost-error / frontier plot PNG.

    Use a v2 label (e.g. ``real_v2``) so v1 outputs are not overwritten.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tol = evaluation["tolerance"]

    results_path = out_dir / f"results_{label}.csv"
    with results_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "mae_pp_accepted", "coverage",
                    "wrong_stop_rate", "mean_cost_us_mpx", "n_regions",
                    "n_accepted", "tolerance"])
        for name, s in evaluation["summary"].items():
            w.writerow([name, round(s["mae_pp"], 3), round(s["coverage"], 3),
                        round(s["wrong_stop_rate"], 3),
                        round(s["mean_cost"], 4), s["n_regions"],
                        s["n_accepted"], tol])

    trace_path = out_dir / f"decision_trace_{label}.csv"
    fields = ["specimen", "region", "step", "views_seen", "estimate",
              "estimator", "uncertainty_score", "expected_error",
              "disagreement", "decision", "next_view", "gate_threshold",
              "cumulative_cost", "true_fraction", "true_error"]
    with trace_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in evaluation["traces"]:
            w.writerow({k: row.get(k) for k in fields})

    # Exploratory gate frontier + per-region v2 table (all regions,
    # no held-out split -- labelled exploratory wherever reported).
    frontier = gate_frontier(regions, tolerance=tol)
    frontier_path = out_dir / f"gate_frontier_{label}.csv"
    with frontier_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(frontier[0].keys()))
        w.writeheader()
        for row in frontier:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in row.items()})
    per_region = v2_region_rows(regions)
    per_region_path = out_dir / f"per_region_v2_{label}.csv"
    with per_region_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_region[0].keys()))
        w.writeheader()
        for row in per_region:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in row.items()})

    # Left: cost-error trade-off (v2 calibrated policy tolerance sweep
    # + baseline points). Right: exploratory gate frontier,
    # coverage vs accepted MAE (pooled), gate annotated.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    sweep_tol = [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25]
    xs, ys = [], []
    for t in sweep_tol:
        ev = evaluate_loso(regions, tolerance=t)
        s = ev["summary"]["policy_v2_calibrated"]
        xs.append(s["mean_cost"])
        ys.append(s["mae_pp"])
    ax.plot(xs, ys, "o-", label="policy_v2_calibrated (tolerance sweep)")
    for name in ("training_mean", "always_low", "always_high",
                 "always_all4", "random_upgrades", "se_v2_accept_all",
                 f"gate_{EXPLORATORY_GATE:.2f}_exploratory"):
        if name not in evaluation["summary"]:
            continue
        s = evaluation["summary"][name]
        ax.scatter([s["mean_cost"]], [s["mae_pp"]], marker="s", label=name)
    ax.set_xlabel("Mean cumulative cost (dwell us x Mpixel, proxy)")
    ax.set_ylabel("Accepted-region fraction MAE (percentage points)")
    ax.set_title(f"3.19 cost-error trade-off ({label})")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    cov = [r["coverage_pooled"] for r in frontier]
    mae = [r["mae_pp_pooled"] for r in frontier]
    ax2.plot(cov, mae, "o-")
    for r in frontier:
        ax2.annotate(f"{r['gate']:.3g}", (r["coverage_pooled"],
                                          r["mae_pp_pooled"]),
                     fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax2.set_xlabel("Accepted coverage (pooled)")
    ax2.set_ylabel("Accepted-region MAE (pp, pooled)")
    ax2.set_title("Exploratory disagreement-gate frontier\n"
                  "(gate values annotated; not held-out)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    plot_path = out_dir / f"cost_error_{label}.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return {"results": results_path, "trace": trace_path,
            "gate_frontier": frontier_path, "per_region_v2": per_region_path,
            "plot": plot_path}


def print_summary(evaluation: dict, label: str) -> None:
    print(f"\n=== {label} (tolerance {evaluation['tolerance']:.2f}) ===")
    print("MAE/coverage/wrong-stop/cost are specimen-macro averages; "
          "gate_*_exploratory is not held-out evidence.")
    print(f"{'strategy':<24} {'MAE pp':>8} {'coverage':>9} "
          f"{'wrong-stop':>11} {'mean cost':>10}  accepted")
    for name, s in evaluation["summary"].items():
        print(f"{name:<24} {s['mae_pp']:8.2f} {s['coverage']:9.2f} "
              f"{s['wrong_stop_rate']:11.2f} {s['mean_cost']:10.3f}  "
              f"{s['n_accepted']}/{s['n_regions']}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=None,
                   help="starter processed-data directory (index.json layout); "
                        "omit for synthetic demo")
    p.add_argument("--manifest", type=Path, default=None,
                   help="CSV manifest adapter instead of --data")
    p.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--label", default=None)
    # parse_known_args: safe when pasted/run inside Colab/Jupyter, whose
    # kernel passes its own -f <kernel.json> argument via sys.argv.
    args, _unknown = p.parse_known_args(argv)

    if args.data:
        regions, label = load_processed(args.data), args.label or "real_v2"
    elif args.manifest:
        regions, label = load_manifest(args.manifest), args.label or "real_v2"
    else:
        regions = make_synthetic_dataset()
        label = args.label or "synthetic_demo_v2"
        print("SYNTHETIC DEMO DATA - not real measurements")
    print(f"{len(regions)} regions, "
          f"{len({r.specimen for r in regions})} specimens")
    evaluation = evaluate_loso(regions, tolerance=args.tolerance)
    print_summary(evaluation, label)
    print("\nExploratory disagreement-gate frontier (pooled, all regions; "
          "not held-out):")
    print(f"{'gate':>6} {'accepted':>9} {'coverage':>9} {'MAE pp':>8} "
          f"{'wrong-stop':>11} {'mean cost':>10}")
    for row in gate_frontier(regions, tolerance=args.tolerance):
        print(f"{row['gate']:6.3f} {row['n_accepted']:4d}/{row['n_regions']:<4d} "
              f"{row['coverage_pooled']:9.2f} {row['mae_pp_pooled']:8.2f} "
              f"{row['wrong_stop_pooled']:11.2f} {row['mean_cost']:10.3f}")
    paths = write_outputs(evaluation, regions, args.out, label)
    for kind, path in paths.items():
        print(f"{kind}: {path}")
    return 0


if __name__ == "__main__":
    # Not raise SystemExit(...): in Colab/Jupyter cells that surfaces as a
    # spurious "exception" even on success (exit code 0).
    main()
