"""Image-only physics, texture, and cross-detector features for SEM segmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import (
    gaussian_filter,
    gaussian_gradient_magnitude,
    gaussian_laplace,
    grey_closing,
    grey_opening,
    laplace,
    zoom,
)
from scipy.stats import rankdata
from skimage.morphology import disk

from .core import normalize

_DISK_5 = disk(5)
_DISK_14 = disk(14)

FEATURE_NAMES: tuple[str, ...] = (
    "i_s1",
    "i_s4",
    "i_s10",
    "i_s24",
    "q_s4",
    "q_s10",
    "dog_1_10",
    "dog_4_24",
    "dog_4_48",
    "q_diff_4_24",
    "tex_log_s2",
    "tex_log_s5",
    "tex_log_s12",
    "tex_q_s2",
    "tex_q_s5",
    "tex_q_s12",
    "tex_band_ratio",
    "grad_s1",
    "grad_s4",
    "grad_mean_s6",
    "grad_mean_s16",
    "grad_q_s6",
    "close_5",
    "open_5",
    "black_tophat_5",
    "white_tophat_5",
    "close_14",
    "open_14",
    "morph_grad_5",
    "log_s2",
    "log_s6",
    "log_s14",
)

_FEAT_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}

CROSS_FEATURE_NAMES: tuple[str, ...] = (
    "cross_q4_diff",
    "cross_q10_diff",
    "cross_tex5_diff",
    "cross_grad6_diff",
    "cross_q4_agree",
)


def estimate_shot_noise(img_norm: np.ndarray) -> float:
    """Estimate additive high-frequency noise std using 2D Laplacian MAD."""
    arr = np.asarray(img_norm, dtype=np.float64)
    lap = laplace(arr, mode="reflect")
    mad = float(np.median(np.abs(lap)))
    return mad / (0.6745 * np.sqrt(20.0))


def _quantile_map(arr: np.ndarray) -> np.ndarray:
    """Map values to empirical CDF ranks in [0, 1] using only this image."""
    ranks = rankdata(arr.ravel(), method="average") / float(arr.size)
    return ranks.reshape(arr.shape)


def _downsample_mean(img: np.ndarray, factor: int) -> np.ndarray:
    """Downsample 2D array by block averaging when divisible, else bilinear zoom."""
    if factor <= 1:
        return img.astype(np.float64, copy=False)
    h, w = img.shape
    if h % factor == 0 and w % factor == 0:
        return img.reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))
    return zoom(img, 1.0 / factor, order=1)


def extract_view_features(
    image: np.ndarray, downsample: int = 2
) -> tuple[np.ndarray, list[str], dict[str, float]]:
    """Extract illumination- and dwell-robust physics/texture features from one view.

    Uses strictly the pixels of ``image`` (no labels, no other views, no dataset stats).
    """
    if downsample < 1:
        raise ValueError("downsample must be >= 1")
    img_norm = normalize(image)
    noise_full = estimate_shot_noise(img_norm)

    img_ds = _downsample_mean(img_norm, downsample)
    noise_ds = estimate_shot_noise(img_ds)
    noise_var = noise_ds**2

    # 1. Multi-scale smoothed intensity and empirical CDF quantiles
    i_s1 = gaussian_filter(img_ds, 1.5, mode="reflect")
    i_s4 = gaussian_filter(img_ds, 4.0, mode="reflect")
    i_s10 = gaussian_filter(img_ds, 10.0, mode="reflect")
    i_s24 = gaussian_filter(img_ds, 24.0, mode="reflect")
    i_s48 = gaussian_filter(img_ds, 48.0, mode="reflect")
    q_s4 = _quantile_map(i_s4)
    q_s10 = _quantile_map(i_s10)
    q_s24 = _quantile_map(i_s24)

    # 2. Local relative intensity (DoG and quantile difference)
    dog_1_10 = i_s1 - i_s10
    dog_4_24 = i_s4 - i_s24
    dog_4_48 = i_s4 - i_s48
    q_diff_4_24 = q_s4 - q_s24

    # 3. Noise-corrected multi-scale local variance / roughness
    sq = img_ds * img_ds
    var_s2 = np.maximum(gaussian_filter(sq, 2.0, mode="reflect") - gaussian_filter(img_ds, 2.0, mode="reflect") ** 2 - noise_var, 0.0)
    var_s5 = np.maximum(gaussian_filter(sq, 5.0, mode="reflect") - gaussian_filter(img_ds, 5.0, mode="reflect") ** 2 - noise_var, 0.0)
    var_s12 = np.maximum(gaussian_filter(sq, 12.0, mode="reflect") - gaussian_filter(img_ds, 12.0, mode="reflect") ** 2 - noise_var, 0.0)

    tex_log_s2 = np.log1p(1000.0 * var_s2)
    tex_log_s5 = np.log1p(1000.0 * var_s5)
    tex_log_s12 = np.log1p(1000.0 * var_s12)
    tex_q_s2 = _quantile_map(tex_log_s2)
    tex_q_s5 = _quantile_map(tex_log_s5)
    tex_q_s12 = _quantile_map(tex_log_s12)

    r_mid = (i_s1 - i_s4) ** 2
    tex_band_ratio = np.log1p(1000.0 * gaussian_filter(r_mid, 5.0, mode="reflect")) - np.log1p(
        1000.0 * gaussian_filter(r_mid, 18.0, mode="reflect")
    )

    # 4. Gradient magnitude and local roughness density
    grad_s1 = gaussian_gradient_magnitude(img_ds, 1.5, mode="reflect")
    grad_s4 = gaussian_gradient_magnitude(img_ds, 4.0, mode="reflect")
    grad_mean_s6 = gaussian_filter(grad_s1, 6.0, mode="reflect")
    grad_mean_s16 = gaussian_filter(grad_s1, 16.0, mode="reflect")
    grad_q_s6 = _quantile_map(grad_mean_s6)

    # 5. Morphological opening/closing for trenches, halos, and inclusions
    close_5 = grey_closing(i_s1, footprint=_DISK_5)
    open_5 = grey_opening(i_s1, footprint=_DISK_5)
    black_tophat_5 = close_5 - i_s1
    white_tophat_5 = i_s1 - open_5
    close_14 = grey_closing(i_s1, footprint=_DISK_14)
    open_14 = grey_opening(i_s1, footprint=_DISK_14)
    morph_grad_5 = close_5 - open_5

    # 6. Scale-normalized Laplacian
    log_s2 = gaussian_laplace(img_ds, 2.0, mode="reflect") * 4.0
    log_s6 = gaussian_laplace(img_ds, 6.0, mode="reflect") * 36.0
    log_s14 = gaussian_laplace(img_ds, 14.0, mode="reflect") * 196.0

    stack = np.stack(
        [
            i_s1,
            i_s4,
            i_s10,
            i_s24,
            q_s4,
            q_s10,
            dog_1_10,
            dog_4_24,
            dog_4_48,
            q_diff_4_24,
            tex_log_s2,
            tex_log_s5,
            tex_log_s12,
            tex_q_s2,
            tex_q_s5,
            tex_q_s12,
            tex_band_ratio,
            grad_s1,
            grad_s4,
            grad_mean_s6,
            grad_mean_s16,
            grad_q_s6,
            close_5,
            open_5,
            black_tophat_5,
            white_tophat_5,
            close_14,
            open_14,
            morph_grad_5,
            log_s2,
            log_s6,
            log_s14,
        ],
        axis=-1,
    ).astype(np.float32)

    meta = {
        "noise_sigma_full": float(noise_full),
        "noise_sigma_ds": float(noise_ds),
        "img_std": float(img_norm.std()),
        "mean_tex_log_s5": float(tex_log_s5.mean()),
    }
    return stack, list(FEATURE_NAMES), meta


def combine_view_features(
    view_feats: dict[str, np.ndarray], views: tuple[str, ...]
) -> tuple[np.ndarray, list[str]]:
    """Combine requested views and append cross-detector interactions if BSE & SE coexist."""
    if not views:
        raise ValueError("views must be non-empty")
    parts = []
    names = []
    for v in views:
        if v not in view_feats:
            raise KeyError(f"Missing precomputed features for view '{v}'")
        parts.append(view_feats[v])
        names.extend(f"{v}__{f}" for f in FEATURE_NAMES)

    bse_ref = next((v for v in ("bse_high", "bse_low") if v in views), None)
    se_ref = next((v for v in ("se_high", "se_low") if v in views), None)
    if bse_ref is not None and se_ref is not None:
        bse = view_feats[bse_ref]
        se = view_feats[se_ref]
        q4_b = bse[..., _FEAT_IDX["q_s4"]]
        q4_s = se[..., _FEAT_IDX["q_s4"]]
        q10_b = bse[..., _FEAT_IDX["q_s10"]]
        q10_s = se[..., _FEAT_IDX["q_s10"]]
        tex5_b = bse[..., _FEAT_IDX["tex_q_s5"]]
        tex5_s = se[..., _FEAT_IDX["tex_q_s5"]]
        grad6_b = bse[..., _FEAT_IDX["grad_q_s6"]]
        grad6_s = se[..., _FEAT_IDX["grad_q_s6"]]
        cross = np.stack(
            [
                q4_b - q4_s,
                q10_b - q10_s,
                tex5_b - tex5_s,
                grad6_b - grad6_s,
                (q4_b - 0.5) * (q4_s - 0.5),
            ],
            axis=-1,
        ).astype(np.float32)
        parts.append(cross)
        names.extend(CROSS_FEATURE_NAMES)

    combined = np.concatenate(parts, axis=-1).astype(np.float32, copy=False)
    return combined, names


def load_or_extract_dataset_features(
    dataset,
    cache_path: Path | str | None = None,
    downsample: int = 2,
) -> dict[str, dict[str, np.ndarray]]:
    """Load cached image-only features or extract them per (roi, view) atomically."""
    views = ("bse_low", "bse_high", "se_low", "se_high")
    expected_keys = {f"{r['roi']}__{v}" for r in dataset.regions for v in views}
    cache_file = Path(cache_path) if cache_path is not None else None

    if cache_file is not None and cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as archive:
            if expected_keys <= set(archive.files):
                out: dict[str, dict[str, np.ndarray]] = {}
                valid = True
                for r in dataset.regions:
                    roi = r["roi"]
                    h, w = r["crop_yxhw"][-2:]
                    expected_hw = (
                        (h // downsample, w // downsample)
                        if h % downsample == 0 and w % downsample == 0
                        else None
                    )
                    out[roi] = {}
                    for v in views:
                        arr = archive[f"{roi}__{v}"].astype(np.float32, copy=False)
                        if arr.shape[-1] != len(FEATURE_NAMES) or (
                            expected_hw is not None and arr.shape[:2] != expected_hw
                        ):
                            valid = False
                            break
                        out[roi][v] = arr
                    if not valid:
                        break
                if valid:
                    return out

    out = {}
    flat: dict[str, np.ndarray] = {}
    for r in dataset.regions:
        roi = r["roi"]
        out[roi] = {}
        for v in views:
            feats, _, _ = extract_view_features(
                dataset.image(roi, v), downsample=downsample
            )
            out[roi][v] = feats
            flat[f"{roi}__{v}"] = feats

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_file.with_name(f".{cache_file.stem}.tmp.npz")
        np.savez(tmp_path, **flat)
        tmp_path.replace(cache_file)

    return out
