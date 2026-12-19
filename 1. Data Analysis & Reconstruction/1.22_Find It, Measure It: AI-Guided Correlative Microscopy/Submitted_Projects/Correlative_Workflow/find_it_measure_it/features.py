"""Features: pits, scratches, material regions, Dice between masks, and catalog."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.filters import sato
from skimage.measure import label, perimeter_crofton, regionprops

from find_it_measure_it.core import Channel, Evidence, format_number

if TYPE_CHECKING:  # the pipeline imports this module to build STAGES; importing the pipeline here would create a cycle
    from find_it_measure_it.pipeline import Context

SIGMA_UM = 0.25  # Gaussian filter before thresholding
Z_LIMIT = 4.0  # robust standard deviations (median and 1.4826 × MAD), as for anomalies
MIN_AREA_UM2 = 0.3
# And never fewer than 20 grid pixels, the minimum area of anomalies.
# 0.3 µm² would be 1.5 pixels for EDS of brass at 0.44 µm/px, turning pairs of misclassified pixels into regions.
MIN_AREA_PX = 20
MIN_CIRCULARITY = 0.8  # domain with circularity ≥ 0.8 is reported as "disk"
SIGMAS_UM = (0.05, 0.1, 0.2)


@dataclass
class Feature:
    kind: str  # "pit", "scratch", "region", "domain", "disk", "filament"
    channel: str
    class_name: str | None
    mask: np.ndarray  # bool, on the channel grid
    center_um: tuple[float, float]  # (y, x)
    area_um2: float
    orientation_deg: float | None  # major axis, 0 to 180, from the image x-axis, rotating upward
    elongation: float  # major axis ÷ minor axis
    circularity: float  # 4πA ÷ P²


def robust_std(v: np.ndarray) -> float:
    """1.4826 × the median absolute deviation: the standard deviation of a Gaussian, without the tails' weight."""
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def robust_z(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(a − median) ÷ `robust_std`, with statistics only inside the mask; NaN outside it."""
    v = a[mask]
    return np.where(mask, (a - np.median(v)) / robust_std(v), np.nan)


def _filled(channel: Channel) -> np.ndarray:
    """The data with the median of the mask outside it, so the outside NaN does not spread through the filter."""
    return np.where(channel.mask, channel.data, np.median(channel.data[channel.mask]))


def _min_area(min_area_um2: float, px_um: tuple[float, float]) -> float:
    """The minimum area in µm², never below MIN_AREA_PX grid pixels."""
    return max(min_area_um2, MIN_AREA_PX * px_um[0] * px_um[1])


def _features(m: np.ndarray, channel: Channel, kind: str, class_name: str | None, accept) -> list[Feature]:
    """The connected components of m that pass `accept(area in µm², length in µm, width in µm)`.

    Length and width are those of a uniform rectangle with the same moments, √(12 × variance) along each axis: an
    N-pixel line measures N pixels. The regionprops major axis, 4 × deviation, is that of the ellipse and measures
    1.155 × N.
    """
    lab = label(m)
    var_px = channel.px_um[0] * channel.px_um[1] / 12  # pixel as square: 1 px wide measures 1 px
    fs = []
    for p in regionprops(lab, spacing=channel.px_um):
        major, minor = np.sqrt(12 * (np.asarray(p.inertia_tensor_eigvals) + var_px))
        if not accept(p.area, major, minor):
            continue
        # skimage measures orientation from the row axis; adding 90° moves it to the x-axis, rotating upward.
        orientation = None if major == minor else (np.degrees(p.orientation) + 90) % 180
        # Crofton perimeter: skimage's is zero for 1- or 2-pixel regions, only square pixels.
        circularity = 4 * np.pi * p.num_pixels / perimeter_crofton(p.image) ** 2
        fs.append(
            Feature(
                kind,
                channel.name,
                class_name,
                lab == p.label,
                tuple(p.centroid),
                p.area,
                orientation,
                major / minor,
                circularity,
            )
        )
    return fs


def pits(channel: Channel, sigma_um=SIGMA_UM, z_limit=Z_LIMIT, min_area_um2=MIN_AREA_UM2) -> list[Feature]:
    """Pits: dark in SE, depressions in AFM."""
    smooth = gaussian_filter(_filled(channel), (sigma_um / channel.px_um[0], sigma_um / channel.px_um[1]))
    min_area = _min_area(min_area_um2, channel.px_um)
    return _features(
        robust_z(smooth, channel.mask) < -z_limit, channel, "pit", None, lambda area, major, minor: area >= min_area
    )


def _sigmas_px(sigmas_um, px_um: tuple[float, float]) -> list[float]:
    """The sigmas in pixels, with the scalar pixel √(dy·dx), omitting those below 1 px."""
    px = np.sqrt(px_um[0] * px_um[1])
    return [s / px for s in sigmas_um if s / px >= 1]


def scratches(
    height: Channel, sigmas_um=SIGMAS_UM, z_limit=Z_LIMIT, min_length_um=1.0, min_elongation=3.0
) -> list[Feature]:
    """Scratches: thin valleys in the height, via the Sato filter, with major-axis orientation."""
    sigmas = _sigmas_px(sigmas_um, height.px_um)
    if not sigmas:
        return []
    z = robust_z(sato(_filled(height), sigmas=sigmas, black_ridges=True), height.mask)
    return _features(
        z > z_limit,
        height,
        "scratch",
        None,
        lambda area, major, minor: major >= min_length_um and major >= min_elongation * minor,
    )


def regions(
    labels: np.ndarray, class_name: int, name: str, channel: Channel, kind: str, min_area_um2=MIN_AREA_UM2
) -> list[Feature]:
    """Connected components of a material class; with kind "domain", circular ones are reported as "disk"."""
    min_area = _min_area(min_area_um2, channel.px_um)
    fs = _features(labels == class_name, channel, kind, name, lambda area, major, minor: area >= min_area)
    for f in fs:
        if kind == "domain" and f.circularity >= MIN_CIRCULARITY:
            f.kind = "disk"
    return fs


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """2|A∩B| ÷ (|A| + |B|); 1.0 if both masks are empty."""
    n = np.count_nonzero(a) + np.count_nonzero(b)
    return 2 * np.count_nonzero(np.logical_and(a, b)) / n if n else 1.0


def dice_and_chance(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """The Dice of a and b within the mask and that of chance, 2pq / (p + q), with p and q the fractions of a and b
    in the mask: the expected Dice of two independent masks with those fractions. By counts, 2*na*nb / (n*(na + nb)),
    with the convention of `dice`: 1.0 when a and b are empty in the mask."""
    a, b = np.logical_and(a, mask), np.logical_and(b, mask)
    na, nb = np.count_nonzero(a), np.count_nonzero(b)
    return dice(a, b), (2 * na * nb / (np.count_nonzero(mask) * (na + nb)) if na + nb else 1.0)


def catalog(features: list[Feature]) -> dict:
    """The segmenter that ran, the reason, and the fields of each feature, except the mask."""
    field_names = [c.name for c in fields(Feature) if c.name != "mask"]
    return {
        "segmenter": "classical",
        "reason": "no learned segmenter has been integrated",
        "features": [{c: getattr(f, c) for c in field_names} for f in features],
    }


def features_stage(ctx: Context) -> None:
    """Runs the sample detectors; catalog to results["features"], objects to results["feature_objects"]."""
    cfg = ctx.cfg.features
    channels = ctx.scene.channels
    height = channels[cfg.scratches]
    fs = [f for n in cfg.pits for f in pits(channels[n])] + scratches(height)
    mat = ctx.results.get("materials")
    # Without the class in the materials output (a single class by rule), there are no regions of it.
    if mat and cfg.class_name in mat["classes"]:
        fs += regions(
            mat["labels"], mat["classes"].index(cfg.class_name), cfg.class_name, channels[mat["channel"]], cfg.kind
        )
    cat = catalog(fs)
    # One evidence per (kind, channel), 'hypothesis' until confirmation across modalities.
    cat["ledger"] = [
        Evidence(
            f"{kind} in {channel}",
            n,
            None,
            {},
            channels[channel].px_um[0],
            f"{cat['segmenter']} segmenter ({cat['reason']})",
            "hypothesis",
        )
        for (kind, channel), n in Counter((f.kind, f.channel) for f in fs).items()
    ]
    cat["not_applicable"] = {}
    if not _sigmas_px(SIGMAS_UM, height.px_um):
        px = format_number(float(np.sqrt(height.px_um[0] * height.px_um[1])), 3)
        sigma = format_number(max(SIGMAS_UM), 2)
        cat["not_applicable"]["scratches"] = (
            f"{cfg.scratches}: at {px} µm/px, the largest sigma, {sigma} µm, falls below 1 px"
        )
    ctx.results["features"] = cat
    ctx.results["feature_objects"] = fs
