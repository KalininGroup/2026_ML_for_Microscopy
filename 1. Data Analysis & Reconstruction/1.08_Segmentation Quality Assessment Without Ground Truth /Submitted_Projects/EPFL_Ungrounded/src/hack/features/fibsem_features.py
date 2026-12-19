"""One feature row per FIB-SEM label, in the layout the combiner reads (T011 for T013 and T015).

`features(image, label, pixel_nm)` runs checks 1-7 (`fibsem_checks`) and the per-class structure features (T009)
on one label and returns a flat dict of two kinds of columns:
- quality features: higher is better, NaN where the feature does not apply to this label (for example the
  lamella-crack edge of a label without cracks). Amounts of error are turned into negative shares: an area as a
  share of the image area, a length as a share of the image width, a count with its sign flipped, an offset of a boundary from the image's
  edge as minus its size in nm;
- context columns, named `ctx_...`: what the case is like, not how good the label is (pixel size, noise of the
  image, share of each class, layout). The combiner may use them to decide which quality features matter, with no
  constraint on their direction.

Nothing here reads the other labels of the image or `key.csv`: a row depends on one image and one label only.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from hack.features import fibsem_checks as C
from hack.features.structure import class_structure_features

CLASSES = [1, 2, 3, 4]  # GIS, lamella, crack, vacuum: fixed, so every label gets the same columns
SMALL_NM2 = 50_000.0  # a piece of a class smaller than this is a fragment (about 50 px at 30 nm, as in T009)

# Check values: how each is turned into a column. "area": nm^2 of error, "length": nm of error, "count": pieces,
# "higher": already higher-is-better, "abs": a signed offset whose size is the error, "ctx": context.
CHECK_KINDS = {
    "forbid_crack_bg_nm": "length",
    "crack_outside_nm2": "area", "crack_outside_pieces": "count",
    "stray_object_nm2": "area", "stray_object_pieces": "count",
    "stray_vacuum_nm2": "area", "stray_vacuum_pieces": "count",
    "lam_over_vac_nm": "length", "vac_over_gis_nm": "length", "gis_over_lam_nm": "length",
    "crack_below_gis_nm": "length",
    "bg_in_window_nm2": "area",
    "bg_between_windows_nm2": "ctx",  # bulk at the ends of the lamella: geometry, not an error
    "misfit_nm2": "area", "misfit_regions": "count", "misfit_largest_nm2": "area",
    "turned": "ctx",  # the label's own layout is upside down or on its side
    "dark_lamella_nm2": "area",
    "unlabelled_crack_share": "share",  # already a share of the lamella zone (T029)
    "labelled_crack_support": "higher",
}
# Name patterns for the families of values with one entry per class pair.
PATTERN_KINDS = [
    ("looks_", "area"),
    ("sep_", "higher"),
    ("_offset_nm", "abs"),
    ("_abs_nm", "abs"),  # mean offset of the boundary from the image edge, nm: kept in nm
    ("_off_share", "share"),
    ("_ratio", "higher"),
]

# Structure features (T009) per class: lower is better unless listed as context. Crack (class 3) structure is all
# context: real cracks come as many small pieces, so their counts have no fixed direction. Holes in the lamella
# (class 2) are context too: real cracks are holes in the lamella, so a label that misses a crack has fewer of them
# (damage test, T011 notes).
STRUCT_CTX = {"fg_fraction", "n_objects", "largest_share", "obj_size_cv"}
STRUCT_CTX_CLASSES = {3}
STRUCT_CTX_PAIRS = {(2, "n_holes"), (2, "hole_voxel_share")}


def _kind(name: str) -> str:
    if name in CHECK_KINDS:
        return CHECK_KINDS[name]
    for pattern, kind in PATTERN_KINDS:
        if pattern in name:
            return kind
    raise KeyError(f"no direction set for check value {name!r}")


def _as_quality(name: str, value: float, area_nm2: float, width_nm: float) -> tuple[str, float]:
    """Column name and value of one check value, higher is better (or a context column)."""
    kind = _kind(name)
    if kind == "ctx":
        return f"ctx_{name}", value
    value = value + 0.0  # no -0.0 once the sign is flipped
    if kind == "higher":
        return name, value
    if kind == "abs":
        return name, 0.0 - abs(value)
    if kind == "share":
        return name, 0.0 - value
    if kind == "area":
        return name.removesuffix("_nm2") + "_share", 0.0 - value / area_nm2
    if kind == "length":
        return name.removesuffix("_nm") + "_per_width", 0.0 - value / width_nm
    if kind == "count":
        return name, 0.0 - value
    raise ValueError(kind)


DRIFT_NM = 2000.0  # scale of slow brightness changes across the image (charging, uneven milling)


def image_context(image: np.ndarray, pixel_nm: float, grad: np.ndarray | None = None) -> dict[str, float]:
    """Context of the image alone, the same for its four labels. Never reads a label.

    - `ctx_pixel_nm`; `ctx_noise`: robust spread of the pixel-to-pixel noise (normalised units);
    - `ctx_dark`, `ctx_bright`, `ctx_split`: mean of the dark and bright pixels on either side of an Otsu threshold,
      and how well that threshold splits the image (between-class over total variance, 0-1);
    - `ctx_snr`: bright minus dark, over the noise: how easy the classes are to tell apart;
    - `ctx_drift`: spread of the slowly varying brightness of the bright pixels (scale `DRIFT_NM`), over bright
      minus dark: how much one class's level moves across the image;
    - `ctx_sharp`: median gradient on the strongest 5% of gradients, over bright minus dark: how crisp the edges are;
    - `ctx_saturated`: share of pixels at the image's lowest or highest value.
    """
    img = np.asarray(image, dtype=np.float32)
    hp = img - ndi.uniform_filter(img, 3)
    noise = 1.4826 * float(np.median(np.abs(hp - np.median(hp))))
    sub = img[::4, ::4]
    t = float(threshold_otsu(sub))
    lo, hi = sub[sub <= t], sub[sub > t]
    dark, bright = float(lo.mean()), float(hi.mean())
    var = float(sub.var())
    split = (lo.size * hi.size / sub.size**2) * (bright - dark) ** 2 / var if var > 0 else 0.0
    gap = max(bright - dark, 1e-6)
    smooth = C._blur_coarse(img, DRIFT_NM / pixel_nm)
    drift = float(np.std(smooth[img > t])) / gap
    g = C.gradient(img, pixel_nm) if grad is None else grad
    top = g[g >= np.quantile(g[::4, ::4], 0.95)]
    return {
        "ctx_pixel_nm": float(pixel_nm), "ctx_noise": noise,
        "ctx_dark": dark, "ctx_bright": bright, "ctx_split": float(split),
        "ctx_snr": gap / max(noise, 1e-6), "ctx_drift": drift,
        "ctx_sharp": float(np.median(top)) / gap,
        "ctx_saturated": float(np.mean((img <= img.min()) | (img >= img.max()))),
    }


def features(image: np.ndarray, label: np.ndarray, pixel_nm: float, grad: np.ndarray | None = None,
             context: dict[str, float] | None = None, cracks: np.ndarray | None = None) -> dict[str, float]:
    """Quality features and context of one label on its image (normalised, as `fibsem.load_fibsem` returns it).

    Pass `grad` (`fibsem_checks.gradient`), `context` (`image_context`) and `cracks` (`fibsem_checks.crack_candidates`)
    to compute them once per image.
    """
    h, w = label.shape
    area_nm2 = h * w * pixel_nm**2
    width_nm = w * pixel_nm
    out = dict(context if context is not None else image_context(image, pixel_nm, grad))

    v_label, _ = C.run_label_checks(label, image, pixel_nm)
    v_image, _ = C.run_image_checks(label, image, pixel_nm, grad, cracks)
    for name, value in (v_label | v_image).items():
        col, val = _as_quality(name, float(value), area_nm2, width_nm)
        out[col] = val
    if "ctx_bg_between_windows_nm2" in out:
        out["ctx_bg_between_windows_share"] = out.pop("ctx_bg_between_windows_nm2") / area_nm2

    small = max(1, round(SMALL_NM2 / pixel_nm**2))
    for name, value in class_structure_features(label, small=small, classes=CLASSES).items():
        k = int(name[1:name.index("_")])
        feat = name[name.index("_") + 1:]
        if k in STRUCT_CTX_CLASSES or feat in STRUCT_CTX or (k, feat) in STRUCT_CTX_PAIRS:
            out[f"ctx_{name}"] = float(value)
        else:
            out[name] = 0.0 - float(value)
    return out


def quality_columns(columns) -> list[str]:
    """The quality-feature columns of a feature table: everything but ids and `ctx_` columns."""
    ids = {"dataset", "volume", "group", "pred_id", "copy_id", "copy_kind", "damage", "level", "target"}
    return [c for c in columns if c not in ids and not c.startswith("ctx_")]
