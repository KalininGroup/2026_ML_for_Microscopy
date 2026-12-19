"""Dataset discovery, TIFF inspection, and non-destructive quality checks.

The functions in this module deliberately retain the raw TIFF values.  Any
normalisation belongs in a later processing step, not in dataset exploration.
"""

from __future__ import annotations

from collections import Counter
import logging
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np
import pandas as pd
import tifffile

LOGGER = logging.getLogger(__name__)
TIFF_SUFFIXES = {".tif", ".tiff"}
DEFAULT_CHANNELS = ("Z Height", "Aux4", "Aux5", "KPFM Potential")
_POSITION_PATTERN = re.compile(r"^position\s*(\d+)$", re.IGNORECASE)
_SEQUENCE_PATTERN = re.compile(r"_(\d+)(?:_flat.*)?$", re.IGNORECASE)
_SKIP_DIRECTORIES = {".git", ".venv", "__pycache__", ".ipynb_checkpoints"}


def find_repository_root(start: Path | str | None = None) -> Path:
    """Return the nearest ancestor containing ``.git``.

    ``start`` may be a file or directory.  A clear exception is raised instead
    of silently using the current directory when the project cannot be found.
    """
    candidate = Path.cwd() if start is None else Path(start)
    candidate = candidate.resolve()
    if candidate.is_file():
        candidate = candidate.parent
    for directory in (candidate, *candidate.parents):
        if (directory / ".git").exists():
            return directory
    raise FileNotFoundError(f"No repository root (.git) found above {candidate}")


def discover_tiff_files(root: Path | str) -> list[Path]:
    """Recursively list TIFF files below ``root``, excluding virtual/Git data."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Search directory does not exist: {root}")
    files = [
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in TIFF_SUFFIXES
        and not any(part in _SKIP_DIRECTORIES for part in path.parts)
    ]
    return sorted(files, key=lambda item: item.as_posix().lower())


def locate_dataset_directory(repository_root: Path | str) -> Path:
    """Locate the TIFF-containing directory with the strongest dataset signal.

    Candidate directories are scored by TIFF count; ties favour the shallower
    directory.  This avoids a hard-coded dataset path while remaining stable
    for a directory tree containing one raw dataset.
    """
    repository_root = Path(repository_root).resolve()
    files = discover_tiff_files(repository_root)
    if not files:
        raise FileNotFoundError(f"No TIFF files found below {repository_root}")

    candidates: Counter[Path] = Counter()
    for file_path in files:
        for parent in file_path.parents:
            if parent == repository_root.parent:
                break
            candidates[parent] += 1
            if parent == repository_root:
                break

    # Ignore the repository itself when a nested directory has all files.
    nested = [(path, count) for path, count in candidates.items() if path != repository_root]
    if not nested:
        return repository_root
    return max(nested, key=lambda item: (item[1], -len(item[0].relative_to(repository_root).parts)))[0]


def identify_channel(filename: str | Path) -> str:
    """Infer a canonical channel label from a filename; return ``Unknown`` if absent."""
    name = Path(filename).stem.lower().replace("_", " ")
    patterns = (
        ("KPFM Potential", r"\bkpfm\s+potential\b"),
        ("Z Height", r"\bz\s+height\b"),
        ("Aux4", r"\baux\s*4\b"),
        ("Aux5", r"\baux\s*5\b"),
    )
    for label, pattern in patterns:
        if re.search(pattern, name, re.IGNORECASE):
            return label
    return "Unknown"


def _location_from_path(path: Path, dataset_root: Path) -> tuple[str, str]:
    """Extract material and position labels from ancestors without fixed names."""
    try:
        relative_parts = path.relative_to(dataset_root).parts[:-1]
    except ValueError:
        relative_parts = path.parts[:-1]
    for index, part in enumerate(relative_parts):
        match = _POSITION_PATTERN.match(part)
        if match:
            material = relative_parts[index - 1] if index else "Unknown"
            return material, f"Position {match.group(1)}"
    return "Unknown", "Unknown"


def _sequence_from_filename(filename: str | Path) -> str | None:
    match = _SEQUENCE_PATTERN.search(Path(filename).stem)
    return match.group(1) if match else None


def _json_safe(value: Any) -> Any:
    """Convert TIFF tag values into values suitable for a pandas table/CSV."""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        return f"{value.numerator}/{value.denominator}"
    return str(value)


def _resolution_value(value: Any) -> float | None:
    try:
        if isinstance(value, tuple) and len(value) == 2:
            numerator, denominator = value
            return float(numerator) / float(denominator) if denominator else None
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def extract_tiff_metadata(path: Path | str, dataset_root: Path | str | None = None) -> dict[str, Any]:
    """Extract raw-image statistics and TIFF tags from one TIFF without alteration."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"TIFF file does not exist: {path}")
    root = Path(dataset_root) if dataset_root is not None else path.parent
    material, position = _location_from_path(path, root)
    with tifffile.TiffFile(path) as tif:
        if not tif.pages:
            raise ValueError(f"TIFF contains no pages: {path}")
        page = tif.pages[0]
        image = tif.asarray()
        tags = {tag.name: _json_safe(tag.value) for tag in page.tags.values()}
        finite = np.isfinite(image) if np.issubdtype(image.dtype, np.number) else np.ones(image.shape, dtype=bool)
        finite_values = image[finite]
        has_values = finite_values.size > 0
        stats: dict[str, Any] = {
            "minimum": float(np.min(finite_values)) if has_values else np.nan,
            "maximum": float(np.max(finite_values)) if has_values else np.nan,
            "mean": float(np.mean(finite_values)) if has_values else np.nan,
            "std": float(np.std(finite_values)) if has_values else np.nan,
            "median": float(np.median(finite_values)) if has_values else np.nan,
        }
        if has_values:
            percentiles = np.percentile(finite_values, [1, 5, 25, 75, 95, 99])
            stats.update({f"p{level}": float(value) for level, value in zip((1, 5, 25, 75, 95, 99), percentiles)})
        else:
            stats.update({f"p{level}": np.nan for level in (1, 5, 25, 75, 95, 99)})

        x_resolution = _resolution_value(page.tags.get("XResolution").value) if "XResolution" in page.tags else None
        y_resolution = _resolution_value(page.tags.get("YResolution").value) if "YResolution" in page.tags else None
        relative_path = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
        return {
            "path": str(path),
            "relative_path": relative_path,
            "filename": path.name,
            "material": material,
            "position": position,
            "channel": identify_channel(path),
            "sequence_id": _sequence_from_filename(path),
            "shape": tuple(image.shape),
            "height": int(image.shape[-2]) if image.ndim >= 2 else None,
            "width": int(image.shape[-1]) if image.ndim >= 2 else None,
            "ndim": int(image.ndim),
            "dtype": str(image.dtype),
            "bits_per_sample": _json_safe(page.tags.get("BitsPerSample").value) if "BitsPerSample" in page.tags else None,
            "page_count": len(tif.pages),
            "nan_count": int(np.isnan(image).sum()) if np.issubdtype(image.dtype, np.inexact) else 0,
            "infinite_count": int(np.isinf(image).sum()) if np.issubdtype(image.dtype, np.inexact) else 0,
            "x_resolution": x_resolution,
            "y_resolution": y_resolution,
            "resolution_unit": tags.get("ResolutionUnit"),
            "orientation": tags.get("Orientation"),
            "software": tags.get("Software"),
            "datetime": tags.get("DateTime"),
            "pixel_calibration_available": bool(x_resolution and y_resolution and tags.get("ResolutionUnit")),
            "tiff_tags": tags,
            **stats,
        }


def build_dataset_inventory(
    dataset_root: Path | str,
    expected_channels: Iterable[str] = DEFAULT_CHANNELS,
) -> pd.DataFrame:
    """Build a metadata inventory for every discovered image.

    Unreadable images are retained as rows with an ``error`` field so that a
    corrupt file is visible in the inventory rather than silently omitted.
    """
    root = Path(dataset_root).resolve()
    records: list[dict[str, Any]] = []
    for path in discover_tiff_files(root):
        try:
            record = extract_tiff_metadata(path, root)
            record["error"] = None
        except (OSError, ValueError, tifffile.TiffFileError) as exc:
            material, position = _location_from_path(path, root)
            LOGGER.warning("Could not inspect TIFF %s: %s", path, exc)
            record = {
                "path": str(path), "relative_path": str(path.relative_to(root)), "filename": path.name,
                "material": material, "position": position, "channel": identify_channel(path),
                "sequence_id": _sequence_from_filename(path), "error": str(exc),
            }
        records.append(record)
    inventory = pd.DataFrame(records)
    if inventory.empty:
        return inventory
    inventory["duplicate_channel"] = inventory.duplicated(["material", "position", "channel"], keep=False)
    inventory["expected_channel"] = inventory["channel"].isin(set(expected_channels))
    return inventory.sort_values(["material", "position", "channel", "filename"], kind="stable").reset_index(drop=True)


def channel_completeness_report(
    inventory: pd.DataFrame,
    expected_channels: Iterable[str] = DEFAULT_CHANNELS,
) -> pd.DataFrame:
    """Summarise missing, duplicate, unknown, shape, and sequence discrepancies."""
    expected = tuple(expected_channels)
    rows: list[dict[str, Any]] = []
    for (material, position), group in inventory.groupby(["material", "position"], dropna=False, sort=True):
        observed = group["channel"].tolist()
        sequences = sorted(value for value in group.get("sequence_id", pd.Series(dtype=object)).dropna().unique())
        shapes = sorted({str(value) for value in group.get("shape", pd.Series(dtype=object)).dropna()})
        missing = [channel for channel in expected if channel not in observed]
        duplicates = sorted(group.loc[group.duplicated("channel", keep=False), "channel"].unique())
        unknown = sorted(group.loc[~group["channel"].isin(expected), "filename"].tolist())
        rows.append({
            "material": material,
            "position": position,
            "file_count": len(group),
            "observed_channels": "; ".join(sorted(set(observed))),
            "missing_channels": "; ".join(missing),
            "duplicate_channels": "; ".join(duplicates),
            "unknown_channel_files": "; ".join(unknown),
            "sequence_ids": "; ".join(sequences),
            "sequence_consistent": len(sequences) <= 1,
            "shapes": "; ".join(shapes),
            "dimensions_consistent": len(shapes) <= 1,
            "complete": not missing and not duplicates and not unknown and len(group) == len(expected),
        })
    return pd.DataFrame(rows)


def assess_image_quality(path: Path | str) -> dict[str, Any]:
    """Return simple, non-destructive image-quality indicators for one TIFF."""
    path = Path(path)
    image = tifffile.imread(path)
    if not np.issubdtype(image.dtype, np.number):
        raise TypeError(f"Image is not numeric: {path}")
    finite = np.isfinite(image)
    values = image[finite]
    if values.size == 0:
        return {"path": str(path), "blank_or_constant": True, "finite_fraction": 0.0}
    minimum, maximum = float(np.min(values)), float(np.max(values))
    if np.issubdtype(image.dtype, np.integer):
        info = np.iinfo(image.dtype)
        lower_limit, upper_limit = float(info.min), float(info.max)
    else:
        lower_limit, upper_limit = minimum, maximum
    horizontal_diff_std = float(np.std(np.diff(image.astype(float), axis=-1))) if image.shape[-1] > 1 else np.nan
    vertical_diff_std = float(np.std(np.diff(image.astype(float), axis=-2))) if image.ndim >= 2 and image.shape[-2] > 1 else np.nan
    return {
        "path": str(path),
        "blank_or_constant": bool(minimum == maximum),
        "finite_fraction": float(finite.mean()),
        "low_endpoint_fraction": float(np.mean(values == lower_limit)),
        "high_endpoint_fraction": float(np.mean(values == upper_limit)),
        "has_missing_or_infinite": bool(not finite.all()),
        "horizontal_difference_std": horizontal_diff_std,
        "vertical_difference_std": vertical_diff_std,
    }


def build_quality_report(inventory: pd.DataFrame) -> pd.DataFrame:
    """Assess every readable image in an inventory and return one row per image."""
    rows: list[dict[str, Any]] = []
    for record in inventory.to_dict("records"):
        if record.get("error"):
            rows.append({"path": record["path"], "quality_error": record["error"]})
            continue
        try:
            result = assess_image_quality(record["path"])
            result.update({key: record.get(key) for key in ("material", "position", "channel", "filename")})
            result["quality_error"] = None
            rows.append(result)
        except (OSError, ValueError, tifffile.TiffFileError) as exc:
            rows.append({"path": record["path"], "quality_error": str(exc)})
    return pd.DataFrame(rows)
