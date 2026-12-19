"""Cycle 1A: Asylum Research .ibw ingestion, metadata forensics, and dataset QA."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from . import ScanFrame

# Known Asylum Research / ORCA bias metadata keys in wave note (ordered by specificity)
# Note: Asylum Cypher stores actual numeric sample bias in 'SurfaceVoltage' ('SurfaceBias' is routing pin 'Output.C')
BIAS_NOTE_KEYS = (
    "SurfaceVoltage",
    "ORCABias",
    "SampleBias",
    "BiasVoltage",
    "Bias",
    "NapSurfaceVoltage",
    "TipVoltage",
)

SCAN_SIZE_NOTE_KEYS = (
    "FastScanSize",
    "ScanSize",
    "SlowScanSize",
)


def parse_wave_note(note_bytes: bytes) -> Dict[str, str]:
    """Decode Igor Pro wave note (latin-1) into key-value dictionary."""
    if not note_bytes:
        return {}
    text = note_bytes.decode("latin-1", errors="replace")
    meta: Dict[str, str] = {}
    for line in re.split(r"[\r\n]+", text):
        if ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            if k:
                meta[k] = v
    return meta


def extract_float_from_meta(meta: Dict[str, str], keys: Tuple[str, ...]) -> Optional[float]:
    """Extract the first valid float from candidate wave note keys."""
    lower_map = {k.lower(): v for k, v in meta.items()}
    for key in keys:
        val = meta.get(key) or lower_map.get(key.lower())
        if val is not None:
            match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", val)
            if match:
                return float(match.group(0))
    return None


def parse_channel_labels(labels_raw) -> List[str]:
    """Extract layer channel names from igor2 binarywave labels structure."""
    if not labels_raw:
        return []
    # igor2 stores labels as list of lists of bytes for each axis; axis 2 is channel layer
    candidates = []
    if len(labels_raw) >= 3 and labels_raw[2]:
        candidates = labels_raw[2]
    else:
        for axis_labels in labels_raw:
            if axis_labels and len(axis_labels) >= 4:
                candidates = axis_labels
                break
    decoded = []
    for item in candidates:
        if isinstance(item, bytes):
            s = item.decode("latin-1", errors="ignore").strip("\x00 ").strip()
        else:
            s = str(item).strip()
        if s:
            decoded.append(s)
    return decoded


def map_channels(data: np.ndarray, channel_names: List[str]) -> Dict[str, np.ndarray]:
    """Map 3D wave array (H, W, C) to canonical 8 Asylum cAFM channels.

    Falls back cleanly to standard UC Merced README layer ordering if labels are absent.
    """
    if data.ndim != 3:
        raise ValueError(f"Expected 3D IBW wave (H, W, C), got shape {data.shape}")

    n_ch = data.shape[2]
    canonical = {
        "height_trace": None,
        "height_retrace": None,
        "deflection_trace": None,
        "deflection_retrace": None,
        "zsensor_trace": None,
        "zsensor_retrace": None,
        "current_trace": None,
        "current_retrace": None,
    }

    if len(channel_names) == n_ch:
        for idx, raw_name in enumerate(channel_names):
            name = raw_name.lower()
            is_retrace = "retrace" in name
            suffix = "retrace" if is_retrace else "trace"
            if "zsensor" in name or "z_sensor" in name:
                canonical[f"zsensor_{suffix}"] = data[:, :, idx].astype(np.float64)
            elif "deflection" in name or "defl" in name:
                canonical[f"deflection_{suffix}"] = data[:, :, idx].astype(np.float64)
            elif "current" in name or "orca" in name:
                canonical[f"current_{suffix}"] = data[:, :, idx].astype(np.float64)
            elif "height" in name:
                canonical[f"height_{suffix}"] = data[:, :, idx].astype(np.float64)

    # Fallback by documented layer order (0..7)
    default_order = [
        "height_trace",
        "height_retrace",
        "deflection_trace",
        "deflection_retrace",
        "zsensor_trace",
        "zsensor_retrace",
        "current_trace",
        "current_retrace",
    ]
    for idx, key in enumerate(default_order):
        if canonical[key] is None and idx < n_ch:
            canonical[key] = data[:, :, idx].astype(np.float64)

    # Ensure no missing channels (if a dataset lacks zsensor, fall back to height)
    if canonical["zsensor_trace"] is None:
        canonical["zsensor_trace"] = canonical["height_trace"].copy()
        canonical["zsensor_retrace"] = canonical["height_retrace"].copy()

    return canonical


def infer_bias_from_png_sibling(ibw_path: Path) -> Optional[float]:
    """Check sibling Images/ folder for reference filename bias tag (e.g. __neg0p100V.png)."""
    images_dir = ibw_path.parent.parent / "Images"
    if not images_dir.exists():
        return None
    stem = ibw_path.stem
    matches = list(images_dir.glob(f"{stem}__*.png"))
    if not matches:
        return None
    m = re.search(r"__(pos|neg)(\d+)p(\d+)V", matches[0].name, flags=re.IGNORECASE)
    if not m:
        return None
    sign = -1.0 if m.group(1).lower() == "neg" else 1.0
    val = float(f"{m.group(2)}.{m.group(3)}")
    return sign * val


def infer_scan_size_nm(wave: dict, meta: Dict[str, str], n_pixels: int) -> float:
    """Extract scan size in nanometers from wave note or Igor wave header scaling."""
    size_m = extract_float_from_meta(meta, SCAN_SIZE_NOTE_KEYS)
    if size_m is not None and size_m > 0:
        # Asylum Research stores scan sizes in meters (e.g. 8.5e-8 m = 85 nm)
        return size_m * 1e9 if size_m < 1e-3 else size_m
    header = wave.get("wave_header", {})
    sf_a = header.get("sfA")
    if sf_a is not None and len(sf_a) > 0 and abs(float(sf_a[0])) > 0:
        step_m = abs(float(sf_a[0]))
        size_est = step_m * n_pixels
        return size_est * 1e9 if size_est < 1e-3 else size_est
    return 85.0


def load_ibw_file(
    path: Path,
    scan_index: int = 0,
    fallback_bias_v: Optional[float] = None,
    repeat_id: int = 0,
    transpose_check: bool = True,
) -> ScanFrame:
    """Load a single Asylum Research .ibw file into a validated ScanFrame."""
    from igor2 import binarywave

    ibw = binarywave.load(str(path))
    wave = ibw["wave"]
    raw_data = np.asarray(wave["wData"])
    meta = parse_wave_note(wave.get("note", b""))
    labels = parse_channel_labels(wave.get("labels", []))

    # Igor Pro commonly saves 2D images with (cols, rows, channels); normalize to (rows, cols, channels)
    # and orient origin consistently (flip vertically so slow scan top->bottom matches standard image coords)
    if transpose_check and raw_data.ndim == 3:
        n_points = extract_float_from_meta(meta, ("ScanPoints", "PointsLines"))
        n_lines = extract_float_from_meta(meta, ("ScanLines",))
        if n_points and n_lines and raw_data.shape[0] == int(n_points) and raw_data.shape[1] == int(n_lines):
            # shape is (fast_axis, slow_axis, ch) -> transpose to (slow_axis/rows, fast_axis/cols, ch)
            raw_data = np.transpose(raw_data, (1, 0, 2))
            raw_data = np.flip(raw_data, axis=0)

    channels = map_channels(raw_data, labels)
    h, w = channels["current_trace"].shape
    scan_size_nm = infer_scan_size_nm(wave, meta, max(h, w))
    pixel_size_nm = scan_size_nm / float(max(h, w))

    # Determine applied sample bias voltage (V)
    bias_v = extract_float_from_meta(meta, BIAS_NOTE_KEYS)
    if bias_v is None:
        bias_v = infer_bias_from_png_sibling(path)
    if bias_v is None and fallback_bias_v is not None:
        bias_v = float(fallback_bias_v)
    if bias_v is None:
        bias_v = np.nan

    return ScanFrame(
        file_name=path.name,
        scan_index=scan_index,
        bias_v=round(float(bias_v), 4) if not np.isnan(bias_v) else np.nan,
        repeat_id=repeat_id,
        scan_size_nm=float(scan_size_nm),
        pixel_size_nm=float(pixel_size_nm),
        height_trace=channels["height_trace"],
        height_retrace=channels["height_retrace"],
        deflection_trace=channels["deflection_trace"],
        deflection_retrace=channels["deflection_retrace"],
        zsensor_trace=channels["zsensor_trace"],
        zsensor_retrace=channels["zsensor_retrace"],
        current_trace=channels["current_trace"],
        current_retrace=channels["current_retrace"],
        metadata=meta,
    )


def _extract_file_number(path: Path) -> int:
    m = re.search(r"(\d+)(?=\.ibw$)", path.name, flags=re.IGNORECASE)
    return int(m.group(1)) if m else 0


def load_ibw_dataset(
    folder: Path,
    sweep_direction: Optional[str] = None,
    bias_start_v: float = 2.0,
    bias_end_v: float = -2.0,
    bias_step_v: float = 0.1,
    scans_per_bias: int = 2,
) -> Tuple[List[ScanFrame], str]:
    """Load an ordered folder of .ibw files with automatic sweep-direction inference."""
    ibw_dir = folder / "IBW" if (folder / "IBW").is_dir() else folder
    files = sorted(ibw_dir.glob("*.ibw"), key=_extract_file_number)
    if not files:
        raise FileNotFoundError(f"No .ibw files found in {ibw_dir}")

    # Build fallback bias schedule if wave note omits bias key
    n_steps = int(round(abs(bias_end_v - bias_start_v) / bias_step_v)) + 1
    if sweep_direction == "neg_to_pos":
        schedule = np.linspace(min(bias_start_v, bias_end_v), max(bias_start_v, bias_end_v), n_steps)
    else:
        schedule = np.linspace(max(bias_start_v, bias_end_v), min(bias_start_v, bias_end_v), n_steps)

    frames: List[ScanFrame] = []
    for idx, fpath in enumerate(files):
        step_idx = min(idx // scans_per_bias, len(schedule) - 1)
        rep = idx % scans_per_bias
        frame = load_ibw_file(
            fpath,
            scan_index=idx,
            fallback_bias_v=float(schedule[step_idx]),
            repeat_id=rep,
        )
        frames.append(frame)

    # Infer sweep direction from actual parsed biases if not explicitly specified
    biases = np.array([f.bias_v for f in frames], dtype=float)
    valid = ~np.isnan(biases)
    if sweep_direction is None and np.sum(valid) >= 4:
        slope = np.polyfit(np.arange(np.sum(valid)), biases[valid], 1)[0]
        sweep_direction = "pos_to_neg" if slope < 0 else "neg_to_pos"
    elif sweep_direction is None:
        sweep_direction = "pos_to_neg"

    # Re-assign repeat_ids cleanly by grouping identical consecutive biases
    if len(frames) >= 2:
        prev_b = None
        rep_counter = 0
        for f in frames:
            if prev_b is not None and abs(f.bias_v - prev_b) < 1e-3:
                rep_counter += 1
            else:
                rep_counter = 0
            f.repeat_id = rep_counter
            prev_b = f.bias_v

    return frames, sweep_direction


def build_qa_dataframe(frames: List[ScanFrame], rail_current_a: float = 20e-9) -> pd.DataFrame:
    """Create a per-scan Cycle 1 quality audit table."""
    rows = []
    for f in frames:
        ct = f.current_trace
        cr = f.current_retrace
        sat_t = float(np.mean(np.abs(ct) >= 0.98 * rail_current_a))
        sat_r = float(np.mean(np.abs(cr) >= 0.98 * rail_current_a))
        rows.append(
            {
                "scan_index": f.scan_index,
                "file_name": f.file_name,
                "bias_v": f.bias_v,
                "repeat_id": f.repeat_id,
                "scan_size_nm": f.scan_size_nm,
                "pixel_size_nm": f.pixel_size_nm,
                "height_std_nm": float(np.nanstd(f.height_trace) * 1e9),
                "zsensor_std_nm": float(np.nanstd(f.zsensor_trace) * 1e9),
                "current_median_pA": float(np.nanmedian(ct) * 1e12),
                "current_mad_pA": float(np.nanmedian(np.abs(ct - np.nanmedian(ct))) * 1.4826 * 1e12),
                "current_max_abs_nA": float(np.nanmax(np.abs(ct)) * 1e9),
                "sat_frac_trace": sat_t,
                "sat_frac_retrace": sat_r,
                "tr_shift_dy_px": f.tr_shift_px[0],
                "tr_shift_dx_px": f.tr_shift_px[1],
                "tr_corr": f.tr_corr,
            }
        )
    return pd.DataFrame(rows)
