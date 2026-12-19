"""Loader for Nanosurf Studio `.nhf` image files (HDF5, file version 2.x), written for the "Roughness silicon"
dataset of challenge 1.12 (40 files, WaveMode in air, 1 x 1 um, 500 x 500 px).

    d = load_nhf(path)          # dict; image keys as in the simulator output (height_trace, error_trace, ...)
    files = list_files(folder)  # sorted by session and acquisition number

Conventions of the returned images
- (ny, nx) float64, row = scan line, column = position along the fast axis. Trace (forward) and retrace
  (backward) are both stored by position in the file, so the same column is the same place; in the retrace
  time runs from the last column to the first.
- Row 0 is the first recorded line for `scan_direction == "up"` (the only case in the dataset).
- Heights and position sensors in nm, voltages in V. Height is positive upwards and the error is positive
  where the surface is higher than the controller has followed (in the data the error has the sign of the
  height slope along the direction of motion).

Layout read here (see `knowledge_base/concepts/nanosurf-roughness-silicon-dataset.md`): the group with
`group_type == "image_line_based"` holds the scan; its subgroups with `segment_id` "scan_forward" and
"scan_backward" hold one flat dataset per signal, identified by the attribute `signal_id`. int32 signals are
scaled with `signal_calibration_min/max` over `signal_minmax`; the float64 topography is in metres. A second
group (`group_type == "calibration"`) lists the conversions between signals.

The data folder is never written to. Self-check (needs the data, about 15 s):

    conda run -n microhack python -I copilot/quality/nhf.py --data <folder with the .nhf files>

Without `--data` and without the environment variable NANOSURF_SI_ROOT it prints "skipped: no data folder".
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ENV_VAR = "NANOSURF_SI_ROOT"

# signal_id -> (key stem, factor from the file unit to the returned unit, expected file unit, fallback
# dataset name for files without signal_id attributes)
_SIGNALS = {
    "Topography": ("height", 1e9, "meter", "dataset_0018"),
    "ctrl_z_in": ("error", 1.0, "volt", "dataset_0012"),
    "in_deflection": ("deflection", 1.0, "volt", "dataset_0000"),
    "in_position_z": ("zsensor", 1e9, "meter", "dataset_0006"),
    "in_position_x": ("xsensor", 1e9, "meter", "dataset_0002"),
    "in_position_y": ("ysensor", 1e9, "meter", "dataset_0004"),
    "ctrl_z_pid_command": ("zcontroller_out", 1e9, "meter", "dataset_0014"),
    "ctrl_x_out": ("xcontroller_out", 1e9, "meter", "dataset_0008"),
    "ctrl_y_out": ("ycontroller_out", 1e9, "meter", "dataset_0010"),
    "wavemode_baseline": ("wavemode_baseline", 1.0, "volt", "dataset_0016"),
}
DEFAULT_CHANNELS = ("height", "error", "deflection", "zsensor", "xsensor", "ysensor")
ALL_CHANNELS = tuple(v[0] for v in _SIGNALS.values())
_SEGMENTS = (("scan_forward", "trace", "subgroup_0000"), ("scan_backward", "retrace", "subgroup_0001"))
_NAME_RE = re.compile(r"^(?P<session>[A-Za-z]+)_(?P<letter>[A-Za-z]+)_(?P<number>\d+)$")


# ------------------------------------------------------------------------------------------------ helpers

def _h5py():
    try:
        import h5py
    except ImportError as exc:          # pragma: no cover - depends on the environment
        raise ImportError("copilot.quality.nhf needs h5py (it is in the conda env `microhack`)") from exc
    return h5py


def _plain(v):
    """HDF5 attribute value as plain Python: bytes decoded, numpy scalars and arrays converted."""
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        if v.dtype.kind in "SO":
            return [_plain(x) for x in v.tolist()]
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def _attrs(obj) -> dict:
    return {str(k): _plain(v) for k, v in obj.attrs.items()}


def _num(meta: dict, key: str, default=None):
    """Attribute as a finite float, or `default`."""
    try:
        x = float(meta[key])
    except (KeyError, TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _gains(meta: dict, key: str):
    v = meta.get(key)
    if isinstance(v, (list, tuple)) and len(v) == 3:
        return tuple(float(x) for x in v)
    return (None, None, None)


def _find_group(f, group_type: str, fallback: str | None):
    for name in f:
        if _plain(f[name].attrs.get("group_type")) == group_type:
            return f[name]
    return f[fallback] if fallback is not None and fallback in f else None


def _find_segment(group, segment_id: str, fallback: str):
    h5py = _h5py()
    for name in group:
        obj = group[name]
        if isinstance(obj, h5py.Group) and _plain(obj.attrs.get("segment_id")) == segment_id:
            return obj
    if fallback in group:
        return group[fallback]
    raise KeyError(f"no segment {segment_id!r} (or {fallback}) in {group.name}")


def _signal_datasets(group) -> dict:
    """signal_id -> dataset for the datasets directly inside `group`."""
    h5py = _h5py()
    out = {}
    for name in group:
        obj = group[name]
        if isinstance(obj, h5py.Dataset) and "signal_id" in obj.attrs:
            out[_plain(obj.attrs["signal_id"])] = obj
    return out


def _physical(ds) -> tuple[np.ndarray, str]:
    """Dataset in its calibrated unit as float64, and that unit ('meter (m)', 'volt (V)', ...).

    Integer signals are a linear map of `signal_minmax` onto `signal_calibration_min/max`; in the dataset both
    ranges are symmetric, which gives raw * calibration_max / 2147483647. Float signals are stored calibrated.
    """
    raw = ds[()]
    at = ds.attrs
    if raw.dtype.kind == "f":
        unit = _plain(at.get("signal_unit", at.get("signal_calibration_unit", "")))
        return raw.astype(np.float64, copy=False), str(unit)
    unit = str(_plain(at.get("signal_calibration_unit", "")))
    if "signal_calibration_max" not in at:
        raise ValueError(f"{ds.name}: integer signal without signal_calibration_max")
    c1 = float(at["signal_calibration_max"])
    c0 = float(at["signal_calibration_min"]) if "signal_calibration_min" in at else -c1
    if "signal_minmax" in at:
        r0, r1 = (float(x) for x in at["signal_minmax"])
    else:
        r1 = float(np.iinfo(raw.dtype).max)
        r0 = -r1
    a = raw.astype(np.float64)
    if c0 == -c1 and r0 == -r1:
        a *= c1 / r1
    else:
        scale = (c1 - c0) / (r1 - r0)
        a = (a - r0) * scale + c0
    return a, unit


def _calibration_mappings(f) -> list[dict]:
    """The conversions between signals listed in the calibration group (empty list if there is none)."""
    grp = _find_group(f, "calibration", None)
    out = []
    if grp is None:
        return out
    for name in grp:
        at = _attrs(grp[name])
        if "signal_source_id" not in at or "signal_sink_id" not in at:
            continue
        out.append({"source": at["signal_source_id"], "source_unit": at.get("signal_source_unit"),
                    "sink": at["signal_sink_id"], "sink_unit": at.get("signal_sink_unit"),
                    "type": at.get("signal_mapping_type"), "parameters": at.get("signal_mapping_parameters")})
    return out


def _mapping_factor(mappings: list[dict], source: str, sink: str):
    for m in mappings:
        if m["source"] == source and m["sink"] == sink and m["type"] == "linear" and m["parameters"]:
            return float(m["parameters"][0])
    return None


def _signal_chain(mappings: list[dict], sink: str, limit: int = 12) -> list[str]:
    """Follow the calibration mappings upstream from `sink`, e.g. ['ctrl_z_in', 'wavemode_amplitude_reduction',
    'wavemode_input', 'fast_in_deflection', 'deflection_voltage', 'normal_deflection', 'normal_force']."""
    by_sink = {m["sink"]: m["source"] for m in mappings}
    chain = [sink]
    while chain[-1] in by_sink and len(chain) < limit and by_sink[chain[-1]] not in chain:
        chain.append(by_sink[chain[-1]])
    return chain


def parse_name(stem: str) -> dict:
    """Session, file letter and acquisition number from a file stem such as 'Bob_C_22'.

    The letter in the file name is not the scan position (see `item_name` in `load_nhf`).
    """
    m = _NAME_RE.match(stem)
    if not m:
        return {"session": None, "file_letter": None, "number": None}
    return {"session": m["session"], "file_letter": m["letter"], "number": int(m["number"])}


def list_files(data_dir) -> list[Path]:
    """All `.nhf` files of a folder, sorted by session name and acquisition number (names that do not follow
    `<session>_<letter>_<number>` come last, by name)."""
    folder = Path(data_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"not a folder: {folder}")

    def key(p: Path):
        n = parse_name(p.stem)
        if n["session"] is None:
            return (1, p.stem.lower(), 0, p.name)
        return (0, n["session"].lower(), n["number"], p.name)

    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".nhf"), key=key)


# ------------------------------------------------------------------------------------------------- loader

def load_nhf(path, channels=None) -> dict:
    """Load one Nanosurf `.nhf` image file.

    channels: None for the default set (height, error, deflection, zsensor, xsensor, ysensor), "all" to add
    zcontroller_out, xcontroller_out, ycontroller_out and wavemode_baseline, or an iterable of those names.

    Images, each (ny, nx) float64, `<name>_trace` and `<name>_retrace`:
      height           topography in nm (signal `Topography`; in the dataset identical to the Z-controller
                       output)
      error            Z-controller input minus setpoint, in nm of cantilever deflection (see
                       `error_unit_note`); left out if the file has no deflection sensitivity.
                       `error_trace_V`, `error_retrace_V` hold the same in V and are always there when the
                       channel is.
      deflection       deflection signal in V
      zsensor, xsensor, ysensor   position sensors in nm (absolute scanner coordinates)
      zcontroller_out, xcontroller_out, ycontroller_out (nm), wavemode_baseline (V): only on request

    Scan and controller: nx, ny, pixel_size_nm (fast axis), pixel_size_y_nm, scan_size_nm, line_rate_hz,
    scan_angle_deg, scan_direction, scanner_offset_nm, setpoint_V, setpoint_nm, p_gain, i_gain, d_gain,
    z_closed_loop_gains, operating_mode, environment.
    WaveMode: wavemode_frequency_hz, wavemode_amplitude_V, wavemode_amplitude_nm,
    wavemode_excitation_amplitude_V, wavemode_lift_height_nm, wavemode_average_periods,
    wavemode_baseline_frequency_hz, wavemode_feedback_amplitude_position, wavemode_free_wave_nm (one period
    of the free oscillation, if stored).
    Probe: deflection_sensitivity_nm_per_V, spring_constant_N_per_m, resonance_frequency_hz, q_factor,
    probe_model, tip_radius_nominal_nm.
    Timing, partly inferred (read `timing_note`): time_per_line_s_nominal, overscan_percent,
    pixel_dwell_s_estimate, pixel_dwell_s_max, wavemode_cycles_per_pixel_estimate.
    Identity: name (file stem), session, file_letter, number (acquisition order, from the file name),
    item_name (scan position according to the metadata), timestamp (attribute `created`, ISO 8601, UTC),
    measurement_name.
    Raw metadata: meta (attributes of the image group), file_meta (root attributes), scan_configuration
    (parsed), calibration_mappings (the calibration group), z_controller_input_chain, channels (names loaded).
    """
    h5py = _h5py()
    path = Path(path)
    if channels is None:
        want = DEFAULT_CHANNELS
    elif isinstance(channels, str):
        want = ALL_CHANNELS if channels == "all" else (channels,)
    else:
        want = tuple(channels)
    unknown = [c for c in want if c not in ALL_CHANNELS]
    if unknown:
        raise ValueError(f"unknown channels {unknown}; known: {ALL_CHANNELS}")

    out: dict = {"name": path.stem}
    out.update(parse_name(path.stem))
    with h5py.File(path, "r") as f:
        grp = _find_group(f, "image_line_based", "group_0000")
        if grp is None:
            raise ValueError(f"{path.name}: no image group")
        meta = _attrs(grp)
        mappings = _calibration_mappings(f)

        loaded = []
        shape = None
        for seg_id, tag, seg_fallback in _SEGMENTS:
            seg = _find_segment(grp, seg_id, seg_fallback)
            # rect_axis_size is taken as (points per line, lines); the dataset is square: order untested
            size = [int(v) for v in seg.attrs["rect_axis_size"]]
            nx, ny = size[0], size[1]
            if shape is not None and shape != (ny, nx):
                raise ValueError(f"{path.name}: forward and backward segments differ in size")
            shape = (ny, nx)
            by_id = _signal_datasets(seg)
            for signal_id, (stem, factor, unit_word, ds_fallback) in _SIGNALS.items():
                if stem not in want:
                    continue
                ds = by_id.get(signal_id)
                if ds is None and not by_id and ds_fallback in seg:      # file without signal_id attributes
                    ds = seg[ds_fallback]
                if ds is None:
                    continue
                if ds.shape != (nx * ny,):
                    raise ValueError(f"{path.name}: {ds.name} has shape {ds.shape}, expected ({nx * ny},)")
                a, unit = _physical(ds)
                if unit and not unit.lower().startswith(unit_word):
                    raise ValueError(f"{path.name}: {signal_id} is in {unit!r}, expected {unit_word}")
                a = a.reshape(ny, nx)
                if factor != 1.0:
                    a = a * factor
                out[f"{stem}_{tag}"] = a
                if stem not in loaded:
                    loaded.append(stem)

        free = _signal_datasets(grp).get("wavemode_free_wave")
        if free is not None and free.shape[0] > 1:
            a, unit = _physical(free)
            if unit.lower().startswith("meter"):
                out["wavemode_free_wave_nm"] = a * 1e9
        out["file_meta"] = _attrs(f)

    ny, nx = shape
    out["channels"] = tuple(loaded)
    out["nx"], out["ny"] = nx, ny

    # ---- geometry and scan settings
    rng = meta.get("rect_axis_range")
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        out["scan_size_nm"] = (float(rng[0]) * 1e9, float(rng[1]) * 1e9)
        out["pixel_size_nm"] = float(rng[0]) * 1e9 / nx
        out["pixel_size_y_nm"] = float(rng[1]) * 1e9 / ny
    else:
        out["scan_size_nm"] = out["pixel_size_nm"] = out["pixel_size_y_nm"] = None
    out["line_rate_hz"] = _num(meta, "scan_line_rate")
    out["scan_angle_deg"] = _num(meta, "rect_rotation")
    out["scan_direction"] = meta.get("scan_direction")
    if out["scan_direction"] not in (None, "up"):
        warnings.warn(f"{path.name}: scan_direction is {out['scan_direction']!r}; row 0 = first recorded line "
                      "was only checked for 'up'", stacklevel=2)
    ox, oy = _num(meta, "scanner_offset_x"), _num(meta, "scanner_offset_y")
    out["scanner_offset_nm"] = None if ox is None or oy is None else (ox * 1e9, oy * 1e9)
    out["operating_mode"] = meta.get("measurement_mode")
    out["environment"] = meta.get("measurement_environment")
    out["item_name"] = meta.get("item_name")
    out["measurement_name"] = meta.get("measurement_name")
    out["timestamp"] = meta.get("created") or out["file_meta"].get("created")
    try:
        cfg = json.loads(meta["scan_configuration"])["property"]
        out["scan_configuration"] = {k: v.get("value") if isinstance(v, dict) else v for k, v in cfg.items()}
    except (KeyError, TypeError, ValueError):
        out["scan_configuration"] = {}

    # ---- controller
    out["p_gain"], out["i_gain"], out["d_gain"] = _gains(meta, "z_ctrl_pid_gains")
    out["z_closed_loop_gains"] = _gains(meta, "z_ctrl_closed_loop_pid_gains")
    setpoint = _num(meta, "z_ctrl_setpoint_value")
    setpoint_unit = str(meta.get("z_ctrl_setpoint_unit", ""))
    setpoint_in_volt = setpoint is not None and setpoint_unit.lower().startswith("volt")
    out["setpoint_V"] = setpoint if setpoint_in_volt else None
    out["setpoint_unit"] = setpoint_unit or None
    out["z_controller_input_chain"] = _signal_chain(mappings, "ctrl_z_in")

    # ---- probe calibration; the volt -> nm factor of the error channel
    sens = _num(meta, "spm_probe_calibration_deflection_sensitivity")          # m/V
    sens_map = _mapping_factor(mappings, "normal_deflection", "deflection_voltage")
    sens_source = "group attribute spm_probe_calibration_deflection_sensitivity"
    if sens is None and sens_map is not None:
        sens, sens_source = sens_map, "calibration mapping normal_deflection -> deflection_voltage"
    if sens is not None and not sens > 0:
        sens = None
    out["deflection_sensitivity_nm_per_V"] = None if sens is None else sens * 1e9
    out["deflection_sensitivity_matches_calibration_group"] = (
        None if sens is None or sens_map is None else bool(math.isclose(sens, sens_map, rel_tol=1e-9)))
    out["deflection_sensitivity_chi_nominal"] = _num(meta, "spm_probe_nominal_deflection_sensitivity_chi")
    out["spring_constant_N_per_m"] = _num(meta, "spm_probe_calibration_spring_constant")
    out["resonance_frequency_hz"] = _num(meta, "spm_probe_calibration_resonance_frequency")
    out["q_factor"] = _num(meta, "spm_probe_calibration_q_factor")
    out["probe_model"] = meta.get("spm_probe_model_name")
    r_tip = _num(meta, "spm_probe_nominal_tip_radius")
    out["tip_radius_nominal_nm"] = None if r_tip is None else r_tip * 1e9
    out["setpoint_nm"] = None if sens is None or not setpoint_in_volt else setpoint * sens * 1e9

    if "error_trace" in out:
        if not setpoint_in_volt:
            raise ValueError(f"{path.name}: Z-controller setpoint missing or not in volt ({setpoint_unit!r})")
        for tag in ("trace", "retrace"):
            volt = out.pop(f"error_{tag}") - setpoint
            out[f"error_{tag}_V"] = volt
            if sens is not None:
                out[f"error_{tag}"] = volt * (sens * 1e9)
        if sens is not None:
            out["error_unit"] = "nm"
            out["error_unit_note"] = (
                "error = (Z-controller input ctrl_z_in - z_ctrl_setpoint_value) in V times the " + sens_source
                + f" ({sens * 1e9:.2f} nm/V), which is the file's own conversion of deflection voltage to "
                "cantilever deflection: nm of deflection (WaveMode amplitude reduction), not a verified height "
                "error.")
        else:
            out["error_unit"] = "V"
            out["error_unit_note"] = ("no deflection sensitivity in the file: error_trace and error_retrace "
                                      "are left out, only error_trace_V and error_retrace_V (V) are given.")

    # ---- WaveMode
    out["wavemode_frequency_hz"] = _num(meta, "wavemode_frequency")
    amp = _num(meta, "wavemode_amplitude_value")
    amp_in_volt = str(meta.get("wavemode_amplitude_unit", "")).lower().startswith("volt")
    out["wavemode_amplitude_V"] = amp if amp_in_volt else None
    amp_ok = amp is not None and amp_in_volt and sens is not None
    out["wavemode_amplitude_nm"] = amp * sens * 1e9 if amp_ok else None
    out["wavemode_excitation_amplitude_V"] = _num(meta, "wavemode_excitation_amplitude_value")
    lift = _num(meta, "wavemode_lift_height")
    out["wavemode_lift_height_nm"] = None if lift is None else lift * 1e9
    out["wavemode_average_periods"] = meta.get("wavemode_average_periods")
    out["wavemode_baseline_frequency_hz"] = _num(meta, "wavemode_baseline_frequency")
    out["wavemode_feedback_amplitude_position"] = _num(meta, "wavemode_feedback_amplitude_position")

    # ---- timing: the file has the line rate and an overscan number, no dwell time, no time stamps per line.
    # What supports the estimate in the Roughness silicon data (analysis of 2026-12-15, not repeated here):
    # consecutive files are 257.4-258.0 s apart (500 lines, so at most 0.516 s per line), and a narrow
    # interference line in the deflection channel (0.1736 cycles per pixel) advances from line to line as it
    # would for a line period of 1100 pixel dwells (ambiguous by multiples of 5.76 dwells), with about 50
    # dwells per turnaround.
    rate = out["line_rate_hz"]
    overscan = _num(meta, "scan_overscan")
    out["overscan_percent"] = overscan
    if rate is not None and rate > 0:
        out["time_per_line_s_nominal"] = 1.0 / rate
        out["pixel_dwell_s_max"] = 1.0 / (rate * 2 * nx)
        out["pixel_dwell_s_estimate"] = out["pixel_dwell_s_max"] / (1.0 + (overscan or 0.0) / 100.0)
    else:
        out["time_per_line_s_nominal"] = out["pixel_dwell_s_max"] = out["pixel_dwell_s_estimate"] = None
    wm_f, dwell = out["wavemode_frequency_hz"], out["pixel_dwell_s_estimate"]
    out["wavemode_cycles_per_pixel_estimate"] = None if wm_f is None or dwell is None else wm_f * dwell
    out["timing_note"] = (
        "Read from the file: scan_line_rate (lines per second) and scan_overscan (a bare number, taken as "
        "percent of the line length). Assumed: one line is trace plus retrace, and the overscan is travelled "
        "at the scan speed inside the line period, so pixel_dwell_s_estimate = 1 / (line_rate * 2 * nx * "
        "(1 + overscan/100)); pixel_dwell_s_max is the same without overscan. The file holds no dwell time "
        "and no per-line time stamps.")

    out["meta"] = meta
    out["calibration_mappings"] = mappings
    return out


# ---------------------------------------------------------------------------- statistics for the self-check

def plane_level(z: np.ndarray) -> np.ndarray:
    """Subtract the least-squares plane."""
    ny, nx = z.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    A = np.c_[np.ones(z.size), xx.ravel(), yy.ravel()]
    c, *_ = np.linalg.lstsq(A, z.ravel(), rcond=None)
    return z - (A @ c).reshape(z.shape)


def line_level(z: np.ndarray) -> np.ndarray:
    """Subtract each line's mean."""
    return z - z.mean(axis=1, keepdims=True)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))


def best_shift(a: np.ndarray, b: np.ndarray, max_shift: int = 10, crop: int = 20) -> tuple[float, int]:
    """(correlation, shift) of the integer fast-axis shift of `b` that fits `a` best (columns rolled, the
    outer `crop` columns ignored)."""
    best = (-2.0, 0)
    ac = a[:, crop:-crop]
    for s in range(-max_shift, max_shift + 1):
        r = _corr(ac, np.roll(b, s, axis=1)[:, crop:-crop])
        if r > best[0]:
            best = (r, s)
    return best


def file_stats(d: dict, crop: int = 20) -> dict:
    """Roughness and repeatability numbers of one loaded file, computed as in the first exploration of the
    dataset: Sq after plane and per-line mean removal (trace), trace/retrace difference after the best integer
    shift."""
    tf = line_level(plane_level(d["height_trace"]))
    tb = line_level(plane_level(d["height_retrace"]))
    r, s = best_shift(tf, tb, crop=crop)
    diff = (tf - np.roll(tb, s, axis=1))[:, crop:-crop]
    diff = diff - diff.mean(axis=1, keepdims=True)
    st = {"sq_nm": float(tf.std()), "tr_shift_px": int(s), "tr_corr": float(r),
          "tr_corr_flipped": _corr(tf[:, crop:-crop], tb[:, ::-1][:, crop:-crop]),
          "tr_diff_rms_pm": float(diff.std()) * 1e3}
    st["tr_sigma_pm"] = st["tr_diff_rms_pm"] / math.sqrt(2.0)
    if "error_trace_V" in d:
        st["err_rms_mV"] = float(d["error_trace_V"].std()) * 1e3
        st["err_mean_mV"] = float(d["error_trace_V"].mean()) * 1e3
        # sign and column order: the error follows the height slope along the direction of motion
        slope_t = d["height_trace"][:, 2:] - d["height_trace"][:, :-2]
        slope_r = d["height_retrace"][:, 2:] - d["height_retrace"][:, :-2]
        st["err_slope_corr_trace"] = _corr(line_level(d["error_trace_V"])[:, 1:-1], slope_t)
        st["err_slope_corr_retrace"] = _corr(line_level(d["error_retrace_V"])[:, 1:-1], slope_r)
    if "error_trace" in d:
        st["err_rms_nm"] = float(d["error_trace"].std())
    if "xsensor_trace" in d and "ysensor_trace" in d:
        cols = np.arange(d["nx"])
        rows = np.arange(d["ny"])
        fx = np.polyfit(cols, d["xsensor_trace"].mean(axis=0), 1)[0]
        fy = np.polyfit(cols, d["ysensor_trace"].mean(axis=0), 1)[0]
        sx = np.polyfit(rows, d["xsensor_trace"].mean(axis=1), 1)[0]
        sy = np.polyfit(rows, d["ysensor_trace"].mean(axis=1), 1)[0]
        st["sensor_fast_step_nm"] = float(math.hypot(fx, fy))
        st["sensor_slow_step_nm"] = float(math.hypot(sx, sy))
        st["sensor_fast_angle_deg"] = float(math.degrees(math.atan2(fy, fx)))
        st["sensor_slow_angle_deg"] = float(math.degrees(math.atan2(sy, sx)))
        u = d["xsensor_trace"] * fx + d["ysensor_trace"] * fy
        ub = d["xsensor_retrace"] * fx + d["ysensor_retrace"] * fy
        st["sensor_trace_retrace_offset_nm"] = float((u - ub).mean() / math.hypot(fx, fy))
    if "zsensor_trace" in d:
        # within lines only: the raw images are dominated by tilt and slow drift, which differ between the two
        zs, ht = line_level(d["zsensor_trace"]), line_level(d["height_trace"])
        st["zsensor_height_corr"] = _corr(zs, ht)
        st["zsensor_height_slope"] = float((zs * ht).sum() / (ht * ht).sum())
    return st


# -------------------------------------------------------------------------------------------- self-check

# From the first exploration (si_stats.csv, 2026-12-15):
# Sq_nm, tr_shift_px, tr_diff_rms_pm, err_rms_mV, err_rms_nm
_REFERENCE = {
    "Albert_A_1": (0.1811162558482099, 3, 101.9377145237101, 0.6075949856482792, 0.22691661715282732),
    "Albert_B_3": (0.18280836660310568, 3, 108.5218245268775, 0.6075237433977371, 0.2268900105302033),
    "Bob_A_1": (0.1730208421650392, 2, 80.10658344181624, 0.6790298044418046, 0.19570651147704493),
    "Bob_C_22": (0.1747778591848216, 2, 86.68508150735362, 0.7103173537577178, 0.20472404957217602),
    "Clara_A_1": (0.19027509353011557, 2, 109.06161178109609, 0.8483007377378351, 0.17128866569757994),
    "Clara_C_8": (0.1960195438136396, 2, 103.27079579824085, 0.8727486425382337, 0.17622518031564918),
    "Diana_B_3": (0.2232105029351239, 1, 84.54368008237752, 1.1318786634348772, 0.2018886020870326),
    "Diana_C_8": (0.2243683143820689, 1, 90.28789766028346, 1.162874968706765, 0.20741728722207525),
}
_REF_TOL = 0.02
_EXPECT_FILES = 40
_EXPECT_SHAPE = (500, 500)
_EXPECT_PIXEL_NM = 2.0
_EXPECT_LINE_RATE_HZ = 2.0
_IMAGE_KEYS = tuple(f"{c}_{t}" for c in DEFAULT_CHANNELS for t in ("trace", "retrace")) + (
    "error_trace_V", "error_retrace_V")


def _check_file(d: dict, st: dict) -> list[str]:
    """Problems found in one loaded file (empty list = fine)."""
    bad = []
    for k in _IMAGE_KEYS:
        a = d.get(k)
        if a is None:
            bad.append(f"{k} missing")
        elif a.shape != _EXPECT_SHAPE or a.dtype != np.float64:
            bad.append(f"{k}: shape {a.shape}, dtype {a.dtype}")
        elif not np.isfinite(a).all():
            bad.append(f"{k}: non-finite values")
    if bad:
        return bad
    if not math.isclose(d["pixel_size_nm"], _EXPECT_PIXEL_NM, rel_tol=1e-9):
        bad.append(f"pixel size {d['pixel_size_nm']} nm")
    if not math.isclose(d["pixel_size_y_nm"], _EXPECT_PIXEL_NM, rel_tol=1e-9):
        bad.append(f"line spacing {d['pixel_size_y_nm']} nm")
    if d["line_rate_hz"] != _EXPECT_LINE_RATE_HZ:
        bad.append(f"line rate {d['line_rate_hz']} Hz")
    if d["session"] is None or d["number"] is None:
        bad.append("file name not <session>_<letter>_<number>")
    if d["operating_mode"] != "wavemode" or d["wavemode_frequency_hz"] != 10000.0:
        bad.append(f"mode {d['operating_mode']!r}, WaveMode frequency {d['wavemode_frequency_hz']}")
    if d["error_unit"] != "nm" or d["deflection_sensitivity_matches_calibration_group"] is not True:
        bad.append("deflection sensitivity missing or different from the calibration group")
    elif not np.allclose(d["error_trace"], d["error_trace_V"] * d["deflection_sensitivity_nm_per_V"],
                         rtol=1e-12):
        bad.append("error in nm is not error in V times the sensitivity")
    if d["z_controller_input_chain"][:2] != ["ctrl_z_in", "wavemode_amplitude_reduction"]:
        bad.append(f"unexpected Z-controller input chain {d['z_controller_input_chain'][:3]}")
    # height: nm scale, trace and retrace show the same surface in the same column order
    for tag in ("trace", "retrace"):
        if not 0.05 < line_level(plane_level(d[f"height_{tag}"])).std() < 1.0:
            bad.append(f"height_{tag}: levelled rms outside 0.05..1 nm")
    if not 0.05 < st["sq_nm"] < 1.0:
        bad.append(f"Sq {st['sq_nm']:.3f} nm")
    if st["tr_corr"] < 0.7:
        bad.append(f"trace/retrace correlation {st['tr_corr']:.2f}")
    if abs(st["tr_corr_flipped"]) > 0.3:
        bad.append(f"retrace correlates when flipped ({st['tr_corr_flipped']:.2f})")
    if not 0 <= st["tr_shift_px"] <= 5:
        bad.append(f"trace/retrace shift {st['tr_shift_px']} px")
    if abs(float(d["height_trace"].mean() - d["height_retrace"].mean())) > 2.0:
        bad.append("trace and retrace mean heights differ by more than 2 nm")
    # error: zero mean within a few percent of its rms, sign and time direction as documented
    if abs(st["err_mean_mV"]) > 0.1 * st["err_rms_mV"]:
        bad.append(f"error mean {st['err_mean_mV']:.3f} mV against rms {st['err_rms_mV']:.3f} mV")
    if st["err_slope_corr_trace"] < 0.8 or st["err_slope_corr_retrace"] > -0.8:
        bad.append(f"error against height slope: {st['err_slope_corr_trace']:.2f} (trace), "
                   f"{st['err_slope_corr_retrace']:.2f} (retrace)")
    # position sensors: pixel pitch, scan angle, trace and retrace at the same places, Z sensor follows height
    if abs(st["sensor_fast_step_nm"] / d["pixel_size_nm"] - 1) > 0.01:
        bad.append(f"X/Y sensors give {st['sensor_fast_step_nm']:.3f} nm per pixel")
    if abs(st["sensor_slow_step_nm"] / d["pixel_size_y_nm"] - 1) > 0.01:
        bad.append(f"X/Y sensors give {st['sensor_slow_step_nm']:.3f} nm per line")
    if abs(abs(st["sensor_fast_angle_deg"]) - abs(d["scan_angle_deg"])) > 1.0:
        bad.append(f"fast axis at {st['sensor_fast_angle_deg']:.1f} deg in sensor coordinates")
    if abs(st["sensor_trace_retrace_offset_nm"]) > 0.5:
        bad.append(f"trace and retrace positions differ by {st['sensor_trace_retrace_offset_nm']:.2f} nm")
    if st["zsensor_height_corr"] < 0.75 or not 0.4 < st["zsensor_height_slope"] < 1.2:
        bad.append(f"Z sensor against height within lines: correlation {st['zsensor_height_corr']:.3f}, "
                   f"slope {st['zsensor_height_slope']:.2f}")
    # the reference values of the first exploration
    ref = _REFERENCE.get(d["name"])
    if ref is not None:
        got = (st["sq_nm"], st["tr_shift_px"], st["tr_diff_rms_pm"], st["err_rms_mV"], st["err_rms_nm"])
        labels = ("Sq", "shift", "trace/retrace difference", "error rms mV", "error rms nm")
        for label, g, r in zip(labels, got, ref):
            if (g != r) if label == "shift" else (abs(g / r - 1) > _REF_TOL):
                bad.append(f"{label}: {g:.6g} against reference {r:.6g}")
    return bad


def _runs(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    """Group per-file rows by session; a session with a gap in the numbering is split into its runs."""
    groups: list[tuple[str, list[dict]]] = []
    for session in sorted({r["session"] for r in rows}):
        part = sorted((r for r in rows if r["session"] == session), key=lambda r: r["number"])
        runs, cur = [], [part[0]]
        for r in part[1:]:
            if r["number"] != cur[-1]["number"] + 1:
                runs.append(cur)
                cur = []
            cur.append(r)
        runs.append(cur)
        for run in runs:
            label = session if len(runs) == 1 else f"{session} {run[0]['number']}-{run[-1]['number']}"
            groups.append((label, run))
    return groups


def _span(rows: list[dict], key: str, fmt: str) -> str:
    v = [r[key] for r in rows]
    lo, hi = format(min(v), fmt), format(max(v), fmt)
    return lo if lo == hi else f"{lo}-{hi}"


def self_check(data_dir, verbose: bool = False) -> bool:
    t0 = time.perf_counter()
    files = list_files(data_dir)
    ok = True
    if len(files) != _EXPECT_FILES:
        print(f"FAIL: {len(files)} .nhf files in the folder, expected {_EXPECT_FILES}")
        ok = False
    rows, seen_ref = [], set()
    for p in files:
        d = load_nhf(p)
        st = file_stats(d) if all(k in d for k in ("height_trace", "height_retrace")) else {}
        problems = _check_file(d, st) if st else ["height channel missing"]
        if d["name"] in _REFERENCE and not problems:
            seen_ref.add(d["name"])
        for msg in problems:
            print(f"FAIL {p.name}: {msg}")
            ok = False
        row = {"name": d["name"], "session": d["session"] or "?", "number": d["number"] or 0, **st}
        for k in ("item_name", "timestamp", "setpoint_V", "setpoint_nm", "deflection_sensitivity_nm_per_V",
                  "wavemode_amplitude_V", "wavemode_amplitude_nm", "spring_constant_N_per_m", "overscan_percent",
                  "pixel_dwell_s_estimate", "wavemode_cycles_per_pixel_estimate", "i_gain"):
            row[k] = d[k]
        rows.append(row)
        if verbose and st:
            print(f"{d['name']:<12} item {d['item_name']} {d['timestamp']}  Sq {st['sq_nm'] * 1e3:6.1f} pm  shift "
                  f"{st['tr_shift_px']} px  corr {st['tr_corr']:.3f} (flipped {st['tr_corr_flipped']:+.3f})  diff "
                  f"{st['tr_diff_rms_pm']:6.1f} pm  err {st['err_rms_mV']:.3f} mV = {st['err_rms_nm']:.3f} nm  "
                  f"err/slope {st['err_slope_corr_trace']:+.3f} {st['err_slope_corr_retrace']:+.3f}  sensors "
                  f"{st['sensor_fast_step_nm']:.3f} nm/px at {st['sensor_fast_angle_deg']:+.2f} deg, t/r offset "
                  f"{st['sensor_trace_retrace_offset_nm']:+.3f} nm  zsensor/height corr "
                  f"{st['zsensor_height_corr']:.3f} slope {st['zsensor_height_slope']:.3f}")
        del d
    missing = sorted(set(_REFERENCE) - seen_ref)
    if missing:
        print(f"FAIL: reference files not confirmed: {', '.join(missing)}")
        ok = False
    names = [r["name"] for r in rows]
    if names != [p.stem for p in files] or len(set(names)) != len(names):
        print("FAIL: file order")
        ok = False
    complete = [r for r in rows if r["session"] != "?"
                and all(k in r for k in ("sq_nm", "err_rms_nm", "zsensor_height_slope"))
                and None not in (r["setpoint_V"], r["setpoint_nm"], r["wavemode_amplitude_nm"], r["pixel_dwell_s_estimate"])]
    if complete:
        head = (f"{'session':<10} {'n':>2}  {'Sq pm':>9}  {'t/r sigma pm':>12}  {'error rms mV':>12}  "
                f"{'error rms nm':>12}  {'setpoint mV':>11}  {'sens nm/V':>9}  {'setpoint nm':>11}  {'WM ampl nm':>10}  "
                f"{'zsens/height':>12}")
        print(head)
        for label, run in _runs(complete):
            sq = [{"v": r["sq_nm"] * 1e3} for r in run]
            print(f"{label:<10} {len(run):>2}  {_span(sq, 'v', '.0f'):>9}  {_span(run, 'tr_sigma_pm', '.0f'):>12}  "
                  f"{_span(run, 'err_rms_mV', '.2f'):>12}  {_span(run, 'err_rms_nm', '.3f'):>12}  "
                  f"{run[0]['setpoint_V'] * 1e3:>11.3f}  {run[0]['deflection_sensitivity_nm_per_V']:>9.1f}  "
                  f"{run[0]['setpoint_nm']:>11.3f}  {_span(run, 'wavemode_amplitude_nm', '.1f'):>10}  "
                  f"{_span(run, 'zsensor_height_slope', '.2f'):>12}")
        r0 = complete[0]
        print("t/r sigma = trace-retrace difference rms / sqrt(2) after the best integer shift; error rms of the trace, "
              "in nm of deflection; zsens/height = Z sensor per topography within lines (regression slope).")
        print(f"Timing (inferred, see timing_note): overscan {r0['overscan_percent']:g} %, pixel dwell about "
              f"{r0['pixel_dwell_s_estimate'] * 1e3:.4f} ms, {r0['wavemode_cycles_per_pixel_estimate']:.2f} WaveMode "
              f"cycles per pixel.")
    print(f"{len(files)} files, {len(seen_ref)} of {len(_REFERENCE)} reference files within {_REF_TOL:.0%}, "
          f"{time.perf_counter() - t0:.1f} s")
    print("all checks passed" if ok else "CHECKS FAILED")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Self-check of the Nanosurf .nhf loader on the Roughness silicon data.")
    ap.add_argument("--data", default=None, help=f"folder with the .nhf files (default: environment variable {ENV_VAR})")
    ap.add_argument("--verbose", action="store_true", help="print one line per file")
    args = ap.parse_args(argv)
    data = args.data or os.environ.get(ENV_VAR)
    if not data:
        print("skipped: no data folder")
        return 0
    if not Path(data).is_dir():
        print(f"FAIL: data folder not found: {data}")
        return 1
    return 0 if self_check(data, verbose=args.verbose) else 1


if __name__ == "__main__":
    sys.exit(main())
