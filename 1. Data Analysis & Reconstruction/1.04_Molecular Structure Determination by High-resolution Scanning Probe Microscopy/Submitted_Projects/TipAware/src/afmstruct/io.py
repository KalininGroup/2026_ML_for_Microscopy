"""Reading of GXSM images (classic NetCDF3, `.nc`) of the Murchison HR-AFM dataset.

Format checked on the real files in phase 1:
- `FloatField` (time, value, dimy, dimx) stores raw data; the physical value is
  `FloatField * dz`, with the unit given in the `unit` attribute of `FloatField`
  (the `var_units_hint` attribute says so: "multiply by dz-unit").
- `dimx`, `dimy`: pixel positions in Å without offset; `offsetx/offsety` in Å.
- PLL metadata (Red Pitaya PAC-PLL) in the `JSON_RedPACPALL_*` variables.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

# Nombre de archivo: Cu111-Ar5x-<scan>-[M-]Xp-<canal>.nc ; M = barrido "Minus"? no se supone: se guarda tal cual.
_NAME_RE = re.compile(r"^(?P<prefix>.+?)-(?P<scan>\d{3,})-(?P<rest>.+)\.nc$")
# Datos de BNL Box (2026): el número de barrido va pegado al nombre, p. ej. Au111-clean+1zp-HPc078-Xp-McBSP-Freq.nc
_NAME_RE2 = re.compile(r"^(?P<prefix>.+?)(?P<scan>\d{3,})-(?P<rest>(?:M-)?Xp-.+)\.nc$")

# Metadatos escalares que se extraen (nombre en el archivo -> nombre limpio con unidad).
_SCALARS = {
    "rangex": "range_x_A",
    "rangey": "range_y_A",
    "dx": "dx_A",
    "dy": "dy_A",
    "offsetx": "offset_x_A",
    "offsety": "offset_y_A",
    "alpha": "rotation_deg",
    "sranger_mk2_hwi_bias": "bias_V",
    "sranger_mk2_hwi_z_setpoint": "z_setpoint_A",
    "sranger_mk2_hwi_mix0_set_point": "current_setpoint_nA",
    "JSON_RedPACPALL_FREQUENCY_CENTER": "f0_center_Hz",
    "JSON_RedPACPALL_DDS_FREQ_MONITOR": "f_dds_monitor_Hz",
    "JSON_RedPACPALL_AMPLITUDE_FB_SETPOINT": "amplitude_setpoint_rawunits",
    "JSON_RedPACPALL_AMPLITUDE_CONTROLLER": "amplitude_controller_on",
    "JSON_RedPACPALL_DFREQ_CONTROLLER": "dfreq_controller_on",
    "JSON_RedPACPALL_DFREQ_FB_SETPOINT": "dfreq_setpoint_Hz",
    "JSON_RedPACPALL_VOLUME_MONITOR": "amplitude_monitor_rawunits",
    "JSON_RedPACPALL_EXEC_MONITOR": "exec_monitor_rawunits",
    "JSON_RedPACPALL_DFREQ_MONITOR": "dfreq_monitor_Hz",
    "JSON_RedPACPALL_PHASE_FB_SETPOINT": "phase_setpoint_deg",
    "sranger_mk2_hwi_z_servo_CP": "z_servo_CP",
    "sranger_mk2_hwi_z_servo_CI": "z_servo_CI",
    "sranger_mk2_hwi_slope_x": "slope_x",
    "sranger_mk2_hwi_slope_y": "slope_y",
    "sranger_mk2_hwi_scan_speed_x": "scan_speed_A_per_s",
    "opt_zpiezo_av": "z_piezo_A_per_V",
    "time": "scan_time_s",
    "t_start": "t_start_unix",
    "t_end": "t_end_unix",
}


@dataclass
class GxsmImage:
    path: Path
    data: np.ndarray  # (ny, nx) en unidades físicas `unit`
    unit: str
    label: str
    x_A: np.ndarray
    y_A: np.ndarray
    meta: dict = field(default_factory=dict)


def _s(b) -> str:
    return b.decode(errors="ignore").strip("\x00 ") if isinstance(b, bytes) else str(b)


def parse_name(path: str | Path) -> dict:
    """Separa número de barrido y canal a partir del nombre de archivo."""
    name = Path(path).name
    m = _NAME_RE.match(name) or _NAME_RE2.match(name)
    if not m:
        return {"scan": None, "channel": None, "prefix": None, "stem": None}
    rest = m["rest"]
    stem = name[: name.index("-" + rest)]            # todo lo anterior al canal: «Cu111-Ar5x-600», «Au111-COR-TOAT182»
    return {"prefix": m["prefix"], "scan": int(m["scan"]), "channel": rest, "stem": stem}


def read_gxsm(path: str | Path, load_data: bool = True) -> GxsmImage:
    """Lee un `.nc` de GXSM. Devuelve datos en unidades físicas y metadatos con unidades."""
    path = Path(path)
    with netcdf_file(path, "r", mmap=False) as f:
        v = f.variables
        ff = v["FloatField"]
        unit = _s(ff._attributes.get("unit", b""))
        label = _s(ff._attributes.get("ZLabel", b""))
        dz = float(v["dz"].data)
        data = None
        if load_data:
            raw = np.array(ff.data, dtype=np.float64)
            # (time, value, ny, nx): las imágenes de este dataset tienen time=value=1
            data = raw[0, 0] * dz if raw.ndim == 4 else raw * dz
        meta = {"dz_scale": dz, "n_time": ff.shape[0], "n_value": ff.shape[1],
                "ny": ff.shape[-2], "nx": ff.shape[-1]}
        for k, name in _SCALARS.items():
            if k in v:
                meta[name] = float(np.asarray(v[k].data).ravel()[0])
        for k in ("dateofscan", "username", "title", "comment", "basename"):
            if k in v:
                meta[k] = _s(v[k].data.tobytes())
        if "spm_scancontrol" in v:
            meta["scan_direction"] = _s(v["spm_scancontrol"].data.tobytes())
        x = np.array(v["dimx"].data, dtype=float)
        y = np.array(v["dimy"].data, dtype=float)
    meta.update(parse_name(path))
    return GxsmImage(path=path, data=data, unit=unit, label=label, x_A=x, y_A=y, meta=meta)
