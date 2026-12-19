"""Small wrapper around NSFopen for Nanosurf .nhf (Nanosurf Studio, HDF5 container).

All values returned here are in the physical units reported by NSFopen:
images in metres for Topography / Position channels, volts for deflection;
WaveMode NMA force in newtons (interaction [V] * sensitivity [m/V] * k [N/m]),
z in metres, time in seconds.
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Iterator

import h5py
import numpy as np

try:
    from NSFopen.read import read as _nsf_read
except Exception as exc:  # pragma: no cover - import error message is clearer this way
    raise ImportError(
        "NSFopen is required (pip install NSFopen==2.5.1); see shared/afm_nhf_io/requirements.txt"
    ) from exc

NHF_MAGIC = b"\x89HDF\r\n\x1a\n"


class NHFError(RuntimeError):
    """Raised when an NHF file cannot be opened or lacks the requested content."""


def _plain(value: Any) -> Any:
    """Convert numpy / bytes scalars and small arrays to JSON-friendly Python values."""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.size <= 64:
            return value.tolist()
        return f"<array shape={value.shape} dtype={value.dtype}>"
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    try:
        json.dumps(value)
        return value
    except Exception:
        return str(value)


def metadata_summary(path: str | pathlib.Path) -> dict:
    """Read file-level and acquisition metadata cheaply (attributes only, no data arrays)."""
    path = pathlib.Path(path)
    with open(path, "rb") as fh:
        magic = fh.read(8)
    out: dict[str, Any] = {"path": str(path), "name": path.name, "bytes": path.stat().st_size,
                           "hdf5_signature": magic == NHF_MAGIC}
    with h5py.File(path, "r") as h5:
        out["created"] = _plain(h5.attrs.get("created"))
        out["modified"] = _plain(h5.attrs.get("modified"))
        out["nsf_file_version"] = [_plain(h5.attrs.get("nsf_file_version_major")),
                                   _plain(h5.attrs.get("nsf_file_version_minor"))]
        measurements = []
        for gname, grp in h5.items():
            if not isinstance(grp, h5py.Group):
                continue
            gtype = _plain(grp.attrs.get("group_type", ""))
            if gtype in ("calibration", "analysis"):
                continue
            attrs = {k: _plain(v) for k, v in grp.attrs.items() if k != "scan_configuration"}
            segs = []
            for sg in grp.values():
                if isinstance(sg, h5py.Group):
                    chans = []
                    for ds in sg.values():
                        if isinstance(ds, h5py.Dataset):
                            nm = ds.attrs.get("signal_name", ds.attrs.get("name", ds.name))
                            chans.append({"name": _plain(nm), "shape": list(ds.shape),
                                          "dtype": str(ds.dtype),
                                          "kind": _plain(ds.attrs.get("signal_data_source", ""))})
                    segs.append({"group": sg.name.split("/")[-1],
                                 "attrs": {k: _plain(v) for k, v in sg.attrs.items()},
                                 "channels": chans})
            measurements.append({"group": gname, "group_type": gtype, "attrs": attrs, "segments": segs})
    out["measurements"] = measurements
    return out


@dataclass
class ImageData:
    """A line-based NHF image measurement in physical units.

    forward/backward map channel name -> 2-D float64 array (rows, columns).
    Rows follow the NSFopen convention: row 0 is the bottom line for an upward scan.
    """

    path: str
    measurement: str
    forward: dict[str, np.ndarray]
    backward: dict[str, np.ndarray]
    units: dict[str, str]
    shape: tuple[int, int]
    params: dict[str, Any] = field(default_factory=dict)
    origin: str = "NSFopen==2.5.1"

    @property
    def channels(self) -> list[str]:
        return sorted(set(self.forward) | set(self.backward))

    def channel(self, name: str, direction: str = "Forward") -> np.ndarray:
        d = self.forward if direction.lower().startswith("f") else self.backward
        if name not in d:
            raise KeyError(f"{name!r} not in {direction}; available: {sorted(d)}")
        return d[name]


def _series_to_dict(param: Any) -> dict[str, Any]:
    if param is None or not hasattr(param, "items"):
        return {}
    return {str(k): _plain(v) for k, v in param.items()}


def load_image(path: str | pathlib.Path, measurement: str | None = None) -> ImageData:
    """Load all line-based image channels of an NHF file in physical units.

    Uses NSFopen.read; the file is closed before returning, so arrays are detached copies.
    """
    path = str(pathlib.Path(path))
    try:
        obj = _nsf_read(path)
    except Exception as exc:
        raise NHFError(f"NSFopen could not open {path}: {exc}") from exc
    try:
        data = obj.data
        if data is None:
            raise NHFError(f"{path}: NSFopen returned no image data")
        forward: dict[str, np.ndarray] = {}
        backward: dict[str, np.ndarray] = {}
        units: dict[str, str] = {}
        for key in data.index:
            if not (isinstance(key, tuple) and len(key) == 3 and key[0] == "Image"):
                continue
            kind, direction, channel = key
            arr = np.asarray(data[key], dtype=np.float64)
            if arr.ndim != 2:
                raise NHFError(f"{path}: channel {key} has shape {arr.shape}, expected 2-D image")
            if direction == "Forward":
                forward[channel] = arr.copy()
            elif direction == "Backward":
                backward[channel] = arr.copy()
            units[channel] = obj.units.get(key, "")
        if not forward and not backward:
            raise NHFError(f"{path}: no Image Forward/Backward channels found; not a line-based image")
        shapes = {a.shape for a in list(forward.values()) + list(backward.values())}
        if len(shapes) != 1:
            raise NHFError(f"{path}: image channels have inconsistent shapes {sorted(shapes)}")
        params = _series_to_dict(getattr(obj, "param", None))
        return ImageData(path=path, measurement=str(params.get("measurement_name", "")),
                         forward=forward, backward=backward, units=units,
                         shape=tuple(shapes)[0], params=params)
    finally:
        try:
            obj.close()
        except Exception:
            pass


@dataclass
class NMAMetadata:
    path: str
    measurement: str
    shape: tuple[int, int]  # (rows, cols)
    size_m: tuple[float, float]  # x, y scan size in metres
    samples: int  # samples per wave period (per force curve)
    n_points: int  # curves per scan direction (ny*nx when complete)
    scans: list[str]
    sampling_rate_hz: float
    frequency_hz: float
    sensitivity_m_per_v: float
    spring_constant_n_per_m: float
    time_shift_s: float
    amplitude_correction: float
    turn_index: int  # sample of closest approach
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def time_s(self) -> np.ndarray:
        return np.arange(self.samples) / self.sampling_rate_hz


class NMAFile:
    """Lazy access to calibrated WaveMode NMA force curves of one NHF file.

    Usage:
        with open_nma(path) as f:
            print(f.meta.shape, f.meta.samples)
            blk = f.block(0, 256, scan="Forward")
            blk["force"].shape  # (256, 166) newtons
    Only the requested block is read from disk; the 686 MB files open in well under a second.
    """

    def __init__(self, path: str | pathlib.Path):
        self.path = str(pathlib.Path(path))
        try:
            self._obj = _nsf_read(self.path)
        except Exception as exc:
            raise NHFError(f"NSFopen could not open {self.path}: {exc}") from exc
        nma = getattr(self._obj, "nma", None)
        if nma is None:
            try:
                self._obj.close()
            finally:
                pass
            raise NHFError(f"{self.path}: no WaveMode NMA curves found (not a wavemode_nma file)")
        self._nma = nma
        z, turn = nma.z_wave()
        self._z = np.asarray(z, dtype=np.float64)
        params = _series_to_dict(getattr(self._obj, "param", None))
        self.meta = NMAMetadata(
            path=self.path,
            measurement=str(params.get("measurement_name", "")),
            shape=tuple(int(v) for v in nma.shape),
            size_m=(float(nma.size[0]), float(nma.size[1])),
            samples=int(nma.samples),
            n_points=int(nma.n_points),
            scans=[str(s) for s in nma.scans],
            sampling_rate_hz=float(nma.sampling_rate),
            frequency_hz=float(nma.frequency),
            sensitivity_m_per_v=float(nma.sensitivity),
            spring_constant_n_per_m=float(nma.spring_constant),
            time_shift_s=float(nma.time_shift),
            amplitude_correction=float(nma.amplitude_correction),
            turn_index=int(turn),
            params=params,
        )

    def __enter__(self) -> "NMAFile":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_obj", None) is not None:
            try:
                self._obj.close()
            finally:
                self._obj = None

    def _resolve_scan(self, scan: str) -> str:
        matches = [s for s in self.meta.scans if s.lower() == str(scan).lower()]
        if not matches:
            raise ValueError(f"scan {scan!r} not in {self.meta.scans}")
        return matches[0]

    def block(self, first: int, stop: int, scan: str = "Forward") -> dict[str, np.ndarray]:
        """Calibrated curves for pixels first..stop-1 as a dict of arrays.

        force: (n, samples) N; deflection: (n, samples) V; interaction: (n, samples) V;
        z: (samples,) m; time: (samples,) s.  Each row is one wave period (advance then retract,
        split at meta.turn_index).
        """
        scan = self._resolve_scan(scan)
        first, stop = int(first), int(stop)
        if not (0 <= first < stop <= self.meta.n_points):
            raise IndexError(f"block [{first}, {stop}) outside 0..{self.meta.n_points}")
        interaction = np.asarray(self._nma.interaction(first, stop, scan), dtype=np.float64)
        deflection = np.asarray(self._nma.deflection(first, stop, scan), dtype=np.float64)
        force = interaction * self.meta.sensitivity_m_per_v * self.meta.spring_constant_n_per_m
        z = np.broadcast_to(self._z, (stop - first, self.meta.samples)).copy()
        return {"force": force, "deflection": deflection, "interaction": interaction,
                "z": z, "time": np.broadcast_to(self.meta.time_s, (stop - first, self.meta.samples)).copy()}

    def iter_blocks(self, block: int = 2048, scan: str = "Forward") -> Iterator[dict[str, np.ndarray]]:
        """Yield successive blocks covering all curves of one scan direction."""
        for first in range(0, self.meta.n_points, block):
            yield self.block(first, min(first + block, self.meta.n_points), scan)

    def curve(self, point: int | tuple[int, int], scan: str = "Forward") -> dict[str, Any]:
        """One calibrated curve with its time, z, and closest-approach index."""
        n = point if isinstance(point, int) else int(point[0]) * self.meta.shape[1] + int(point[1])
        b = self.block(n, n + 1, scan)
        return {"time": b["time"][0], "z": b["z"][0], "force": b["force"][0],
                "deflection": b["deflection"][0], "interaction": b["interaction"][0],
                "turn": self.meta.turn_index, "scan": scan, "point": n}


def open_nma(path: str | pathlib.Path) -> NMAFile:
    return NMAFile(path)


def inspect_nhf(path: str | pathlib.Path) -> dict:
    """Metadata plus a structural check of the file using both usable readers."""
    meta = metadata_summary(path)
    try:
        with h5py.File(path, "r") as h5:
            cal = [g for g in h5.values() if isinstance(g, h5py.Group)
                   and str(g.attrs.get("group_type", "")) == "calibration"]
            meta["calibration_groups"] = len(cal)
            meta["calibration_nodes"] = [len(g) for g in cal]
    except Exception as exc:
        meta["h5_error"] = str(exc)
    return meta


def official_reader_crosscheck(path: str | pathlib.Path, channel_index: int | None = None) -> dict:
    """Compare NSFopen's default calibrated channel with Nanosurf's official NHFFileReader.

    Returns max absolute difference (same physical unit). Only one channel is checked.
    """
    path = str(pathlib.Path(path))
    from nanosurf.utils.io.nhf_reader import NHFFileReader

    obj = _nsf_read(path)
    try:
        if getattr(obj, "nma", None) is not None:
            return {"note": "crosscheck helper is for image channels; NMA curves are checked in tests separately"}
        keys = [k for k in obj.data.index if isinstance(k, tuple) and k[0] == "Image" and k[1] == "Forward"]
        if channel_index is None:
            names = [k[2] for k in keys]
            channel_index = 9 if len(names) > 9 else 0
        key = keys[channel_index]
        arr_nsf = np.asarray(obj.data[key], dtype=np.float64)
        ch_name = key[2]
    finally:
        obj.close()
    with NHFFileReader(path) as fr:
        m = fr.measurements[0]
        seg = m.segments[0]
        names = seg.channel_list()
        idx = names.index(ch_name)
        d = seg.read_channel(idx, as_matrix=False)
        d.read_data()
        arr_off = np.asarray(d.dataset, dtype=np.float64).reshape(arr_nsf.shape)
        unit = str(d.unit)
    diff = np.nanmax(np.abs(arr_off - arr_nsf))
    return {"channel": ch_name, "unit": unit, "shape": list(arr_nsf.shape),
            "max_abs_diff": float(diff), "agree": bool(diff == 0.0 or diff < 1e-15)}
