"""Validated input records in local CSV or numeric NPZ form."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from io import BytesIO
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from .protocol import Clock, CLOCK_TOLERANCE_S, PITCH_NM, Refusal, clock, require


META = ("profile", "program", "announcement_s", "pitch_nm", "release_s")
FIELDS = set(META) | {"survey_nm", "marker_address", "marker_time_s", "marker_nm",
                      "sensor_time_s", "sensor_K"}
MARKER_HEADER = ("visit", "address", "time_s", "height_nm")
SENSOR_HEADER = ("time_s", "top_left_K", "top_right_K", "bottom_left_K", "bottom_right_K")
MAX_FILE = 1024**2


def _keys(data, expected):
    missing, extra = set(expected)-set(data), set(data)-set(expected)
    require(not missing and not extra, f"Wrong fields. Missing {sorted(missing)}, unexpected {sorted(extra)}")


def _scalar(name, value):
    a = np.asarray(value)
    require(a.ndim == 0 and a.dtype.kind in "iufU", f"{name} must be a scalar")
    return a.item()


def _numeric(name, value, shape, integer=False):
    a = np.asarray(value)
    require(a.shape == shape, f"{name} must have shape {shape}, got {a.shape}")
    require(a.dtype.kind in ("iu" if integer else "iuf") and a.dtype.itemsize <= 8,
            f"{name} requires {'integer' if integer else 'real numeric'} values")
    require(np.isfinite(a).all(), f"{name} includes missing or nonfinite data")
    return a


@dataclass(frozen=True)
class Packet:
    plan: Clock
    survey: np.ndarray
    markers: tuple
    sensors: np.ndarray

    @property
    def looks(self):
        return len(self.markers)-1


def validate(data):
    """Require a complete look, exact membership and strictly causal sensor support."""
    _keys(data, FIELDS)
    plan = clock(*(_scalar(name, data[name]) for name in META[:3]))
    pitch = _scalar("pitch_nm", data["pitch_nm"])
    require(type(pitch) in (int, float) and abs(pitch-PITCH_NM) <= 1.e-8,
            "Marker pitch must be 22.4 nm in both axes")
    release = np.asarray(data["release_s"])
    require(release.shape in ((2,), (3,)), "Supply warm and one or two in-scan releases")
    _numeric("release_s", release, release.shape)
    n = len(release)
    expect = plan.releases[:n]
    require(np.array_equal(release, expect), f"Released times do not match {expect} seconds")
    survey = _numeric("survey_nm", data["survey_nm"], (31, 31))
    addresses = np.concatenate(plan.addresses[:n])
    ids = _numeric("marker_address", data["marker_address"], addresses.shape, integer=True)
    require(np.array_equal(ids, addresses), "Marker address order differs from this clock's paid route")
    stamps = np.concatenate([v.pixels for v in plan.visits[:n]])
    t = _numeric("marker_time_s", data["marker_time_s"], stamps.shape)
    require(np.max(np.abs(t-stamps)) <= CLOCK_TOLERANCE_S,
            "Marker timestamps differ from the schedule by more than 0.5 microseconds")
    marker = _numeric("marker_nm", data["marker_nm"], stamps.shape)
    end = expect[-1]
    ticks = _numeric("sensor_time_s", data["sensor_time_s"], (end,))
    require(np.array_equal(ticks, np.arange(end)),
            f"Thermometer times must be 0 through {end-1} s in order")
    sensor = _numeric("sensor_K", data["sensor_K"], (end, 4))
    cuts = np.cumsum([len(v) for v in plan.addresses[:n]])[:-1]
    values = tuple(np.array(row, dtype=float, copy=True) for row in np.split(marker, cuts))
    return Packet(plan, np.array(survey, dtype=float, copy=True), values,
                  np.array(sensor, dtype=float, copy=True, order="C"))


def prefix(data, looks):
    """Make a detached earlier record from a valid packet without predicting."""
    packet = validate(data)
    require(type(looks) is int and 1 <= looks <= packet.looks,
            "Cannot request an unreleased or nonexistent look")
    end = packet.plan.releases[looks]
    count = sum(len(x) for x in packet.markers[:looks+1])
    out = {}
    for name, value in data.items():
        a = np.asarray(value)
        if name == "release_s":
            a = a[:looks+1]
        elif name.startswith("marker_"):
            a = a[:count]
        elif name.startswith("sensor_"):
            a = a[:end]
        out[name] = a.item() if a.ndim == 0 else a.copy()
    return out


def _bounded(path):
    require(path.is_file() and path.stat().st_size <= MAX_FILE,
            f"Expected {path.name} to be a local file of at most 1 MiB")
    return path


def _npz(path):
    payload = _bounded(path).read_bytes()
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        members = archive.infolist()
        require(len(members) == len(FIELDS), "Wrong number of arrays or duplicate field")
        names = {v.filename for v in members}
        _keys(names, {key+".npy" for key in FIELDS})
        for info in members:
            require(info.file_size <= 128*1024, f"Oversized member {info.filename}")
            with archive.open(info) as f:
                version = np.lib.format.read_magic(f)
                require(version in ((1, 0), (2, 0)), "Expected standard NumPy NPY v1 or v2")
                header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                          else np.lib.format.read_array_header_2_0)
                shape, _, dtype = header(f)
                require(len(shape) <= 2 and all(0 <= k <= 1922 for k in shape)
                        and dtype.kind in "iufU" and f.tell()+math.prod(shape)*dtype.itemsize == info.file_size,
                        f"Invalid dimensions or type in {info.filename}")
    with np.load(BytesIO(payload), allow_pickle=False) as z:
        return {k: z[k] for k in sorted(FIELDS)}


def _csv_rows(path, cols, header=None):
    with _bounded(path).open(encoding="utf-8-sig", newline="") as f:
        stream = csv.reader(f, strict=True)
        if header is not None:
            require(next(stream, []) == list(header), f"Wrong header in {path.name}")
        rows = []
        for row in stream:
            require(len(row) == cols and all(v.strip() for v in row),
                    f"Expected {cols} populated fields in {path.name} line {stream.line_num}")
            rows.append(row)
        return rows


def _unique(items):
    require(len({k for k, v in items}) == len(items), "Repeated metadata key")
    return dict(items)


def _csv(folder):
    data = json.loads(_bounded(folder / "scan.json").read_text(encoding="utf-8"),
                      object_pairs_hook=_unique)
    require(type(data) is dict, "Expected a JSON object in scan.json")
    _keys(data, META)
    survey = _csv_rows(folder / "survey.csv", 31)
    marker = _csv_rows(folder / "marker.csv", 4, MARKER_HEADER)
    sensor = _csv_rows(folder / "sensors.csv", 5, SENSOR_HEADER)
    require(len(marker) in (1457, 1922), "Expected 961 warm samples, 496 first and optionally 465 second")
    epochs = np.repeat([0, 1, 2], [961, 496, 465])[:len(marker)]
    require(np.array_equal([int(a[0]) for a in marker], epochs), "Wrong visit order in marker.csv")
    data.update(survey_nm=np.array(survey, float), marker_address=np.array([int(a[1]) for a in marker]),
                marker_time_s=np.array([float(a[2]) for a in marker]),
                marker_nm=np.array([float(a[3]) for a in marker]),
                sensor_time_s=np.array([float(a[0]) for a in sensor]),
                sensor_K=np.array([a[1:] for a in sensor], float))
    return data


def load(path):
    """Read the fixed data fields without executing user or acquisition code."""
    p = Path(path)
    try:
        data = _csv(p) if p.is_dir() else _npz(p)
        validate(data)
        return data
    except Refusal:
        raise
    except (OSError, ValueError, TypeError, EOFError, OverflowError, csv.Error,
            RuntimeError, zipfile.BadZipFile) as error:
        raise Refusal(f"Cannot read the measurement packet. {error}") from error


def write_csv(folder, data):
    """Write a new CSV folder, retaining exact grid values and blank template slots."""
    p = Path(folder)
    p.mkdir(exist_ok=False)
    meta = {k: np.asarray(data[k]).tolist() for k in META}
    with (p / "scan.json").open("x", encoding="utf-8") as f:
        json.dump(meta, f, allow_nan=False, indent=2)
        f.write("\n")

    def write(name, rows):
        with (p / name).open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            for row in rows:
                writer.writerow(["" if isinstance(v, (float, np.floating)) and np.isnan(v)
                                 else v for v in row])

    write("survey.csv", data["survey_nm"])
    epochs = np.repeat([0, 1, 2], [961, 496, 465])[:len(data["marker_nm"])]
    write("marker.csv", [MARKER_HEADER, *zip(epochs, data["marker_address"], data["marker_time_s"],
                                           data["marker_nm"], strict=True)])
    write("sensors.csv", [SENSOR_HEADER, *((t, *s) for t, s in
                          zip(data["sensor_time_s"], data["sensor_K"], strict=True))])
