"""Local, read-only Bruker EC-SPM reader for Jülich DATA/PW9ZQQ v1.

No network access, extraction, implicit iteration or registration. A real
scan is accepted only if it matches the SHA-256 in the pinned manifest.
Only load explicitly approved files after the respective study freeze.
See README.md for the original guide and file-format references.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


MANIFEST = Path(__file__).with_name("manifest.tsv")
MANIFEST_SHA256 = "4a3a33c81b7ca525a5935cca4fd3a61527cfed245ac51898073f15f862863ed6"
NATIVE_BYTES = 1_653_824
HEADER_BYTES = 80_960
SHAPE = (256, 256)
_PLANE_BYTES = 4 * math.prod(SHAPE)
_END = b"\\*File list end"
_NUM = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_VOLT = re.compile(
    rf"V\s+\[(?P<sens>Sens\. [^]]+)\]\s+\((?P<lsb>{_NUM})\s+V/LSB\)"
    rf"\s+(?P<span>{_NUM})\s+V", re.I
)


@dataclass(frozen=True)
class Scan:
    file_id: int
    material: str
    role: str
    cycle: int | None
    filename: str
    sha256: str


@dataclass(frozen=True)
class Plane:
    name: str
    line: str
    direction: str
    offset: int
    length: int
    declared_bpp: int
    storage_bpp: int
    sensitivity_name: str
    voltage_per_count: float
    z_offset_v: float


@dataclass(frozen=True)
class Header:
    field_um: tuple[float, float]
    capture: str
    rotation_rad: float
    scan_rate_hz: float
    relative_frame_s: float
    nm_per_count: float
    planes: tuple[Plane, ...]

    def plane(self, channel: str, line: str | None = None) -> Plane:
        hits = [p for p in self.planes if p.name == channel and (line is None or p.line == line)]
        if len(hits) != 1:
            raise ValueError(f"Expected one matching plane for {channel!r}, line {line!r}")
        return hits[0]

    @property
    def step_nm(self) -> tuple[float, float]:
        return self.field_um[0] * 1000 / SHAPE[1], self.field_um[1] * 1000 / SHAPE[0]


@dataclass(frozen=True)
class HeightFrame:
    height_nm: np.ndarray
    record: Scan
    header: Header

    @property
    def field_um(self):
        return self.header.field_um

    @property
    def scan_size_nm(self):
        return tuple(1000 * x for x in self.field_um)

    @property
    def step_nm(self):
        return self.header.step_nm

    @property
    def line(self):
        return self.header.plane("Height Sensor").line

    @property
    def capture(self):
        return self.header.capture

    @property
    def rotation_rad(self):
        return self.header.rotation_rad

    @property
    def scan_rate_hz(self):
        return self.header.scan_rate_hz

    @property
    def relative_frame_s(self):
        return self.header.relative_frame_s


@lru_cache(maxsize=1)
def records() -> tuple[Scan, ...]:
    """Return inventory metadata only, never open a scan."""
    encoded = MANIFEST.read_bytes()
    if hashlib.sha256(encoded).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected manifest. Rebuild it from the original v1 metadata.")
    rows = csv.DictReader(io.StringIO(encoded.decode("utf8")), delimiter="\t")
    return tuple(Scan(int(r["id"]), r["material"], r["role"], int(r["cycle"]) if r["cycle"] else None,
                      r["filename"], r["sha256"]) for r in rows)


def _field(lines: list[str], key: str) -> str:
    prefix = "\\" + key + ":"
    values = [s[len(prefix):].strip() for s in lines if s.casefold().startswith(prefix.casefold())]
    if len(values) != 1:
        raise ValueError(f"Missing or ambiguous header field {key!r}")
    return values[0]


def _float(text: str, positive: bool = False) -> float:
    value = float(text)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError("Invalid number in instrument header")
    return value


def _size_um(text: str) -> tuple[float, float]:
    fields = text.split()
    if len(fields) not in (2, 3):
        raise ValueError("Unrecognized scan size")
    factor = {"nm": 0.001, "um": 1.0, "~m": 1.0, "µm": 1.0}.get(fields[-1])
    if factor is None:
        raise ValueError("Unknown lateral unit")
    return _float(fields[0], True)*factor, _float(fields[-2], True)*factor


def _parse_plane(lines: list[str]) -> Plane:
    width, height = int(_field(lines, "Samps/line")), int(_field(lines, "Number of lines"))
    if (height, width) != SHAPE:
        raise ValueError("Unexpected resolution for Jülich v1")
    bounds = [int(_field(lines, k)) for k in ("Valid data start X", "Valid data start Y",
                                              "Valid data len X", "Valid data len Y")]
    if bounds != [0, 0, width, height] or _field(lines, "Invalid Data Flag").casefold() != "none":
        raise ValueError("Unsupported partial scan or invalid-data marker")
    match = re.fullmatch(r'S\s+\[[^]]+\]\s+"([^"]+)"', _field(lines, "@2:Image Data"))
    if not match:
        raise ValueError("Malformed channel name")
    channel = match[1]
    line = _field(lines, "Line Direction").title()
    direction = _field(lines, "Frame direction").title()
    if line not in ("Trace", "Retrace") or direction not in ("Up", "Down"):
        raise ValueError("Unrecognized scan direction")
    nbytes = int(_field(lines, "Data length"))
    declared = int(_field(lines, "Bytes/pixel"))
    storage, remainder = divmod(nbytes, width*height)
    if remainder or storage != 4 or declared not in (2, 4):
        raise ValueError("Unexpected sample width or plane length")
    scale = _VOLT.fullmatch(_field(lines, "@2:Z scale"))
    offset = _VOLT.fullmatch(_field(lines, "@2:Z offset"))
    if not scale or not offset or scale["sens"] != offset["sens"]:
        raise ValueError("Unrecognized Z scaling")
    hard = _float(scale["lsb"], True)
    derived = _float(scale["span"], True) / (256**declared)
    if not math.isclose(hard, derived, rel_tol=1e-5):
        raise ValueError("Conflicting declared scale and voltage step")
    return Plane(channel, line, direction, int(_field(lines, "Data offset")), nbytes,
                 declared, storage, scale["sens"], derived, _float(offset["span"]))


def parse_header(header_bytes: bytes) -> Header:
    """Parse a bounded header text through its end marker, or its padded slot."""
    if not (0 < len(header_bytes) <= HEADER_BYTES):
        raise ValueError("Provide just the header, up to 80,960 bytes")
    text, end, _ = header_bytes.partition(_END)
    if not end or b"\0" in text or not text.startswith((b"\\*EC File list", b"\\*File list")):
        raise ValueError("Expected complete NanoScope header")
    sections: list[tuple[str, list[str]]] = []
    for line in text.decode("cp1252", errors="replace").splitlines():
        if line.startswith("\\*"):
            sections.append((line[2:].strip().casefold(), []))
        elif sections:
            sections[-1][1].append(line)
    if int(_field(sections[0][1], "Data length")) != HEADER_BYTES:
        raise ValueError("Unexpected header length")
    scan_blocks = [b for n,b in sections if n == "ciao scan list"]
    image_blocks = [b for n,b in sections if n == "ciao image list"]
    # The separate EC plot sections have dummy offsets and are never rasters.
    if len(scan_blocks) != 1 or len(image_blocks) != 6:
        raise ValueError("Expected one scan list and six image lists")
    scan = scan_blocks[0]
    field_um = _size_um(_field(scan, "Scan Size"))
    capture = _field(scan, "Capture direction").title()
    planes = tuple(_parse_plane(b) for b in image_blocks)
    if sorted(p.offset for p in planes) != [HEADER_BYTES + j*_PLANE_BYTES for j in range(6)]:
        raise ValueError("Plane offsets overlap or leave a gap")
    if sorted(p.name for p in planes) != sorted(["Height Sensor", "Deflection Error",
                                                "Friction", "Friction", "Input1", "Input2"]):
        raise ValueError("Unexpected in-situ channel list")
    if {p.line for p in planes if p.name == "Friction"} != {"Trace", "Retrace"}:
        raise ValueError("Friction pair has ambiguous directions")
    times = set()
    for p, block in zip(planes, image_blocks):
        if p.direction != capture or _size_um(_field(block, "Scan Size")) != field_um:
            raise ValueError("Spatial metadata mismatch")
        times.add(_float(_field(block, "Relative frame time")))
    if len(times) != 1:
        raise ValueError("Mismatched channel clocks")
    height = next(p for p in planes if p.name == "Height Sensor")
    if height.sensitivity_name != "Sens. ZsensSens" or height.declared_bpp != 4 or height.z_offset_v not in (0.,1.399859):
        raise ValueError("Unsupported Height Sensor encoding")
    sensor = re.fullmatch(rf"V\s+({_NUM})\s+nm/V", _field(scan, "@" + height.sensitivity_name))
    if not sensor:
        raise ValueError("Height sensor sensitivity missing or units unknown")
    return Header(field_um, capture, _float(_field(scan, "Rotate Ang.")),
                  _float(_field(scan, "Scan Rate"), True), times.pop(),
                  height.voltage_per_count * _float(sensor[1], True), planes)


def _read(path: str | Path, file_id: int | None) -> tuple[Scan, bytes, Header]:
    source = Path(path)
    candidates = [r for r in records() if (r.filename == source.name if file_id is None else r.file_id == file_id)]
    if len(candidates) != 1:
        raise ValueError("Use original filename or specify the public file ID")
    record = candidates[0]
    with source.open("rb") as f:
        payload = f.read(NATIVE_BYTES + 1)
    if len(payload) != NATIVE_BYTES or hashlib.sha256(payload).hexdigest() != record.sha256:
        raise ValueError("File length or SHA-256 does not match Jülich v1")
    header = parse_header(payload[:HEADER_BYTES])
    size = 10.0 if record.role == "overview" else 2.0
    if header.plane("Height Sensor").z_offset_v != (1.399859 if record.material=="LSMO" else 0.):
        raise ValueError("Unrecognized dataset-specific constant offset for relative height")
    if header.field_um != (size, size):
        raise ValueError("Field size inconsistent with study role")
    return record, payload, header


def _decode(payload: bytes, plane: Plane) -> np.ndarray:
    if len(payload) != NATIVE_BYTES or not HEADER_BYTES <= plane.offset <= NATIVE_BYTES - _PLANE_BYTES:
        raise ValueError("Invalid payload length or raster location")
    # NanoScope stores signed little-endian samples in native image coordinates.
    # Capture and line direction describe acquisition, not a requested mirroring.
    return np.frombuffer(payload, dtype="<i4", count=math.prod(SHAPE),
                         offset=plane.offset).reshape(SHAPE)


def _height(payload: bytes, record: Scan, header: Header) -> HeightFrame:
    counts = _decode(payload, header.plane("Height Sensor"))
    image = counts.astype(np.float64) * header.nm_per_count
    image.setflags(write=False)
    return HeightFrame(image, record, header)


def load_height(path: str | Path, file_id: int | None = None) -> HeightFrame:
    """Load only the verified height plane, in nm, with shape [slow row, fast column].

    No interpolation, leveling, translation or direction-dependent mirroring.
    The entire source is hashed for integrity. Other image channels are not decoded.
    """
    record, payload, header = _read(path, file_id)
    return _height(payload, record, header)


def load_counts(path: str | Path, channel: str, line: str | None = None,
                *, file_id: int | None = None) -> tuple[np.ndarray, Plane]:
    """Explicit diagnostic path for raw signed counts and metadata, after unblinding.

    For Friction, pass line='Trace' or line='Retrace'. No physical calibration
    or interpretation of the auxiliary channels is implied.
    """
    _, payload, header = _read(path, file_id)
    plane = header.plane(channel, line)
    data = _decode(payload, plane).copy()
    data.setflags(write=False)
    return data, plane
