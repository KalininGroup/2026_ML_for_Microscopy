"""Data access and deterministic grouped force-map sampling for Challenge 1.14.

Every force curve is read in calibrated physical units through afm_nhf_io / NSFopen:
    interaction [V] x deflection sensitivity [m/V] x spring constant [N/m] -> force [N].
Internally curve values are converted to nN (1e-9 N) for numerical convenience.

The 256x256 or 512x512 force maps are divided into contiguous horizontal row bands.
A band is the evaluation group: all curves of a held-out band are reconstructed only by
models, sampling masks and preprocessing fitted on the other bands. Related curves from
the same map region are never split between training and test.
"""
from __future__ import annotations

import hashlib
import pathlib
import re
from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np

from afm_nhf_io import open_nma

FORCE_SCALE_N_PER_NN = 1e-9


@dataclass
class FileInfo:
    file_id: str
    name: str
    path: str
    bytes: int
    shape: list[int]
    samples: int
    n_points: int
    scans: list[str]
    size_m: list[float]
    frequency_hz: float
    sampling_rate_hz: float
    sensitivity_m_per_v: float
    spring_constant_n_per_m: float
    probe_model: str
    created: str
    turn_index: int
    measurement: str
    time_shift_s: float = 0.0
    amplitude_correction: float = 1.0
    rect_axis_range: object = None
    wavemode_frequency: object = None
    scan_line_rate: object = None
    setpoint: object = None

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_file(path: str | pathlib.Path, blocksize: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(blocksize), b""):
            h.update(block)
    return h.hexdigest()


def discover_files(data_dir: str | pathlib.Path, transfer_dir: str | pathlib.Path | None = None) -> list[pathlib.Path]:
    """Return complete NHF files (exact byte size matching the Drive inventory when available)."""
    data_dir = pathlib.Path(data_dir)
    files = sorted(data_dir.glob("*.nhf"))
    inv = {}
    if transfer_dir is not None:
        import json

        inv_path = pathlib.Path(transfer_dir) / "drive-audit" / "inventory-raw.json"
        if inv_path.exists():
            for r in json.load(open(inv_path, encoding="utf-8"))["1.14"]:
                inv[r["name"]] = r["bytes"]
    good = []
    for p in files:
        if inv and (p.name not in inv or p.stat().st_size != inv[p.name]):
            continue
        # ignore empty / partial files
        if p.stat().st_size > 0:
            good.append(p)
    return good


def file_label(index: int) -> str:
    return f"F{index + 1:02d}"


def probe_metadata(path: str | pathlib.Path) -> dict:
    """Read metadata only (no curve arrays)."""
    with open_nma(path) as f:
        m = f.meta
        p = m.params
    return {
        "shape": list(m.shape),
        "size_m": list(m.size_m),
        "samples": int(m.samples),
        "n_points": int(m.n_points),
        "scans": list(m.scans),
        "sampling_rate_hz": float(m.sampling_rate_hz),
        "frequency_hz": float(m.frequency_hz),
        "sensitivity_m_per_v": float(m.sensitivity_m_per_v),
        "spring_constant_n_per_m": float(m.spring_constant_n_per_m),
        "time_shift_s": float(m.time_shift_s),
        "amplitude_correction": float(m.amplitude_correction),
        "turn_index": int(m.turn_index),
        "measurement": str(m.measurement),
        "probe_model": str(p.get("spm_probe_model_name", "")),
        "created": str(p.get("created", "")),
        "rect_axis_range": p.get("rect_axis_range"),
        "wavemode_frequency": p.get("wavemode_frequency"),
        "scan_line_rate": p.get("scan_line_rate"),
        "setpoint": p.get("z_ctrl_setpoint_value"),
    }


def describe_file(path: str | pathlib.Path, file_id: str) -> FileInfo:
    p = pathlib.Path(path)
    md = probe_metadata(p)
    return FileInfo(file_id=file_id, name=p.name, path=str(p.resolve()), bytes=p.stat().st_size, **md)


def band_ranges(ny: int, nx: int, n_bands: int = 4) -> list[tuple[int, int]]:
    """Contiguous horizontal row bands as flat curve-index ranges [lo, hi)."""
    edges = np.linspace(0, ny, n_bands + 1)
    edges = np.round(edges).astype(int)
    edges[-1] = ny
    ranges = []
    for r0, r1 in zip(edges[:-1], edges[1:]):
        ranges.append((int(r0) * nx, int(r1) * nx))
    return ranges


def sample_chunk_ranges(ranges: Iterable[tuple[int, int]], n_chunks: int, chunk: int) -> list[tuple[int, int]]:
    """Choose n_chunks deterministic, evenly spread, non-overlapping contiguous chunks.

    Each returned tuple is a flat curve-index range (start, stop) of length `chunk`.
    The number of chunks allocated to each parent range is proportional to its length.
    The selection is deterministic and depends only on the ranges and counts.
    """
    ranges = [(int(a), int(b)) for a, b in ranges if int(b) > int(a)]
    if not ranges or n_chunks <= 0:
        return []
    total = sum(b - a for a, b in ranges)
    raw = [n_chunks * (b - a) / total for a, b in ranges]
    alloc = [int(np.floor(x)) for x in raw]
    rem = n_chunks - sum(alloc)
    order = sorted(range(len(ranges)), key=lambda i: (-(raw[i] - alloc[i]), i))
    for i in order[:rem]:
        alloc[i] += 1
    out: list[tuple[int, int]] = []
    for (a, b), c in zip(ranges, alloc):
        if c <= 0:
            continue
        if c * chunk > (b - a):
            raise ValueError(f"range [{a},{b}) too small for {c} chunks of {chunk}")
        if c == 1:
            pos = [a]
        else:
            # distribute chunk starts evenly; their spacing is >= chunk whenever capacity allows
            pos = [int(round(a + (b - a - chunk) * i / (c - 1))) for i in range(c)]
            # guard against rounded overlap
            for i in range(1, len(pos)):
                if pos[i] < pos[i - 1] + chunk:
                    pos[i] = pos[i - 1] + chunk
            if pos[-1] + chunk > b:
                # fall back to exact arithmetic spacing from the right
                pos = [int(a + i * ((b - a - chunk) / (c - 1))) for i in range(c)]
        out.extend((p, p + chunk) for p in pos)
    return out


def read_force_blocks(f, chunk_ranges: Iterable[tuple[int, int]], scan: str) -> tuple[np.ndarray, np.ndarray]:
    """Read contiguous chunks with an open NMAFile; return (force_nN [n,S], flat_pixel_index [n])."""
    blocks = []
    indices = []
    for lo, hi in chunk_ranges:
        b = f.block(int(lo), int(hi), scan)["force"]
        blocks.append(np.asarray(b, dtype=np.float64) * 1e9)
        indices.append(np.arange(int(lo), int(hi), dtype=np.int64))
    if not blocks:
        raise ValueError("no chunks requested")
    return np.vstack(blocks), np.concatenate(indices)


def split_train_validation(chunks: list[tuple[int, int]], n_val_chunks: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Deterministically hold out n_val_chunks evenly spread chunks as internal validation."""
    n = len(chunks)
    if n_val_chunks <= 0 or n_val_chunks >= n:
        raise ValueError("invalid validation chunk count")
    val_positions = sorted(set(np.round(np.linspace(0, n - 1, n_val_chunks)).astype(int).tolist()))
    if len(val_positions) != n_val_chunks:
        # extremely unlikely; choose evenly spaced by integer stride
        val_positions = sorted(set((np.arange(n_val_chunks) * n // n_val_chunks).tolist()))
    val_set = set(val_positions)
    model_chunks = [c for i, c in enumerate(chunks) if i not in val_set]
    val_chunks = [c for i, c in enumerate(chunks) if i in val_set]
    return model_chunks, val_chunks


def parse_filename_pattern(name: str) -> dict:
    """Purely descriptive parse of filename tokens (not used as labels in any evaluation)."""
    info: dict = {"name": name}
    m = re.match(r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})_", name)
    if m:
        info["date_token"], info["time_token"] = m.groups()
    m2 = re.search(r"WM0\.8PTD", name)
    if m2:
        info["probe_token"] = m2.group(0)
    m3 = re.search(r"(\d+(?:\.\d+)?)\s*deg", name)
    if m3:
        info["angle_token_deg"] = float(m3.group(1))
    if name.startswith("fast_WNMA"):
        info["series_token"] = "fast_WNMA_self_adjust_air_PS-LDPE"
    elif "SBS-PS" in name:
        info["series_token"] = "WMNMA_SBS-PS"
    return info
