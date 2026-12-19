"""Loading images/arrays with their JSON sidecars and scan geometry (stage coordinates in um)."""
import json
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from PIL import Image

UNIT_TO_UM = {"um": 1.0, "µm": 1.0, "μm": 1.0, "nm": 1e-3, "m": 1e6}


UNIT_TO_UM.update({
    "nanometer": 1e-3,
    "nanometers": 1e-3,
    "nanometre": 1e-3,
    "nanometres": 1e-3,
    "micrometer": 1.0,
    "micrometers": 1.0,
    "micrometre": 1.0,
    "micrometres": 1.0,
    "meter": 1e6,
    "meters": 1e6,
    "metre": 1e6,
    "metres": 1e6,
})

@dataclass
class Grid:
    x0: float   # stage x of the first column (um)
    y0: float   # stage y of the first row (um)
    dx: float   # um per pixel along x
    dy: float   # um per pixel along y
    nx: int
    ny: int

    @property
    def width(self):
        return (self.nx - 1) * self.dx

    @property
    def height(self):
        return (self.ny - 1) * self.dy

    def extent(self):
        """matplotlib extent for imshow(origin='upper')."""
        return [self.x0, self.x0 + self.width, self.y0 + self.height, self.y0]

    def downsample(self, f):
        return Grid(self.x0 + (f - 1) * self.dx / 2, self.y0 + (f - 1) * self.dy / 2, self.dx * f, self.dy * f, self.nx // f, self.ny // f)

    def as_dict(self):
        return asdict(self)


def resolve_base(root, base):
    """Find a sample folder under root. Tries root/base first, then any folder whose path ends with the
    last components of base (e.g. '.../data/Brass'), so differently unzipped layouts still work.
    Raises FileNotFoundError with a helpful message."""
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root not found: {root} (set --root or PIGEON_DATA)")
    direct = root / base
    if direct.is_dir():
        return direct
    parts = Path(base).parts
    for k in (3, 2):                                   # e.g. data/Superconducting_Wire/AFM_SEM_EDS, then data/Brass
        if len(parts) < k:
            continue
        tail = parts[-k:]
        hits = sorted(p for p in root.rglob(tail[-1]) if p.is_dir() and p.parts[-k:] == tail)
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise FileNotFoundError(f"ambiguous sample folder for '{base}' under {root}: " + ", ".join(map(str, hits)))
    raise FileNotFoundError(f"sample folder '{base}' not found under {root} (looked for .../{'/'.join(parts[-2:])})")


def same_grid(a, b, tol=1e-6):
    return a is not None and b is not None and (a.nx, a.ny) == (b.nx, b.ny) and np.allclose([a.x0, a.y0, a.dx, a.dy], [b.x0, b.y0, b.dx, b.dy], atol=tol, rtol=0)


def sidecar(path):
    p = Path(path).with_suffix(".json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def geometry(meta, shape):
    """Scan geometry from any of the three sidecar styles used in the packages."""
    ny, nx = shape
    fi = (meta.get("frame_attributes") or {}).get("FRAME_INFO") or meta.get("source_frame_info") or {}
    if "xStart" in fi:
        return Grid(fi["xStart"], fi["yStart"], (fi["xEnd"] - fi["xStart"]) / (nx - 1), (fi["yEnd"] - fi["yStart"]) / (ny - 1), nx, ny)
    if "region_origin_x_um" in meta:
        return Grid(meta["region_origin_x_um"], meta["region_origin_y_um"], meta["scan_width_um"] / (nx - 1), meta["scan_height_um"] / (ny - 1), nx, ny)
    return None


def units(meta):
    return str(meta.get("units") or meta.get("signal_units") or "")


def block_mean(a, f):
    ny, nx = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a[:ny, :nx].reshape(ny // f, f, nx // f, f), axis=(1, 3))


def load(path, block=1, to_um=False):
    """Return (array float64, Grid or None, sidecar dict). to_um rescales length channels to um."""
    path = Path(path)
    a = np.load(path) if path.suffix == ".npy" else np.array(Image.open(path))
    a = a.astype(float)
    if np.isnan(a).all():
        raise ValueError(f"{path.name} is all-NaN in this export")
    meta = sidecar(path)
    g = geometry(meta, a.shape) if meta else None
    if to_um:
        u = units(meta)
        u = u.strip()
        if u not in UNIT_TO_UM:
            raise ValueError(f"{path.name}: unsupported or missing length unit {u!r}")
        a = a * UNIT_TO_UM[u]
    if block > 1:
        a = block_mean(a, block)
        g = g.downsample(block) if g else None
    return a, g, meta
