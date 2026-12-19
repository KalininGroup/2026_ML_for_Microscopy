"""Correlative SEM / BSD / EDS / AFM engine for the FusionScope "Find It, Measure It" data.

Everything is expressed in shared physical stage coordinates (micrometres).

Pipeline per field of view
--------------------------
1. **Load** open-format exports (TIFF / NPY / NPZ + JSON sidecars) into ``Channel`` objects.
   Each channel carries a ``Frame``: the world position of its first/last pixel
   centres, taken from the sidecar (``xStart/xEnd/yStart/yEnd`` convention:
   first column/row = start, last column/row = end; +y runs down the rows).
2. **Register** acquisition groups (channels that share a scan frame move
   together) onto the field's reference group.  Nominal stage coordinates are
   refined with a masked, FFT-based normalised cross-correlation search over
   all translations (+ optional scale sweep), followed by a fine search and
   parabolic sub-pixel peak fit.  Uncertainty comes from 2x2 tile consistency.
   Corrections are only accepted when the correlation peak is significant;
   otherwise the nominal placement is kept with a large prior uncertainty.
3. **Topography from BSD**: normalised quadrant asymmetries are mapped to
   surface slopes (a 3-parameter physics model and a multi-scale ridge model),
   both trained against AFM slopes with spatial-block cross-validation, then
   integrated (Frankot-Chellappa) to height.  Out-of-fold predictions are
   compared with AFM topography (R^2, RMSE) together with the instrument's
   saved shape-from-shading reconstruction, and residual / discrepancy maps
   are produced.
4. **Contrast attribution**: per-pixel composition evidence (BSD sum or EDS)
   vs topography evidence (AFM slope, else BSD-predicted slope) ->
   composition / topography / mixed classes.
5. **ROIs**: multi-detector candidate extraction, merging, per-ROI metrics
   (composition, EDS enrichment with Poisson sigma, AFM relief / roughness,
   BSD-vs-AFM discrepancy, coverage) and a decomposed uncertainty score that
   drives a measurement recommendation.
6. **Agent tools** (``CorrelativeToolbox``) return JSON-serialisable dicts and
   PNG paths for a vision-capable agent.

Interpretation limits stated by the data provider apply: EDS maps are stored
signal (not concentration), FIRE maps are uncalibrated, BSD is experimental,
and registration is validated only to the level reported here.
"""
from __future__ import annotations

import json
import math
import re
import zipfile
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.signal import fftconvolve, find_peaks

PROJECT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT / "Hackathon 3 - Quantum Design Challenge"
OUT_ROOT = PROJECT / "outputs"
CACHE_DIR = OUT_ROOT / "cache"

#: Prior 1-sigma stage-placement error used when a correlation refinement is rejected.
#: Chosen from the brass AFM-vs-SEM case, where nominal coordinates were ~11 um off.
NOMINAL_SIGMA_UM = 10.0
# Registration acceptance: ALL gates must pass, otherwise nominal stage coordinates are kept (sigma = NOMINAL_SIGMA_UM).
REG_MIN_Z = 6.0            # coarse-peak height above the NCC-map background, in robust sigmas (distinctiveness)
REG_MIN_NCC = 0.12         # coarse-peak normalised cross-correlation (absolute similarity of the two images)
REG_MIN_RATIO = 1.05       # coarse peak / best secondary peak outside the exclusion zone (uniqueness)
REG_AGREE_Z_EXEMPT = 10.0  # if the two methods disagree by > 3 coarse px, reject unless z >= this

# Default BSD quadrant azimuths (deg) from the FusionScope shape-from-shading pipeline
# parameters stored in the brass sidecars.  The fitted rotation/mirror absorbs any
# convention mismatch, so these only seed the physics model.
BSD_AZIMUTH_DEG = {"NE": 225.0, "NW": 45.0, "SE": 315.0, "SW": 135.0}

# Characteristic X-ray line energies (eV).  Small curated table for these samples.
XRAY_LINES: dict[str, dict[str, float]] = {
    "C": {"Ka": 277}, "N": {"Ka": 392}, "O": {"Ka": 525}, "F": {"Ka": 677},
    "Na": {"Ka": 1041}, "Mg": {"Ka": 1254}, "Al": {"Ka": 1487}, "Si": {"Ka": 1740},
    "P": {"Ka": 2013}, "S": {"Ka": 2307}, "Cl": {"Ka": 2622}, "K": {"Ka": 3314},
    "Ca": {"Ka": 3692}, "Ti": {"Ka": 4511, "Kb": 4932, "La": 452},
    "Cr": {"Ka": 5415, "Kb": 5947}, "Mn": {"Ka": 5899}, "Fe": {"Ka": 6404, "Kb": 7058, "La": 705},
    "Co": {"Ka": 6930}, "Ni": {"Ka": 7478, "Kb": 8265, "La": 851},
    "Cu": {"Ka": 8048, "Kb": 8905, "La": 930}, "Zn": {"Ka": 8639, "Kb": 9572, "La": 1012},
    "Nb": {"Ka": 16615, "Kb": 18623, "La": 2166, "Lb": 2257},
    "Sn": {"Ka": 25271, "La": 3444, "Lb": 3663},
    "Ta": {"La": 8146, "Lb": 9343, "Ma": 1710},
    "Pb": {"La": 10551, "Lb": 12614, "Ma": 2342},
}
# Default analysis lines per element (best-isolated line inside a 0-20 keV window).
PRIMARY_LINE = {"C": "Ka", "N": "Ka", "O": "Ka", "Na": "Ka", "Mg": "Ka", "Al": "Ka", "Si": "Ka",
                "P": "Ka", "S": "Ka", "Cl": "Ka", "K": "Ka", "Ca": "Ka", "Ti": "Ka", "Cr": "Ka",
                "Mn": "Ka", "Fe": "Ka", "Co": "Ka", "Ni": "Ka", "Cu": "Ka", "Zn": "Ka",
                "Nb": "La", "Sn": "La", "Ta": "La", "Pb": "Ma", "F": "Ka"}


def rel_paths(text: str) -> str:
    """Make absolute in-repo paths repo-relative (keeps local usernames out of saved JSON and tool results)."""
    return text.replace(str(PROJECT) + "/", "").replace(str(PROJECT), ".")


def json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def _r(x, n=4):
    """Round floats for compact JSON output (NaN -> None)."""
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else float(f"{x:.{n}g}")


# =============================================================================== geometry
@dataclass
class Frame:
    """Axis-aligned raster in world um. (x0, y0) = centre of pixel [0, 0];
    (x1, y1) = centre of pixel [ny-1, nx-1]. Rows run toward +y."""
    x0: float
    y0: float
    x1: float
    y1: float
    ny: int
    nx: int
    rotation_deg: float = 0.0

    @property
    def px(self) -> float:
        return (self.x1 - self.x0) / max(self.nx - 1, 1)

    @property
    def py(self) -> float:
        return (self.y1 - self.y0) / max(self.ny - 1, 1)

    @property
    def shape(self):
        return (self.ny, self.nx)

    @property
    def xs(self):
        return self.x0 + self.px * np.arange(self.nx)

    @property
    def ys(self):
        return self.y0 + self.py * np.arange(self.ny)

    @property
    def bounds(self):
        """Pixel-edge bounds (xmin, xmax, ymin, ymax)."""
        return (self.x0 - self.px / 2, self.x1 + self.px / 2, self.y0 - self.py / 2, self.y1 + self.py / 2)

    @property
    def extent(self):
        """matplotlib imshow extent for origin='upper'."""
        b = self.bounds
        return [b[0], b[1], b[3], b[2]]

    @property
    def width_um(self):
        b = self.bounds
        return b[1] - b[0]

    @property
    def height_um(self):
        b = self.bounds
        return b[3] - b[2]

    def world_to_pix(self, x, y):
        return (np.asarray(y) - self.y0) / self.py, (np.asarray(x) - self.x0) / self.px

    def pix_to_world(self, r, c):
        return self.x0 + np.asarray(c) * self.px, self.y0 + np.asarray(r) * self.py

    def transformed(self, dx=0.0, dy=0.0, scale=1.0) -> "Frame":
        cx, cy = (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2
        return Frame(cx + (self.x0 - cx) * scale + dx, cy + (self.y0 - cy) * scale + dy,
                     cx + (self.x1 - cx) * scale + dx, cy + (self.y1 - cy) * scale + dy,
                     self.ny, self.nx, self.rotation_deg)

    @staticmethod
    def from_bounds(xmin, xmax, ymin, ymax, pitch) -> "Frame":
        nx = max(2, int(round((xmax - xmin) / pitch)))
        ny = max(2, int(round((ymax - ymin) / pitch)))
        px, py = (xmax - xmin) / nx, (ymax - ymin) / ny
        return Frame(xmin + px / 2, ymin + py / 2, xmax - px / 2, ymax - py / 2, ny, nx)

    def to_dict(self):
        return {"x0_um": _r(self.x0, 8), "y0_um": _r(self.y0, 8), "x1_um": _r(self.x1, 8), "y1_um": _r(self.y1, 8),
                "shape_yx": [self.ny, self.nx], "pixel_um": [_r(self.px), _r(self.py)],
                "width_um": _r(self.width_um), "height_um": _r(self.height_um),
                "rotation_deg": _r(self.rotation_deg)}


def intersect_bounds(a, b):
    xmin, xmax = max(a[0], b[0]), min(a[1], b[1])
    ymin, ymax = max(a[2], b[2]), min(a[3], b[3])
    return None if xmin >= xmax or ymin >= ymax else (xmin, xmax, ymin, ymax)


def _iter_dicts(d):
    if isinstance(d, dict):
        yield d
        for v in d.values():
            yield from _iter_dicts(v)
    elif isinstance(d, list) and len(d) < 50:
        for v in d:
            yield from _iter_dicts(v)


def frame_from_sidecar(js: dict, shape) -> tuple[Frame, str]:
    """Build a Frame from any of the sidecar layouts found in the audit."""
    ny, nx = int(shape[0]), int(shape[1])
    rot = 0.0
    for d in _iter_dicts(js):
        if "rotationAngle" in d and isinstance(d["rotationAngle"], (int, float)):
            rot = float(d["rotationAngle"])
            break
    for d in _iter_dicts(js):
        if all(isinstance(d.get(k), (int, float)) for k in ("xStart", "xEnd", "yStart", "yEnd")):
            return Frame(d["xStart"], d["yStart"], d["xEnd"], d["yEnd"], ny, nx, rot), "frame xStart/xEnd"
    if isinstance(js.get("scan_width_um"), (int, float)):
        x0, y0 = js["region_origin_x_um"], js["region_origin_y_um"]
        return (Frame(x0, y0, x0 + js["scan_width_um"], y0 + js["scan_height_um"], ny, nx,
                      float(js.get("region_rotation_angle") or 0)), "flat region_*_um")
    for d in _iter_dicts(js):
        if all(isinstance(d.get(k), (int, float)) for k in ("scanXstart", "scanYstart", "scanW", "scanH")):
            return (Frame(d["scanXstart"], d["scanYstart"], d["scanXstart"] + d["scanW"],
                          d["scanYstart"] + d["scanH"], ny, nx, rot), "EDS scan metadata")
    for d in _iter_dicts(js):
        if all(isinstance(d.get(k), (int, float)) for k in ("regionXOrigin", "regionYOrigin", "regionWidth", "regionHeight")):
            x0, y0 = d["regionXOrigin"], d["regionYOrigin"]
            return Frame(x0, y0, x0 + d["regionWidth"], y0 + d["regionHeight"], ny, nx, rot), "region origin+size"
    raise ValueError("no geometry in sidecar")


def sidecar_units(js: dict) -> str:
    for k in ("units", "signal_units"):
        v = js.get(k)
        if isinstance(v, str) and v:
            return v
    return ""


# =============================================================================== array utils
def nan_gaussian(a, sigma):
    """NaN-aware Gaussian smoothing (normalised convolution)."""
    a = np.asarray(a, dtype=np.float32)
    if np.all(np.asarray(sigma) <= 0):
        return a.copy()
    m = np.isfinite(a)
    if m.all():
        return ndi.gaussian_filter(a, sigma)
    num = ndi.gaussian_filter(np.where(m, a, 0).astype(np.float32), sigma)
    den = ndi.gaussian_filter(m.astype(np.float32), sigma)
    out = num / np.maximum(den, 1e-6)
    out[den < 0.05] = np.nan
    return out


def highpass(a, sigma_px):
    return a - nan_gaussian(a, sigma_px)


def robust_z(a, mask=None):
    v = a[np.isfinite(a) if mask is None else (mask & np.isfinite(a))]
    if v.size < 10:
        return np.full_like(a, np.nan, dtype=np.float32)
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    if mad <= 0:
        mad = v.std() + 1e-12
    return ((a - med) / mad).astype(np.float32)


def poly_detrend(a, order=2, mask=None, max_pts=60000):
    """Subtract a 2-D polynomial surface fitted on finite (masked) pixels."""
    ny, nx = a.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    xx = (xx / max(nx - 1, 1) - 0.5) * 2
    yy = (yy / max(ny - 1, 1) - 0.5) * 2
    m = np.isfinite(a) if mask is None else (mask & np.isfinite(a))
    idx = np.flatnonzero(m)
    if idx.size < 20:
        return a.copy()
    if idx.size > max_pts:
        idx = np.random.default_rng(0).choice(idx, max_pts, replace=False)
    terms = [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]
    A = np.stack([xx.ravel()[idx] ** i * yy.ravel()[idx] ** j for i, j in terms], 1)
    coef, *_ = np.linalg.lstsq(A, a.ravel()[idx], rcond=None)
    surf = sum(c * xx ** i * yy ** j for c, (i, j) in zip(coef, terms))
    return (a - surf).astype(np.float32)


def level_afm(h, n_iter=4, k=4.0):
    """Masked scan-line levelling of raw AFM height (rows = fast-scan lines).

    Each row gets its own offset + slope fitted only on 'background' pixels; features whose
    height deviates > k robust sigma are excluded so that deep pits / tall particles do not
    drag their scan lines (the artefact seen in instrument line-detrended brass data)."""
    h = np.asarray(h, dtype=np.float64)
    ny, nx = h.shape
    x = np.arange(nx, dtype=np.float64)
    good = np.isfinite(h)
    out = h.copy()
    for _ in range(n_iter):
        lev = np.full_like(h, np.nan)
        for r in range(ny):
            g = good[r]
            if g.sum() < max(10, nx // 10):
                g = np.isfinite(h[r])
            if g.sum() < 3:
                continue
            a, b = np.polyfit(x[g], h[r, g], 1)
            lev[r] = h[r] - (a * x + b)
        out = lev
        z = robust_z(out)
        good = np.isfinite(out) & (np.abs(z) < k)
    return poly_detrend(out.astype(np.float32), 1, mask=good)


def resample(data, src: Frame, dst: Frame, order=1, antialias=True):
    """Resample ``data`` (on ``src``) onto ``dst`` world grid; NaN outside src."""
    a = np.asarray(data, dtype=np.float32)
    rx, ry = abs(dst.px / src.px), abs(dst.py / src.py)
    if antialias and (rx > 1.3 or ry > 1.3):
        a = nan_gaussian(a, (max(ry - 1, 0) / 2.0, max(rx - 1, 0) / 2.0))
    m = np.isfinite(a)
    rows = (dst.ys - src.y0) / src.py
    cols = (dst.xs - src.x0) / src.px
    R, C = np.meshgrid(rows, cols, indexing="ij")
    inside = (R >= -0.5) & (R <= src.ny - 0.5) & (C >= -0.5) & (C <= src.nx - 0.5)
    Rc, Cc = np.clip(R, 0, src.ny - 1), np.clip(C, 0, src.nx - 1)
    if m.all():
        out = ndi.map_coordinates(a, [Rc, Cc], order=order, mode="nearest").astype(np.float32)
    else:
        val = ndi.map_coordinates(np.where(m, a, 0), [Rc, Cc], order=1, mode="nearest")
        wt = ndi.map_coordinates(m.astype(np.float32), [Rc, Cc], order=1, mode="nearest")
        out = (val / np.maximum(wt, 1e-6)).astype(np.float32)
        out[wt < 0.5] = np.nan
    out[~inside] = np.nan
    return out


def block_bounds_mask(shape, nblocks=4, seed=0, nfold=4):
    """Spatial block fold assignment for cross-validation."""
    ny, nx = shape
    by = np.minimum((np.arange(ny) * nblocks) // ny, nblocks - 1)
    bx = np.minimum((np.arange(nx) * nblocks) // nx, nblocks - 1)
    block = by[:, None] * nblocks + bx[None, :]
    perm = np.random.default_rng(seed).permutation(nblocks * nblocks) % nfold
    return perm[block]


def frankot_chellappa(p, q, dx, dy):
    """Integrate slopes p=dz/dx (along columns), q=dz/dy (along rows) -> z.
    Uses symmetric (even/odd) extension to suppress periodic boundary artefacts."""
    p = np.nan_to_num(p).astype(np.float64)
    q = np.nan_to_num(q).astype(np.float64)
    P = np.block([[p, -p[:, ::-1]], [p[::-1, :], -p[::-1, ::-1]]])
    Q = np.block([[q, q[:, ::-1]], [-q[::-1, :], -q[::-1, ::-1]]])
    ny, nx = P.shape
    wx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)[None, :]
    wy = 2 * np.pi * np.fft.fftfreq(ny, d=dy)[:, None]
    den = wx ** 2 + wy ** 2
    den[0, 0] = 1.0
    Z = (-1j * wx * np.fft.fft2(P) - 1j * wy * np.fft.fft2(Q)) / den
    Z[0, 0] = 0
    return np.real(np.fft.ifft2(Z))[: p.shape[0], : p.shape[1]].astype(np.float32)


def fit_metrics(y, yhat, fit_affine=True):
    """R^2 / RMSE / Pearson of yhat vs y on finite pixels (optionally after y ~ a*yhat+b)."""
    m = np.isfinite(y) & np.isfinite(yhat)
    if m.sum() < 50:
        return {"n": int(m.sum())}
    y, x = y[m].astype(np.float64), yhat[m].astype(np.float64)
    a, b = (np.polyfit(x, y, 1) if fit_affine else (1.0, 0.0))
    pred = a * x + b
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {"n": int(m.sum()), "r2": _r(1 - ss_res / ss_tot), "rmse": _r(np.sqrt(ss_res / len(y))),
            "pearson_r": _r(np.corrcoef(x, y)[0, 1]), "scale_a": _r(a), "offset_b": _r(b),
            "target_std": _r(y.std())}


# =============================================================================== data model
@dataclass
class Channel:
    name: str
    kind: str                  # se | bsd_quadrant | bsd_sum | bsd_composition | bsd_height | afm_height |
                               # afm_phase | fire | eds_map | eds_total | mask
    data: np.ndarray
    frame: Frame               # nominal frame from sidecar
    group: str                 # acquisition group (shares a scan frame)
    units: str = ""
    source: str = ""
    geometry_source: str = ""
    element: str | None = None
    notes: list[str] = dc_field(default_factory=list)
    reg_frame: Frame | None = None

    @property
    def wframe(self) -> Frame:
        """Registered frame if available, else nominal."""
        return self.reg_frame or self.frame

    def summary(self):
        d = {"name": self.name, "kind": self.kind, "group": self.group, "units": self.units,
             "element": self.element, "source": self.source, "geometry_source": self.geometry_source,
             "nominal_frame": self.frame.to_dict(), "notes": self.notes,
             "finite_fraction": _r(np.isfinite(self.data).mean())}
        if self.reg_frame is not None:
            d["registered_frame"] = self.reg_frame.to_dict()
        return d


class SpectralCube:
    """EDS spectrum image (rows, cols, energy). Memory-mapped from .npy; NPZ members are
    stream-converted once to an uncompressed cache (uint16 when integer valued)."""

    def __init__(self, name, path: Path, energy_eV: np.ndarray, frame: Frame, group: str,
                 member: str | None = None, notes=None, live_time_s: float | None = None):
        self.name, self.path, self.member = name, Path(path), member
        self.energy = np.asarray(energy_eV, dtype=np.float64)
        self.frame, self.group = frame, group
        self.notes = list(notes or [])
        self.live_time_s = live_time_s
        self._arr = None
        self.reg_frame: Frame | None = None

    @property
    def wframe(self):
        return self.reg_frame or self.frame

    @property
    def data(self):
        if self._arr is None:
            if self.path.suffix == ".npy":
                self._arr = np.load(self.path, mmap_mode="r")
            else:
                self._arr = np.load(_npz_member_to_cache(self.path, self.member), mmap_mode="r")
        return self._arr

    @property
    def ev_per_bin(self):
        return float(np.median(np.diff(self.energy)))

    def total_counts_map(self, emin=200.0, emax=None):
        e = self.energy
        sel = (e >= emin) & (e <= (emax or e[-1]))
        i0, i1 = np.flatnonzero(sel)[[0, -1]]
        out = np.zeros(self.data.shape[:2], np.float64)
        for r0 in range(0, out.shape[0], 50):  # chunked to bound memory
            out[r0:r0 + 50] = np.asarray(self.data[r0:r0 + 50, :, i0:i1 + 1], dtype=np.float64).sum(-1)
        return out.astype(np.float32)

    def window_map(self, lo, hi):
        i0 = int(np.searchsorted(self.energy, lo))
        i1 = int(np.searchsorted(self.energy, hi))
        out = np.zeros(self.data.shape[:2], np.float64)
        for r0 in range(0, out.shape[0], 50):
            out[r0:r0 + 50] = np.asarray(self.data[r0:r0 + 50, :, i0:max(i1, i0 + 1)], dtype=np.float64).sum(-1)
        return out, max(i1 - i0, 1)

    def sum_spectrum(self, mask: np.ndarray):
        rr, cc = np.nonzero(mask)
        if rr.size == 0:
            return np.zeros(self.energy.size), 0
        spec = np.zeros(self.energy.size, np.float64)
        for r in np.unique(rr):
            spec += np.asarray(self.data[r, cc[rr == r], :], dtype=np.float64).sum(0)
        return spec, int(rr.size)

    def summary(self):
        return {"name": self.name, "source": str(self.path.name) + (f"[{self.member}]" if self.member else ""),
                "shape": list(self.data.shape), "energy_eV": [_r(self.energy[0]), _r(self.energy[-1])],
                "ev_per_bin": _r(self.ev_per_bin), "group": self.group, "nominal_frame": self.frame.to_dict(),
                "notes": self.notes}


def _npz_member_to_cache(npz: Path, member: str) -> Path:
    """Stream-decompress an NPZ member to an uncompressed .npy (uint16 if integer-valued)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9]+", "_", f"{npz.parent.name}_{npz.stem}_{member}")
    out = CACHE_DIR / f"{tag}.npy"
    if out.exists():
        return out
    with zipfile.ZipFile(npz) as zf, zf.open(member + ".npy") as fh:
        ver = np.lib.format.read_magic(fh)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0(fh) if ver == (1, 0)
                                 else np.lib.format.read_array_header_2_0(fh))
        assert not fortran, "Fortran-ordered NPZ member not supported"
        tmp = out.with_suffix(".tmp.npy")
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint16, shape=shape)
        flat = mm.reshape(-1)
        n, chunk, pos, is_int = int(np.prod(shape)), 4_000_000, 0, True
        while pos < n:
            k = min(chunk, n - pos)
            buf = np.frombuffer(fh.read(k * dtype.itemsize), dtype=dtype)
            if is_int and (np.any(buf != np.round(buf)) or buf.min() < 0 or buf.max() > 65535):
                is_int = False
                break
            flat[pos:pos + k] = buf.astype(np.uint16)
            pos += k
        mm.flush()
        del mm, flat
    if not is_int:  # fall back to float32 via full load
        tmp.unlink(missing_ok=True)
        np.save(out, np.load(npz)[member].astype(np.float32))
    else:
        tmp.rename(out)
    return out


@dataclass
class RegSpec:
    moving_group: str
    target_group: str
    moving_channel: str
    target_channel: str
    methods: tuple = ("highpass", "gradmag")
    scales: tuple = (1.0,)
    max_shift_um: float | None = None
    highpass_um: float | None = None


@dataclass
class Field:
    sample: str
    name: str
    description: str
    reference_group: str
    channels: dict[str, Channel] = dc_field(default_factory=dict)
    cubes: dict[str, SpectralCube] = dc_field(default_factory=dict)
    point_spectra: dict[str, dict] = dc_field(default_factory=dict)
    reg_specs: list[RegSpec] = dc_field(default_factory=list)
    notes: list[str] = dc_field(default_factory=list)
    registration: dict[str, dict] = dc_field(default_factory=dict)

    def groups(self):
        g: dict[str, list[str]] = {}
        for c in self.channels.values():
            g.setdefault(c.group, []).append(c.name)
        for cb in self.cubes.values():
            g.setdefault(cb.group, []).append(f"cube:{cb.name}")
        return g

    def by_kind(self, kind):
        return [c for c in self.channels.values() if c.kind == kind]

    def first(self, *kinds):
        for k in kinds:
            cs = self.by_kind(k)
            if cs:
                return cs[0]
        return None

    def reference_channel(self) -> Channel:
        cs = [c for c in self.channels.values() if c.group == self.reference_group]
        return max(cs, key=lambda c: c.frame.ny * c.frame.nx)

    def summary(self):
        return {"sample": self.sample, "field": self.name, "description": self.description,
                "reference_group": self.reference_group, "groups": self.groups(),
                "channels": {k: v.summary() for k, v in self.channels.items()},
                "cubes": {k: v.summary() for k, v in self.cubes.items()},
                "point_spectra": {k: {kk: vv for kk, vv in v.items() if kk not in ("counts", "energy")}
                                  for k, v in self.point_spectra.items()},
                "registration": self.registration, "notes": self.notes}


# =============================================================================== loaders
def _load_array(path: Path):
    if path.suffix in (".tif", ".tiff"):
        return tifffile.imread(path).astype(np.float32)
    return np.load(path).astype(np.float32)


def _channel(base: Path, rel: str, name: str, kind: str, group: str, element=None, sidecar=None, notes=None):
    p = base / rel
    js = json.loads((base / (sidecar or str(Path(rel).with_suffix(".json")))).read_text())
    arr = _load_array(p)
    fr, how = frame_from_sidecar(js, arr.shape)
    ch = Channel(name, kind, arr, fr, group, units=sidecar_units(js), source=str(p.relative_to(DATA_ROOT)),
                 geometry_source=how, element=element, notes=list(notes or []))
    if not np.isfinite(arr).any():
        ch.notes.append("all-NaN export")
    elif np.nanpercentile(arr, 99) == np.nanpercentile(arr, 1):
        ch.notes.append("near-constant export (p1 == p99); likely empty map")
    return ch


def _add(fld: Field, ch: Channel):
    fld.channels[ch.name] = ch


def _add_bsd_sum(fld: Field):
    q = [fld.channels.get(f"bsd_{k}") for k in ("NE", "NW", "SE", "SW")]
    if all(q):
        s = sum(c.data for c in q)
        _add(fld, Channel("bsd_sum", "bsd_sum", s.astype(np.float32), q[0].frame, q[0].group,
                          units="instrument signal (sum of 4 quadrants)", source="derived: NE+NW+SE+SW",
                          geometry_source=q[0].geometry_source,
                          notes=["topography cancels to first order; composition (Z) contrast dominates"]))


def _add_eds_total(fld: Field, cube_name="eds"):
    cb = fld.cubes.get(cube_name)
    if cb is None:
        return
    tot = cb.total_counts_map()
    _add(fld, Channel("eds_total", "eds_total", tot, cb.frame, cb.group, units="counts (0.2 keV-max)",
                      source=f"derived: sum of cube {cb.path.name}", geometry_source="EDS scan metadata"))


def load_brass(root=DATA_ROOT) -> dict[str, Field]:
    B = root / "FusionScope_Hackathon_Brass_Dataset_20261202/data/Brass"
    S = "SEM_BSD_AFM/"
    f = Field("brass", "main", "Two-phase Cu-Zn brass: 27.9 um SE/BSD field, 24 um AFM, 40 um EDS (90x90 cube)",
              reference_group="sem")
    _add(f, _channel(B, S + "sem_secondary_electron.tif", "se", "se", "sem"))
    for k in ("NE", "NW", "SE", "SW"):
        _add(f, _channel(B, S + f"bsd_{k}.tif", f"bsd_{k}", "bsd_quadrant", "sem"))
    _add(f, _channel(B, S + "composition_processed.tif", "bsd_composition", "bsd_composition", "sem",
                     notes=["instrument BSD composition (= quadrant sum)"]))
    _add(f, _channel(B, S + "height_shape_from_shading_processed.tif", "bsd_sfs_height", "bsd_height", "sem",
                     notes=["instrument shape-from-shading reconstruction (um, comparative only)"]))
    _add(f, _channel(B, S + "afm_height_trace_acquired.tif", "afm_trace", "afm_height", "afm",
                     notes=["raw acquired height, masked line-levelled by engine (level_afm)"]))
    _add(f, _channel(B, S + "afm_height_retrace_acquired.tif", "afm_retrace", "afm_height", "afm",
                     notes=["raw acquired height, masked line-levelled by engine (level_afm)"]))
    _add(f, _channel(B, S + "afm_height_trace_processed.tif", "afm_trace_instrument", "afm_height_instrument", "afm",
                     notes=["instrument line-detrend (order 1): shows plateau artefact on rows crossing the pit"]))
    for nm in ("afm_trace", "afm_retrace"):
        f.channels[nm].data = level_afm(f.channels[nm].data)
    _add(f, _channel(B, "EDS/eds_Cu_element_map.tif", "eds_Cu", "eds_map", "eds", element="Cu"))
    _add(f, _channel(B, "EDS/eds_Zn_element_map.tif", "eds_Zn", "eds_map", "eds", element="Zn"))
    cjs = json.loads((B / "EDS/eds_spectral_cube_metadata.json").read_text())
    cube = np.load(B / "EDS/eds_spectral_cube_counts.npy", mmap_mode="r")
    fr, _ = frame_from_sidecar(cjs, cube.shape[:2])
    f.cubes["eds"] = SpectralCube("eds", B / "EDS/eds_spectral_cube_counts.npy",
                                  np.load(B / "EDS/eds_spectral_energy_eV.npy"), fr, "eds",
                                  notes=["90x90 over 40x40 um; stored counts"], live_time_s=4038.3)
    pjs = json.loads((B / "EDS/eds_point_spectrum_counts.json").read_text())
    f.point_spectra["point"] = {"counts": np.load(B / "EDS/eds_point_spectrum_counts.npy"),
                                "energy": np.load(B / "EDS/eds_point_spectrum_energy_eV.npy"),
                                "metadata_keys": list(pjs.keys()), "location": "not established by sidecar"}
    _add_bsd_sum(f)
    _add_eds_total(f)
    f.notes += ["composition_raw / height_shape_from_shading_raw exports are all-NaN and are skipped",
                "provided *_feature_aligned_to_sem / *_on_sem_grid products are NOT used; registration is "
                "recomputed and compared with the provided anchor"]
    f.reg_specs = [
        RegSpec("afm", "sem", "afm_trace", "bsd_sfs_height", ("highpass", "gradmag"), (0.98, 0.99, 1.0, 1.01, 1.02)),
        RegSpec("eds", "sem", "eds_total", "bsd_composition", ("gradmag", "highpass"), highpass_um=4.0),
    ]
    sv = Field("brass", "survey", "Optional 30 um SE survey at a separate stage location", "sem")
    _add(sv, _channel(B, "optional_survey/Survey/sem_secondary_electron_survey.tif", "se", "se", "sem"))
    return {"main": f, "survey": sv}


def load_polymer(root=DATA_ROOT) -> dict[str, Field]:
    P = root / "FusionScope_Hackathon_Polymer_Dataset_20261202/data/Polymer"
    F = "fine_area/SEM_BSD_AFM/"
    f = Field("polymer", "fine", "PS/LDPE: 40 um SE/BSD/EDS field with nested 22 um AFM + FIRE", "bsd")
    for k in ("ne", "nw", "se", "sw"):
        _add(f, _channel(P, F + f"bsd_{k}.tif", f"bsd_{k.upper()}", "bsd_quadrant", "bsd"))
    _add(f, _channel(P, F + "bsd_composition.tif", "bsd_composition", "bsd_composition", "bsd"))
    _add(f, _channel(P, F + "bsd_height_shape_from_shading.tif", "bsd_sfs_height", "bsd_height", "bsd"))
    _add(f, _channel(P, F + "sem_se_7p5kV.tif", "se", "se", "sem"))
    _add(f, _channel(P, F + "sem_se_15kV.tif", "se_15kV", "se", "sem15"))
    _add(f, _channel(P, F + "afm_topography_trace.tif", "afm_trace", "afm_height", "afm",
                     notes=["raw height, masked line-levelled by engine (level_afm)"]))
    _add(f, _channel(P, F + "afm_topography_retrace.tif", "afm_retrace", "afm_height", "afm"))
    _add(f, _channel(P, F + "afm_topography_trace_processed.tif", "afm_trace_instrument", "afm_height_instrument", "afm"))
    _add(f, _channel(P, F + "fire_topography_trace.tif", "fire_topography", "fire_height", "fire",
                     notes=["raw FIRE-mode height, masked line-levelled by engine"]))
    for nm in ("afm_trace", "afm_retrace", "fire_topography"):
        f.channels[nm].data = level_afm(f.channels[nm].data)
    _add(f, _channel(P, F + "fire_stiffness_trace.tif", "fire_stiffness", "fire", "fire",
                     notes=["uncalibrated deflection sensitivity: relative only"]))
    _add(f, _channel(P, F + "fire_adhesion_trace.tif", "fire_adhesion", "fire", "fire",
                     notes=["uncalibrated deflection sensitivity: relative only"]))
    for p in sorted((P / "fine_area/EDS").glob("element_map_Z*.tif")):
        el = p.stem.split("_")[-1]
        _add(f, _channel(P, str(p.relative_to(P)), f"eds_{el}", "eds_map", "eds", element=el))
    cjs = json.loads((P / "fine_area/EDS/eds_spectral_cube_counts.json").read_text())
    cp = P / "fine_area/EDS/eds_spectral_cube_counts.npy"
    fr, _ = frame_from_sidecar(cjs, np.load(cp, mmap_mode="r").shape[:2])
    f.cubes["eds"] = SpectralCube("eds", cp, np.load(P / "fine_area/EDS/eds_spectral_energy_eV.npy"), fr, "eds",
                                  notes=["weak/noisy polymer EDS; Si substrate signal present"], live_time_s=4036.0)
    _add_bsd_sum(f)
    _add_eds_total(f)
    f.reg_specs = [
        RegSpec("sem", "bsd", "se", "bsd_composition", ("gradmag", "highpass"), max_shift_um=8),
        RegSpec("sem15", "bsd", "se_15kV", "bsd_composition", ("gradmag", "highpass"), max_shift_um=8),
        RegSpec("afm", "bsd", "afm_trace", "bsd_sfs_height", ("highpass", "gradmag"), (0.98, 0.99, 1.0, 1.01, 1.02)),
        RegSpec("fire", "afm", "fire_topography", "afm_trace", ("highpass",), max_shift_um=8),
        RegSpec("eds", "bsd", "eds_total", "bsd_composition", ("highpass", "gradmag"), highpass_um=4.0),
    ]
    G = "broad_area/SEM_BSD_AFM/"
    b = Field("polymer", "broad", "PS/LDPE broad area: 34 um SE/BSD with 22 um AFM + FIRE", "sem")
    _add(b, _channel(P, G + "sem_se_broad.tif", "se", "se", "sem"))
    for k in ("ne", "nw", "se", "sw"):
        _add(b, _channel(P, G + f"bsd_{k}_broad.tif", f"bsd_{k.upper()}", "bsd_quadrant", "sem"))
    _add(b, _channel(P, G + "bsd_composition_broad.tif", "bsd_composition", "bsd_composition", "sem"))
    _add(b, _channel(P, G + "bsd_height_broad.tif", "bsd_sfs_height", "bsd_height", "sem"))
    _add(b, _channel(P, G + "afm_topography_trace.tif", "afm_trace", "afm_height", "afm",
                     notes=["raw export; plane-levelled by engine"]))
    _add(b, _channel(P, G + "afm_topography_retrace.tif", "afm_retrace", "afm_height", "afm"))
    _add(b, _channel(P, G + "fire_stiffness_trace.tif", "fire_stiffness", "fire", "afm",
                     notes=["uncalibrated; relative only"]))
    _add(b, _channel(P, G + "fire_adhesion_trace.tif", "fire_adhesion", "fire", "afm",
                     notes=["uncalibrated; relative only"]))
    for nm in ("afm_trace", "afm_retrace"):
        b.channels[nm].data = level_afm(b.channels[nm].data)
    _add_bsd_sum(b)
    b.reg_specs = [RegSpec("afm", "sem", "afm_trace", "bsd_sfs_height", ("highpass", "gradmag"),
                           (0.98, 0.99, 1.0, 1.01, 1.02))]
    return {"fine": f, "broad": b}


def load_wire(root=DATA_ROOT) -> dict[str, Field]:
    W = root / "Wire_Dataset/data/Superconducting_Wire"
    A = "AFM_SEM_EDS/"
    f = Field("wire", "field_60um", "Nb3Sn wire: 60 um SE (4000 px) / AFM / EDS Cu,Nb,Sn,Ta + nested 20 um AFM", "sem")
    se = _channel(W, A + "se_60um_4000px.tif", "se", "se", "sem")
    se.data = se.data.reshape(2000, 2, 2000, 2).mean((1, 3))  # 2x2 binning: 0.03 um px, ample for 0.06 um EDS
    se.frame = Frame(se.frame.x0 + se.frame.px / 2, se.frame.y0 + se.frame.py / 2,
                     se.frame.x1 - se.frame.px / 2, se.frame.y1 - se.frame.py / 2, 2000, 2000)
    se.notes.append("2x2 binned from 4000 px on load (pixel centres re-computed)")
    _add(f, se)
    _add(f, _channel(W, A + "afm_topography_retrace_60um_500px.tif", "afm_trace", "afm_height", "afm60",
                     notes=["retrace channel (only one exported)"]))
    for el in ("Cu", "Nb", "Sn", "Ta"):
        _add(f, _channel(W, A + f"eds_{el}_60um_1000px.tif", f"eds_{el}", "eds_map", "eds", element=el))
    _add(f, _channel(W, A + "afm_topography_retrace_20um_500px.tif", "afm20_topography", "afm_height", "afm20"))
    _add(f, _channel(W, A + "afm_phase_retrace_20um_500px.tif", "afm20_phase", "afm_phase", "afm20"))
    for nm in ("afm_trace", "afm20_topography"):
        f.channels[nm].data = level_afm(f.channels[nm].data)
    f.notes += ["no BSD quadrants in wire set: topography evidence comes from AFM only",
                "AFM60 relief shows bundle-scale features ~1.5-2x larger than SE/EDS at nominal scale; no "
                "translation/scale (0.4-2.0) solution vs SE or vs the registered AFM20 is significant, so AFM60 stays "
                "at nominal coordinates (sigma 10 um)",
                "AFM20 registers directly to SE (offset ~(-5.3, -18.7) um from its stage frame, scale 1.0; the "
                "diagonal groove in AFM20 coincides with the SE crack); it is not chained through AFM60",
                "EDS maps are stored map intensity (max-normalised), not counts; no cube for this field"]
    f.reg_specs = [
        RegSpec("afm60", "sem", "afm_trace", "se", ("gradmag", "highpass"), (0.98, 0.99, 1.0, 1.01, 1.02)),
        RegSpec("eds", "sem", "eds_Nb", "se", ("highpass", "gradmag"), max_shift_um=15),
        # AFM20 -> SE directly: chaining through the unregistrable AFM60 fails (z~5); direct match z~11
        RegSpec("afm20", "sem", "afm20_topography", "se", ("highpass", "gradmag"), (0.98, 1.0, 1.02)),
    ]
    o = Field("wire", "overview_700um", "Nb3Sn wire 700 um SE/EDS overview (separate experiment)", "sem")
    _add(o, _channel(W, A + "se_700um_1000px.tif", "se", "se", "sem"))
    for el in ("C", "N", "O", "Al", "Si", "Cu", "Nb", "Sn"):
        _add(o, _channel(W, A + f"eds_{el}_700um_1000px.tif", f"eds_{el}", "eds_map", "eds", element=el))
    o.reg_specs = [RegSpec("eds", "sem", "eds_Nb", "se", ("highpass", "gradmag"), max_shift_um=60, highpass_um=20)]
    o.notes.append("not registered to the 60 um field (different experiment, per provider)")

    S = root / "Wire_EDS_Supplement_20261215"
    fields = {"field_60um": f, "overview_700um": o}
    for ring, sem_ref, extra_sem, eds_tag, cube_note in (
            ("ring1_200um", "r01_sem_se", ["r02_sem_se"], "r03", "snapshot of a partially updated frame (mixed frame numbers)"),
            ("ring2_440um", "r05_sem_se", ["r04_sem_se", "r07_sem_se"], "r06", "uniform frame number 9")):
        rf = Field("wire", ring, f"Wire EDS supplement {ring}: SE + EDS maps + spectrum image", "sem")
        _add(rf, _channel(S / ring, f"{sem_ref}.tif", sem_ref, "se", "sem"))
        for e in extra_sem:
            _add(rf, _channel(S / ring, f"{e}.tif", e, "se", f"sem_{e[:3]}"))
        for p in sorted((S / ring).glob(f"{eds_tag}_eds_*.tif")):
            el = p.stem.split("_")[-1]
            _add(rf, _channel(S / ring, p.name, f"eds_{el}", "eds_map", "eds", element=el))
        sjs = json.loads((S / ring / "spectra.json").read_text())
        ejs = json.loads(next((S / ring).glob(f"{eds_tag}_eds_*.json")).read_text())
        shp = sjs["shape"]
        fr, _ = frame_from_sidecar(ejs, shp[:2])
        rf.cubes["eds"] = SpectralCube("eds", S / ring / "spectra.npz", np.load(S / ring / "energy_nominal_eV.npy"),
                                       fr, "eds", member="spectra", notes=[cube_note, "nominal energy axis"])
        rf.notes.append("no Ta map stored: use spectra for Si-Ka / Ta-Ma overlap")
        _add_eds_total(rf)
        rf.reg_specs = [RegSpec("eds", "sem", "eds_Nb", sem_ref, ("highpass", "gradmag"), max_shift_um=30,
                                highpass_um=10)]
        rf.reg_specs += [RegSpec(f"sem_{e[:3]}", "sem", e, sem_ref, ("highpass", "gradmag"), max_shift_um=40,
                                 highpass_um=10) for e in extra_sem]
        fields[ring] = rf
    pjs = json.loads((S / "point_spectrum/spectra.json").read_text())
    fields["ring1_200um"].point_spectra["point"] = {
        "counts": np.load(S / "point_spectrum/spectra.npz")["spectra"].reshape(-1),
        "energy": np.load(S / "point_spectrum/energy_nominal_eV.npy").astype(float),
        "location": "not established by saved metadata", "note": pjs.get("energy_axis_note")}
    return fields


LOADERS: dict[str, Callable[..., dict[str, Field]]] = {"brass": load_brass, "polymer": load_polymer, "wire": load_wire}


# =============================================================================== registration
def _repr(a, method, pitch, highpass_um):
    """Registration representation on a resampled grid."""
    sig = max(highpass_um / pitch, 3.0)
    if method == "gradmag":
        s = nan_gaussian(a, 1.0)
        m = np.isfinite(s)
        f = np.where(m, s, np.nanmean(s) if m.any() else 0)
        g = np.hypot(ndi.sobel(f, 0), ndi.sobel(f, 1)).astype(np.float32)
        g[~ndi.binary_erosion(m, iterations=2)] = np.nan
        out = highpass(g, sig)
    elif method == "highpass":
        out = highpass(nan_gaussian(a, 0.7), sig)
    else:
        out = a.astype(np.float32)
    # clip outliers so a single bright inclusion cannot dominate the correlation
    v = out[np.isfinite(out)]
    if v.size:
        lo, hi = np.percentile(v, [0.5, 99.5])
        out = np.clip(out, lo, hi)
    return out


def masked_ncc_map(ref, tpl, min_overlap=0.3):
    """Masked NCC of template ``tpl`` over ``ref`` for every integer offset (FFT, 'full').
    Entry [r, c] corresponds to the template's top-left pixel at (r - th + 1, c - tw + 1)."""
    mr, mt = np.isfinite(ref), np.isfinite(tpl)
    f = np.where(mr, ref, 0).astype(np.float64)
    t = np.where(mt, tpl, 0).astype(np.float64)
    mrf, mtf = mr.astype(np.float64), mt.astype(np.float64)

    def corr(a, b):
        return fftconvolve(a, b[::-1, ::-1], mode="full")

    n = corr(mrf, mtf)
    sf, sf2 = corr(f, mtf), corr(f * f, mtf)
    st, st2 = corr(mrf, t), corr(mrf, t * t)
    sft = corr(f, t)
    nn = np.maximum(n, 1)
    num = sft - sf * st / nn
    den = np.sqrt(np.maximum(sf2 - sf ** 2 / nn, 1e-12) * np.maximum(st2 - st ** 2 / nn, 1e-12))
    out = num / den
    out[n < min_overlap * min(mt.sum(), mr.sum())] = np.nan
    return out


def _peak_stats(cmap, allowed=None, excl=5):
    c = cmap.copy()
    if allowed is not None:
        c[~allowed] = np.nan
    if not np.isfinite(c).any():
        return None
    i = np.nanargmax(c)
    r, cc = np.unravel_index(i, c.shape)
    peak = c[r, cc]
    v = c[np.isfinite(c)]
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med)) + 1e-9
    c2 = c.copy()
    c2[max(0, r - excl):r + excl + 1, max(0, cc - excl):cc + excl + 1] = np.nan
    second = np.nanmax(c2) if np.isfinite(c2).any() else np.nan
    # parabolic sub-pixel
    def sub(m1, m0, p1):
        d = m1 - 2 * m0 + p1
        return 0.0 if not np.isfinite(d) or d >= 0 else float(np.clip(0.5 * (m1 - p1) / d, -0.5, 0.5))
    dr = sub(c[r - 1, cc], peak, c[r + 1, cc]) if 0 < r < c.shape[0] - 1 else 0.0
    dc = sub(c[r, cc - 1], peak, c[r, cc + 1]) if 0 < cc < c.shape[1] - 1 else 0.0
    return {"r": r + dr, "c": cc + dc, "ri": int(r), "ci": int(cc), "peak": float(peak),
            "z": float((peak - med) / mad), "second": float(second),
            "ratio": float(peak / second) if second and second > 0 else float("inf")}


def _grid_for(frame: Frame, pitch: float):
    b = frame.bounds
    return Frame.from_bounds(b[0], b[1], b[2], b[3], pitch)


def _match(ref_ch: Channel, mov_ch: Channel, mov_frame: Frame, method: str, pitch: float,
           highpass_um: float, window=None, max_shift_um=None, ref_override=None):
    """Return (stats, offset_um(dx,dy), ref_grid, tpl_grid, cmap) for one template placement search."""
    rg = _grid_for(ref_ch.wframe, pitch)
    tg = _grid_for(mov_frame, pitch)
    ref = _repr(resample(ref_ch.data, ref_ch.wframe, rg), method, pitch, highpass_um) if ref_override is None else ref_override
    tpl = _repr(resample(mov_ch.data, mov_frame, tg), method, pitch, highpass_um)
    cmap = masked_ncc_map(ref, tpl)
    th, tw = tpl.shape
    # nominal index: template top-left in ref grid when offset == 0
    nr = (tg.y0 - rg.y0) / pitch + th - 1
    nc = (tg.x0 - rg.x0) / pitch + tw - 1
    allowed = None
    R, C = np.mgrid[0:cmap.shape[0], 0:cmap.shape[1]]
    if max_shift_um is not None:
        allowed = (np.abs(R - nr) * pitch <= max_shift_um) & (np.abs(C - nc) * pitch <= max_shift_um)
    if window is not None:  # (center_r, center_c, halfwidth) in this grid's index space
        w = (np.abs(R - window[0]) <= window[2]) & (np.abs(C - window[1]) <= window[2])
        allowed = w if allowed is None else (allowed & w)
    st = _peak_stats(cmap, allowed)
    if st is None:
        return None
    dx, dy = (st["c"] - nc) * pitch, (st["r"] - nr) * pitch
    return st, (dx, dy), rg, tg, (nr, nc), ref


def register_pair(ref_ch: Channel, mov_ch: Channel, spec: RegSpec, coarse_max_px=320, fine_max_px=1100):
    """Translation (+ scale sweep) registration of mov_ch onto ref_ch's registered frame."""
    rf, mf = ref_ch.wframe, mov_ch.frame
    ov = intersect_bounds(rf.bounds, mf.bounds)
    native = max(abs(rf.px), abs(mf.px))
    big = max(rf.width_um, rf.height_um, mf.width_um, mf.height_um)
    pc = max(native, big / coarse_max_px)
    pf = max(native, big / fine_max_px)
    hp_um = spec.highpass_um or max(1.0, 0.08 * min(mf.width_um, mf.height_um))
    trials = []
    for method in spec.methods:
        for s in spec.scales:
            mfs = mf.transformed(scale=s)
            res = _match(ref_ch, mov_ch, mfs, method, pc, hp_um, max_shift_um=spec.max_shift_um)
            if res is None:
                continue
            st, (dx, dy), *_ = res
            trials.append({"method": method, "scale": s, "coarse_pitch_um": pc, "dx_um": dx, "dy_um": dy, **st})
    out = {"moving_group": spec.moving_group, "target_group": spec.target_group,
           "moving_channel": mov_ch.name, "target_channel": ref_ch.name,
           "nominal_overlap_um2": _r((ov[1] - ov[0]) * (ov[3] - ov[2])) if ov else 0.0}
    if not trials:
        out.update(accepted=False, reason="no valid overlap", dx_um=0.0, dy_um=0.0, scale=1.0,
                   sigma_um=NOMINAL_SIGMA_UM)
        return out
    # best: highest z (significance), require z consistency across methods for confidence
    best = max(trials, key=lambda t: (t["z"], t["peak"]))
    unity = [t for t in trials if t["method"] == best["method"] and t["scale"] == 1.0]
    if best["scale"] != 1.0 and unity and best["peak"] - unity[0]["peak"] < 0.02:
        best = unity[0]  # do not adopt a scale change that barely helps
    # agreement between methods at the best scale
    others = [t for t in trials if t["scale"] == best["scale"] and t["method"] != best["method"]]
    agree = [math.hypot(t["dx_um"] - best["dx_um"], t["dy_um"] - best["dy_um"]) for t in others]

    # ---- fine stage around coarse solution
    s = best["scale"]
    mfs = mf.transformed(scale=s)
    rg = _grid_for(rf, pf)
    tg = _grid_for(mfs, pf)
    nr = (tg.y0 - rg.y0) / pf + tg.ny - 1
    nc = (tg.x0 - rg.x0) / pf + tg.nx - 1
    win = (nr + best["dy_um"] / pf, nc + best["dx_um"] / pf, max(3, int(math.ceil(2 * pc / pf))))
    fine = _match(ref_ch, mov_ch, mfs, best["method"], pf, hp_um, window=win)
    if fine is None:
        fst, (fdx, fdy) = best, (best["dx_um"], best["dy_um"])
        ref_fine = None
    else:
        fst, (fdx, fdy), rg, tg, _, ref_fine = fine

    # ---- tile consistency (2x2 sub-templates) for uncertainty
    tile_shifts = []
    if ref_fine is not None:
        tpl_full = _repr(resample(mov_ch.data, mfs, tg), best["method"], pf, hp_um)
        h2, w2 = tg.ny // 2, tg.nx // 2
        for (r0, c0) in ((0, 0), (0, w2), (h2, 0), (h2, w2)):
            sub = np.full_like(tpl_full, np.nan)
            sub[r0:r0 + h2, c0:c0 + w2] = tpl_full[r0:r0 + h2, c0:c0 + w2]
            if np.isfinite(sub).mean() < 0.1:
                continue
            cm = masked_ncc_map(ref_fine, sub, min_overlap=0.05)
            R, C = np.mgrid[0:cm.shape[0], 0:cm.shape[1]]
            cr, cc = nr + fdy / pf, nc + fdx / pf
            st = _peak_stats(cm, (np.abs(R - cr) <= 4) & (np.abs(C - cc) <= 4), excl=2)
            if st and st["peak"] > 0.1:
                tile_shifts.append(((st["c"] - nc) * pf, (st["r"] - nr) * pf))
    if len(tile_shifts) >= 2:
        ts = np.array(tile_shifts)
        tile_std = float(np.sqrt(ts.var(0).sum()))
        sigma = math.sqrt(tile_std ** 2 / len(ts) + (0.3 * pf) ** 2)
    else:
        tile_std, sigma = float("nan"), max(pf, 0.5 * pc)

    gates = {"z": best["z"] >= REG_MIN_Z, "ncc": best["peak"] >= REG_MIN_NCC, "ratio": best["ratio"] >= REG_MIN_RATIO,
             "method_agreement": not (agree and min(agree) > 3 * pc and best["z"] < REG_AGREE_Z_EXEMPT)}
    accepted = all(gates.values())
    out["gates_passed"] = gates
    out.update({
        "accepted": bool(accepted),
        "method": best["method"], "scale": s,
        "dx_um": float(fdx) if accepted else 0.0, "dy_um": float(fdy) if accepted else 0.0,
        "candidate_dx_um": _r(fdx), "candidate_dy_um": _r(fdy),
        "peak_ncc": _r(best["peak"]), "fine_peak_ncc": _r(fst["peak"]), "peak_z": _r(best["z"]),
        "peak_ratio": _r(best["ratio"]),
        "coarse_pitch_um": _r(pc), "fine_pitch_um": _r(pf),
        "method_agreement_um": [_r(a) for a in agree], "tile_shift_std_um": _r(tile_std),
        "n_tiles": len(tile_shifts),
        "sigma_um": _r(sigma) if accepted else NOMINAL_SIGMA_UM,
        "trials": [{k: (_r(v) if isinstance(v, float) else v) for k, v in t.items()
                    if k in ("method", "scale", "dx_um", "dy_um", "peak", "z", "ratio")} for t in trials],
    })
    if not accepted:
        out["reason"] = "correlation peak not significant / methods disagree; nominal coordinates kept"
    return out


def register_field(fld: Field, verbose=True):
    """Apply all RegSpecs in order. Each moving group's channels/cubes get a reg_frame."""
    # reference group: identity
    for c in fld.channels.values():
        c.reg_frame = None
    for cb in fld.cubes.values():
        cb.reg_frame = None
    fld.registration = {fld.reference_group: {"role": "reference", "dx_um": 0.0, "dy_um": 0.0, "scale": 1.0,
                                              "sigma_um": 0.0, "accepted": True}}
    for spec in fld.reg_specs:
        mov, tgt = fld.channels[spec.moving_channel], fld.channels[spec.target_channel]
        res = register_pair(tgt, mov, spec)
        # chain uncertainty from target group
        tsig = fld.registration.get(spec.target_group, {}).get("sigma_um", NOMINAL_SIGMA_UM)
        res["sigma_total_um"] = _r(math.hypot(res["sigma_um"], tsig))
        fld.registration[spec.moving_group] = res
        dx, dy, sc = res["dx_um"], res["dy_um"], res.get("scale", 1.0) if res["accepted"] else 1.0
        for c in fld.channels.values():
            if c.group == spec.moving_group:
                c.reg_frame = c.frame.transformed(dx, dy, sc)
        for cb in fld.cubes.values():
            if cb.group == spec.moving_group:
                cb.reg_frame = cb.frame.transformed(dx, dy, sc)
        if verbose:
            print(f"  [{fld.sample}/{fld.name}] {spec.moving_group:>8s} -> {spec.target_group:<6s} "
                  f"{'ACCEPT' if res['accepted'] else 'reject'} {res.get('method', '')} "
                  f"d=({res.get('candidate_dx_um')}, {res.get('candidate_dy_um')}) um "
                  f"scale={res.get('scale')} ncc={res.get('peak_ncc')} z={res.get('peak_z')} "
                  f"sigma={res['sigma_um']} um")
    return fld.registration


def group_sigma(fld: Field, group: str) -> float:
    r = fld.registration.get(group)
    if r is None:
        return NOMINAL_SIGMA_UM
    return float(r.get("sigma_total_um", r.get("sigma_um", NOMINAL_SIGMA_UM)) or 0.0)


# =============================================================================== shared grid
def analysis_grid(fld: Field, max_px=600) -> Frame:
    ref = fld.reference_channel().wframe
    pitch = max(abs(ref.px), max(ref.width_um, ref.height_um) / max_px)
    return _grid_for(ref, pitch)


def on_grid(fld: Field, name: str, grid: Frame):
    c = fld.channels[name]
    return resample(c.data, c.wframe, grid)


# =============================================================================== EDS helpers
def fwhm_ev(e):
    """Si-drift detector resolution model, 130 eV at Mn-Ka."""
    return float(np.sqrt(130.0 ** 2 + 2.42 * (max(e, 100.0) - 5894.0)))


def line_windows(e, energy_max=None):
    w = fwhm_ev(e)
    peak = (e - 0.6 * w, e + 0.6 * w)
    bl = (e - 2.0 * w, e - 1.4 * w)
    bh = (e + 1.4 * w, e + 2.0 * w)
    return peak, bl, bh


def net_counts(spectrum, energy, element, line=None):
    """Window-integrated net counts with linear background and Poisson sigma."""
    line = line or PRIMARY_LINE.get(element, "Ka")
    e = XRAY_LINES[element][line]
    if e > energy[-1] - 50:
        return None
    (p0, p1), (b0, b1), (h0, h1) = line_windows(e)

    def win(lo, hi):
        sel = (energy >= lo) & (energy < hi)
        return float(spectrum[sel].sum()), int(sel.sum())
    P, npk = win(p0, p1)
    BL, nl = win(max(b0, energy[0]), b1)
    BH, nh = win(h0, min(h1, energy[-1]))
    if npk == 0:
        return None
    nb = nl + nh
    bpb = (BL + BH) / max(nb, 1)
    B = bpb * npk
    net = P - B
    sig = math.sqrt(max(P, 0) + (npk / max(nb, 1)) ** 2 * max(BL + BH, 0))
    return {"element": element, "line": line, "energy_eV": e, "net": net, "sigma": sig,
            "peak_window": [_r(p0), _r(p1)], "background": B}


def identify_peaks(spectrum, energy, min_sigma=5.0, max_peaks=15):
    """Find significant peaks and match them to the line table (with overlap warnings)."""
    ev = float(np.median(np.diff(energy)))
    sm = ndi.gaussian_filter1d(spectrum.astype(float), max(1.0, 40.0 / ev))
    bg = ndi.minimum_filter1d(sm, int(max(5, 600 / ev)))
    bg = ndi.uniform_filter1d(bg, int(max(5, 600 / ev)))
    excess = sm - bg
    noise = np.sqrt(np.maximum(bg, 1.0) / max(1.0, 40.0 / ev))
    idx, props = find_peaks(excess, prominence=min_sigma * noise, distance=max(2, int(60 / ev)))
    sig = excess[idx] / noise[idx]
    order = np.argsort(-sig)[:max_peaks]
    peaks = []
    for k in order:
        e = float(energy[idx[k]])
        if e < 150:
            continue  # zero-energy noise peak
        tol = 0.6 * fwhm_ev(e)
        cands = sorted(((abs(e - le), el, ln, le) for el, lines in XRAY_LINES.items()
                        for ln, le in lines.items() if abs(e - le) <= tol), key=lambda t: t[0])
        peaks.append({"energy_eV": _r(e, 5), "significance_sigma": _r(sig[k], 3),
                      "net_height_counts": _r(excess[idx[k]], 4),
                      "candidates": [f"{el} {ln} ({le:.0f} eV)" for _, el, ln, le in cands[:3]],
                      "ambiguous": len({c[1] for c in cands}) > 1})
    # Detector artefacts: Si-escape (E - 1740 eV) and pile-up sum peaks of the strongest lines.
    parents = sorted([p for p in peaks if p["energy_eV"] > 1900], key=lambda p: -p["net_height_counts"])[:3]
    for pk in peaks:
        e, tol = pk["energy_eV"], 0.6 * fwhm_ev(pk["energy_eV"])
        arts = []
        for par in parents:
            if par is pk:
                continue
            ratio = pk["net_height_counts"] / max(par["net_height_counts"], 1e-9)
            if abs(e - (par["energy_eV"] - 1740)) <= tol and ratio < 0.1:
                arts.append(f"Si-escape of {par['energy_eV']:.0f} eV peak")
        for i, a in enumerate(parents):
            for b in parents[i:]:
                if abs(e - (a["energy_eV"] + b["energy_eV"])) <= tol and \
                        pk["net_height_counts"] < 0.05 * min(a["net_height_counts"], b["net_height_counts"]):
                    arts.append(f"sum peak {a['energy_eV']:.0f}+{b['energy_eV']:.0f} eV")
        if arts:
            pk["artifact_candidates"] = arts
            pk["likely_artifact"] = True
    return sorted(peaks, key=lambda p: p["energy_eV"])


# =============================================================================== BSD topography
def _quadrant_stack(fld: Field):
    qs = [fld.channels.get(f"bsd_{k}") for k in ("NE", "NW", "SE", "SW")]
    if not all(qs):
        return None
    return qs


def bsd_features(fld: Field, grid: Frame, smooth_um: float):
    """Normalised quadrant asymmetries + physics (u, v) on ``grid``."""
    qs = _quadrant_stack(fld)
    Q = [resample(c.data, c.wframe, grid) for c in qs]
    S = sum(Q)
    sig = smooth_um / abs(grid.px)
    N = [nan_gaussian(q / S, sig) for q in Q]
    N = [n - np.nanmean(n) for n in N]
    az = np.deg2rad([BSD_AZIMUTH_DEG[k] for k in ("NE", "NW", "SE", "SW")])
    u = sum(n * np.cos(a) for n, a in zip(N, az))
    v = sum(n * np.sin(a) for n, a in zip(N, az))
    return N, u, v, S


def _ridge_fit(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    A = Z.T @ Z + lam * len(Z) * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Z.T @ (y - y.mean()))
    return lambda Xn: ((Xn - mu) / sd) @ w + y.mean()


def _multiscale_features(N, u, v, S, grid, smooth_um):
    feats = []
    base = smooth_um / abs(grid.px)
    lnS = np.log(np.maximum(S, 1e-9))
    for k in (1.0, 2.0, 4.0):
        for n in N:
            feats.append(nan_gaussian(n, base * (k - 1) + 1e-3) if k > 1 else n)
        su, sv = (nan_gaussian(u, base * (k - 1)), nan_gaussian(v, base * (k - 1))) if k > 1 else (u, v)
        feats += [su, sv]
        ls = nan_gaussian(lnS, base * k)
        feats += [np.gradient(ls, axis=1), np.gradient(ls, axis=0)]  # composition-edge artefact terms
    return feats


def analyze_topography(fld: Field, grid: Frame | None = None, smooth_um=0.06, verbose=True):
    """BSD-quadrant -> slope -> height prediction vs AFM; discrepancy & attribution maps."""
    afm = fld.first("afm_height")
    qs = _quadrant_stack(fld)
    if afm is None or qs is None:
        return None
    if grid is None:
        # analysis on the BSD grid restricted to the full BSD field (cap ~700 px)
        bf = qs[0].wframe
        grid = _grid_for(bf, max(abs(bf.px), abs(afm.wframe.px) * 0.75, max(bf.width_um, bf.height_um) / 700))
    p = abs(grid.px)
    N, u, v, S = bsd_features(fld, grid, smooth_um)

    # AFM height & slopes: compute on native grid, then resample to analysis grid
    ah = afm.data.astype(np.float32)
    ahs = nan_gaussian(ah, smooth_um / abs(afm.wframe.px))
    gy, gx = np.gradient(ahs, abs(afm.wframe.py), abs(afm.wframe.px))
    A_h = resample(ah, afm.wframe, grid)
    A_sx = resample(gx, afm.wframe, grid)
    A_sy = resample(gy, afm.wframe, grid)
    cover = np.isfinite(A_h) & np.isfinite(S)
    cover = ndi.binary_erosion(cover, iterations=4)
    if cover.sum() < 2000:
        return {"error": "insufficient AFM/BSD overlap after registration", "overlap_px": int(cover.sum())}

    folds = block_bounds_mask(grid.shape, nblocks=4, nfold=4)
    rng = np.random.default_rng(0)

    # --- physics model: s = a*w + b (complex), w = u+iv or conj
    w_full = (u + 1j * v)
    s_full = (A_sx + 1j * A_sy)
    best_phys = None
    for mirror in (False, True):
        W = np.conj(w_full) if mirror else w_full
        oof = np.full(grid.shape, np.nan + 0j, dtype=np.complex64)
        for k in range(4):
            tr = cover & (folds != k) & np.isfinite(W)
            te = cover & (folds == k) & np.isfinite(W)
            if tr.sum() < 500 or te.sum() < 100:
                continue
            Xw = np.c_[W[tr], np.ones(tr.sum())]
            coef, *_ = np.linalg.lstsq(Xw, s_full[tr], rcond=None)
            oof[te] = coef[0] * W[te] + coef[1]
        r2x = fit_metrics(A_sx[cover], oof.real[cover], fit_affine=False).get("r2")
        r2y = fit_metrics(A_sy[cover], oof.imag[cover], fit_affine=False).get("r2")
        score = np.nanmean([r2x or -9, r2y or -9])
        if best_phys is None or score > best_phys["score"]:
            Xw = np.c_[W[cover], np.ones(cover.sum())]
            coef, *_ = np.linalg.lstsq(Xw, s_full[cover], rcond=None)
            best_phys = {"score": score, "mirror": mirror, "coef": coef, "oof": oof, "r2x": r2x, "r2y": r2y}
    a = best_phys["coef"][0]
    phys = {"model": "s = G*exp(i*theta)*w + b, w = sum_k n_k*exp(i*phi_k)" + (" (mirrored)" if best_phys["mirror"] else ""),
            "gain_G": _r(abs(a)), "rotation_theta_deg": _r(np.degrees(np.angle(a))),
            "cv_r2_slope_x": best_phys["r2x"], "cv_r2_slope_y": best_phys["r2y"]}

    # --- ridge model on multi-scale features
    feats = _multiscale_features(N, u, v, S, grid, smooth_um)
    F = np.stack(feats, -1).astype(np.float32)
    finite = np.all(np.isfinite(F), -1)
    cov2 = cover & finite
    idx_all = np.flatnonzero(cov2)
    oof_x = np.full(grid.shape, np.nan, np.float32)
    oof_y = np.full(grid.shape, np.nan, np.float32)
    lam_scores = {}
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        px_, py_ = np.full(grid.shape, np.nan, np.float32), np.full(grid.shape, np.nan, np.float32)
        for k in range(4):
            tr = np.flatnonzero(cov2 & (folds != k))
            te = np.flatnonzero(cov2 & (folds == k))
            if tr.size < 500 or te.size < 100:
                continue
            if tr.size > 150000:
                tr = rng.choice(tr, 150000, replace=False)
            Xtr = F.reshape(-1, F.shape[-1])[tr]
            fx = _ridge_fit(Xtr, A_sx.ravel()[tr], lam)
            fy = _ridge_fit(Xtr, A_sy.ravel()[tr], lam)
            Xte = F.reshape(-1, F.shape[-1])[te]
            px_.ravel()[te] = fx(Xte)
            py_.ravel()[te] = fy(Xte)
        sc = np.nanmean([fit_metrics(A_sx[cov2], px_[cov2], False).get("r2") or -9,
                         fit_metrics(A_sy[cov2], py_[cov2], False).get("r2") or -9])
        lam_scores[lam] = sc
        if sc >= max(lam_scores.values()):
            oof_x, oof_y, best_lam = px_, py_, lam
    tr = idx_all if idx_all.size <= 200000 else rng.choice(idx_all, 200000, replace=False)
    Xtr = F.reshape(-1, F.shape[-1])[tr]
    fx = _ridge_fit(Xtr, A_sx.ravel()[tr], best_lam)
    fy = _ridge_fit(Xtr, A_sy.ravel()[tr], best_lam)
    Fl = np.where(finite[..., None], F, 0).reshape(-1, F.shape[-1])
    full_x = fx(Fl).reshape(grid.shape).astype(np.float32)
    full_y = fy(Fl).reshape(grid.shape).astype(np.float32)
    ridge = {"model": "ridge on multi-scale normalised quadrants + composition-gradient terms",
             "n_features": int(F.shape[-1]), "lambda": best_lam,
             "cv_r2_slope_x": fit_metrics(A_sx[cov2], oof_x[cov2], False).get("r2"),
             "cv_r2_slope_y": fit_metrics(A_sy[cov2], oof_y[cov2], False).get("r2")}

    # --- slopes used for height: out-of-fold inside AFM cover, full model elsewhere
    use_x = np.where(np.isfinite(oof_x), oof_x, full_x)
    use_y = np.where(np.isfinite(oof_y), oof_y, full_y)
    valid = np.isfinite(S)
    h_bsd = frankot_chellappa(np.where(valid, use_x, 0), np.where(valid, use_y, 0), p, abs(grid.py))
    h_bsd[~valid] = np.nan

    # vendor SfS reconstruction
    sfs_ch = fld.first("bsd_height")
    h_sfs = resample(sfs_ch.data, sfs_ch.wframe, grid) if sfs_ch else None

    # --- height comparison: detrend (order 2) in AFM cover, then affine fit
    def detr(h):
        return poly_detrend(h, 2, mask=cover) if h is not None else None
    Ad, Bd = detr(A_h), detr(h_bsd)
    Sd = detr(h_sfs)
    hp_sig = 1.0 / p  # 1 um band-limit for "detail" comparison
    comp = {
        "bsd_ridge_height_vs_afm": fit_metrics(Ad[cover], Bd[cover]),
        "bsd_ridge_height_vs_afm_bandpass_lt1um": fit_metrics(highpass(Ad, hp_sig)[cover], highpass(Bd, hp_sig)[cover]),
    }
    if Sd is not None:
        comp["instrument_sfs_height_vs_afm"] = fit_metrics(Ad[cover], Sd[cover])
        comp["instrument_sfs_height_vs_afm_bandpass_lt1um"] = fit_metrics(highpass(Ad, hp_sig)[cover],
                                                                          highpass(Sd, hp_sig)[cover])
    # trace / retrace repeatability = AFM noise floor
    rt = fld.channels.get("afm_retrace")
    if rt is not None and afm.name == "afm_trace":
        R_h = resample(rt.data, rt.wframe, grid)
        d = poly_detrend(A_h - R_h, 2, mask=cover)
        comp["afm_trace_vs_retrace_rmse_um"] = _r(np.sqrt(np.nanmean(d[cover] ** 2)))

    # --- discrepancy maps (um), on AFM cover
    m = comp["bsd_ridge_height_vs_afm"]
    a_fit, b_fit = (m.get("scale_a") or 1.0), (m.get("offset_b") or 0.0)
    resid = np.where(cover, Ad - (a_fit * Bd + b_fit), np.nan).astype(np.float32)
    local_rms = np.sqrt(nan_gaussian(resid ** 2, 0.5 / p)).astype(np.float32)
    slope_resid = np.where(cover, np.hypot(A_sx - use_x, A_sy - use_y), np.nan).astype(np.float32)

    # --- predicted uncertainty of BSD slope outside AFM: |residual| ~ features (linear)
    unc_feats = [np.hypot(*np.gradient(nan_gaussian(np.log(np.maximum(S, 1e-9)), 1.5)))[..., None],
                 np.abs(robust_z(nan_gaussian(S, 1.5)))[..., None], np.hypot(full_x, full_y)[..., None]]
    U = np.concatenate(unc_feats, -1)
    okU = cover & np.all(np.isfinite(U), -1) & np.isfinite(slope_resid)
    if okU.sum() > 500:
        iu = np.flatnonzero(okU)
        iu = iu if iu.size < 100000 else rng.choice(iu, 100000, replace=False)
        fu = _ridge_fit(U.reshape(-1, 3)[iu], slope_resid.ravel()[iu], 1e-3)
        slope_unc = np.clip(fu(np.nan_to_num(U).reshape(-1, 3)).reshape(grid.shape), 0, None).astype(np.float32)
        slope_unc[~valid] = np.nan
    else:
        slope_unc = np.full(grid.shape, np.nan, np.float32)

    # --- contrast attribution
    attr = contrast_attribution(fld, grid, S=S, slope_mag_afm=np.where(cover, np.hypot(A_sx, A_sy), np.nan),
                                slope_mag_bsd=np.hypot(full_x, full_y))
    res = {
        "grid": grid.to_dict(), "afm_channel": afm.name, "smooth_um": smooth_um,
        "overlap_px": int(cover.sum()), "overlap_um2": _r(cover.sum() * p * abs(grid.py)),
        "physics_model": phys, "ridge_model": ridge, "height_comparison": comp,
        "notes": ["slopes evaluated out-of-fold (4 spatial-block folds); heights from integrated OOF slopes",
                  "heights compared after order-2 polynomial detrend in the AFM overlap; affine fit a*h+b reported",
                  "AFM 'processed' channels are line-detrended along x: dz/dy target is less reliable than dz/dx"],
        "attribution": attr["summary"],
        "_maps": {"grid": grid, "cover": cover, "afm_h": Ad, "bsd_h": Bd, "sfs_h": Sd, "resid": resid,
                  "local_rms": local_rms, "slope_resid": slope_resid, "slope_unc": slope_unc,
                  "afm_sx": A_sx, "afm_sy": A_sy, "bsd_sx": use_x, "bsd_sy": use_y,
                  "bsd_h_full": h_bsd, "S": S, **attr["maps"]},
    }
    if verbose:
        print(f"  [{fld.sample}/{fld.name}] topo: phys CV R2 (x,y)=({phys['cv_r2_slope_x']},{phys['cv_r2_slope_y']}) "
              f"ridge=({ridge['cv_r2_slope_x']},{ridge['cv_r2_slope_y']}) "
              f"height R2 ours={comp['bsd_ridge_height_vs_afm'].get('r2')} "
              f"sfs={comp.get('instrument_sfs_height_vs_afm', {}).get('r2')}")
    return res


def bsd_composition_maps(fld: Field, grid: Frame, smooth_um=0.06):
    """BSD-sum composition with its topography-predictable part removed.

    The quadrant sum still carries edge / slope contrast (shadowing, edge brightening, detector-direction
    dependent yield). We regress the high-passed sum on topographic quadrant features available everywhere,
    at two smoothing scales: isotropic terms (|w|, |w|^2, div(w) ~ curvature) and signed / anisotropic terms
    (u, v, u*v, u^2, v^2; w = u + iv is the normalised quadrant asymmetry), and keep the residual.
    Caveat: a high/low-Z boundary also creates quadrant asymmetry, so the signed terms can absorb a little
    genuine boundary composition contrast; we report the EDS cross-check so this can be judged.
    Returns raw, corrected and the variance fraction explained by topography features."""
    N, u, v, S = bsd_features(fld, grid, smooth_um)
    p = abs(grid.px)
    raw = highpass(nan_gaussian(S, 0.05 / p + 0.5), max(grid.nx, grid.ny) / 4)
    feats = []
    for s in (1.0, 3.0):
        su, sv = nan_gaussian(u, s), nan_gaussian(v, s)
        mag = np.hypot(su, sv)
        feats += [mag, mag ** 2, np.gradient(su, axis=1) + np.gradient(sv, axis=0),
                  su, sv, su * sv, su ** 2, sv ** 2]
    F = np.stack(feats, -1)
    ok = np.isfinite(raw) & np.all(np.isfinite(F), -1)
    idx = np.flatnonzero(ok)
    if idx.size < 500:
        return raw, raw, None
    if idx.size > 150000:
        idx = np.random.default_rng(0).choice(idx, 150000, replace=False)
    f = _ridge_fit(F.reshape(-1, F.shape[-1])[idx], raw.ravel()[idx], 1e-3)
    pred = f(np.nan_to_num(F).reshape(-1, F.shape[-1])).reshape(grid.shape)
    corr = np.where(ok, raw - pred, np.nan).astype(np.float32)
    r2 = 1 - np.nanvar(corr[ok]) / max(np.nanvar(raw[ok]), 1e-12)
    return raw.astype(np.float32), corr, _r(r2, 3)


def contrast_attribution(fld: Field, grid: Frame, S=None, slope_mag_afm=None, slope_mag_bsd=None, zt=2.0):
    """Per-pixel classes: 0 none, 1 composition, 2 topography, 3 mixed.
    Composition evidence: topography-corrected BSD sum (or EDS maps); topography evidence: AFM slope
    where measured, else BSD-predicted slope (lower confidence)."""
    p = abs(grid.px)
    comp_src, leak_r2, comp_raw = None, None, None
    if _quadrant_stack(fld) is not None:
        comp_raw, comp, leak_r2 = bsd_composition_maps(fld, grid)
        comp_src = "bsd_sum minus topography-predictable part"
    elif S is not None:
        comp = highpass(nan_gaussian(S, 0.05 / p + 0.5), max(grid.nx, grid.ny) / 4)
        comp_src = "bsd_sum"
    else:
        eds = [c for c in fld.by_kind("eds_map") if "empty" not in " ".join(c.notes)]
        if eds:
            Z = [robust_z(nan_gaussian(resample(c.data, c.wframe, grid), 0.5)) for c in eds]
            comp = np.nanmax(np.abs(np.stack(Z)), 0)
            comp_src = "eds_maps(max|z|)"
        else:
            comp = None
    if slope_mag_afm is None:
        afm = fld.first("afm_height")
        if afm is not None:
            hs = nan_gaussian(afm.data, 1.0)
            gy, gx = np.gradient(hs, abs(afm.wframe.py), abs(afm.wframe.px))
            slope_mag_afm = resample(np.hypot(gx, gy), afm.wframe, grid)
    cz = np.abs(robust_z(comp)) if comp is not None else np.full(grid.shape, np.nan, np.float32)
    tz_afm = robust_z(slope_mag_afm) if slope_mag_afm is not None else np.full(grid.shape, np.nan, np.float32)
    tz_bsd = robust_z(slope_mag_bsd) if slope_mag_bsd is not None else np.full(grid.shape, np.nan, np.float32)
    topo_src = np.where(np.isfinite(tz_afm), 1, np.where(np.isfinite(tz_bsd), 2, 0)).astype(np.int8)
    tz = np.where(np.isfinite(tz_afm), tz_afm, tz_bsd)
    C, T = cz > zt, tz > zt
    cls = np.zeros(grid.shape, np.int8)
    cls[C & ~T] = 1
    cls[T & ~C] = 2
    cls[C & T] = 3
    cls[~np.isfinite(cz) & ~np.isfinite(tz)] = -1
    valid = cls >= 0
    frac = ({name: _r((cls[valid] == k).mean()) for k, name in ((1, "composition"), (2, "topography"), (3, "mixed"))}
            if valid.any() else {})
    leak, leak_raw, leak_m, leak_raw_m, steep_info = None, None, None, None, None
    if comp is not None and slope_mag_afm is not None:
        ok = np.isfinite(comp) & np.isfinite(slope_mag_afm)
        if ok.sum() > 100:
            leak = _r(np.corrcoef(np.abs(comp[ok]), slope_mag_afm[ok])[0, 1])
            # matrix-only: exclude the steepest walls (top 2 % AFM slope, dilated by 0.5 um)
            thr = float(np.nanpercentile(slope_mag_afm[ok], 98))
            steep = ndi.binary_dilation(np.nan_to_num(slope_mag_afm) > thr, iterations=max(1, int(round(0.5 / p))))
            okm = ok & ~steep
            steep_info = {"slope_threshold_p98": _r(thr), "excluded_fraction_of_overlap": _r(1 - okm.sum() / ok.sum())}
            if okm.sum() > 100:
                leak_m = _r(np.corrcoef(np.abs(comp[okm]), slope_mag_afm[okm])[0, 1])
            if comp_raw is not None:
                ok2 = ok & np.isfinite(comp_raw)
                leak_raw = _r(np.corrcoef(np.abs(comp_raw[ok2]), slope_mag_afm[ok2])[0, 1])
                okm2 = ok2 & ~steep
                if okm2.sum() > 100:
                    leak_raw_m = _r(np.corrcoef(np.abs(comp_raw[okm2]), slope_mag_afm[okm2])[0, 1])
    return {"summary": {"composition_source": comp_src,
                        "topography_source": ("AFM slope where measured, BSD-predicted slope elsewhere"
                                              if slope_mag_bsd is not None else "AFM slope") if
                        (slope_mag_afm is not None or slope_mag_bsd is not None) else None,
                        "z_threshold": zt, "class_fractions": frac,
                        "bsd_sum_variance_explained_by_topography_features": leak_r2,
                        "raw_bsd_sum_vs_afm_slope_corr": leak_raw,
                        "corrected_composition_vs_afm_slope_corr": leak,
                        "raw_bsd_sum_vs_afm_slope_corr_matrix_only": leak_raw_m,
                        "corrected_composition_vs_afm_slope_corr_matrix_only": leak_m,
                        "matrix_only_definition": steep_info,
                        "afm_covered_fraction": _r((topo_src == 1).mean())},
            "maps": {"comp_z": cz, "topo_z": tz, "attribution": cls, "topo_source": topo_src}}


# =============================================================================== ROI extraction
def _regions(mask, min_px, max_frac=0.35):
    lab, n = ndi.label(mask)
    if n == 0:
        return []
    sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    out = []
    for i, s in enumerate(sizes, start=1):
        if s >= min_px and s <= max_frac * mask.size:
            out.append(lab == i)
    return out


def _otsu(v):
    v = v[np.isfinite(v)]
    hist, edges = np.histogram(v, 256)
    p = hist / hist.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    mt = mu[-1]
    sb = (mt * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    k = np.nanargmax(sb)
    sep = sb[k] / max(np.var(v), 1e-12)  # between-class / total variance (0..1)
    return (edges[k] + edges[k + 1]) / 2, float(sep)


def build_maps(fld: Field, grid: Frame, topo: dict | None):
    """Evidence maps on the analysis grid used by ROI detectors & metrics."""
    p = abs(grid.px)
    maps: dict[str, np.ndarray] = {}
    if _quadrant_stack(fld) is not None:
        raw, corr, _ = bsd_composition_maps(fld, grid)
        maps["bsd_comp_raw_z"] = robust_z(nan_gaussian(raw, 0.1 / p))
        maps["bsd_comp_z"] = robust_z(nan_gaussian(corr, 0.1 / p))  # topography-corrected
    se = fld.first("se")
    if se:
        maps["se_z"] = robust_z(highpass(nan_gaussian(resample(se.data, se.wframe, grid), 0.1 / p + 0.5),
                                         max(grid.shape) / 8))
    afm = fld.first("afm_height")
    if afm:
        h = resample(afm.data, afm.wframe, grid)
        cov = np.isfinite(h)
        if cov.sum() > 100:
            hd = poly_detrend(h, 2, mask=cov)
            maps["afm_h"] = hd
            maps["afm_h_z"] = robust_z(highpass(hd, 3.0 / p))
    if topo and "_maps" in topo:
        tm = topo["_maps"]
        g2 = tm["grid"]
        for k_src, k_dst in (("local_rms", "bsd_afm_resid_rms"), ("resid", "bsd_afm_resid"), ("bsd_h_full", "bsd_h"),
                             ("slope_unc", "bsd_slope_unc"), ("attribution", "attribution")):
            arr = tm[k_src].astype(np.float32)
            maps[k_dst] = resample(arr, g2, grid, order=0 if k_dst == "attribution" else 1,
                                   antialias=k_dst != "attribution")
        maps["bsd_h_z"] = robust_z(highpass(maps["bsd_h"], 3.0 / p))
    else:
        at = contrast_attribution(fld, grid)
        maps["attribution"] = at["maps"]["attribution"].astype(np.float32)
    # EDS element maps
    for c in fld.by_kind("eds_map"):
        if "empty" in " ".join(c.notes):
            continue
        maps[f"eds_{c.element}"] = resample(c.data, c.wframe, grid)
    cb = fld.cubes.get("eds")
    if cb is not None and fld.sample == "brass":
        cu, _ = cb.window_map(*line_windows(XRAY_LINES["Cu"]["Ka"])[0])
        zn, _ = cb.window_map(*line_windows(XRAY_LINES["Zn"]["Ka"])[0])
        frac = (zn / np.maximum(cu + zn, 1)).astype(np.float32)
        maps["eds_zn_fraction"] = resample(frac, cb.wframe, grid, antialias=False)
        maps["eds_zn_fraction_sigma"] = resample(np.sqrt(frac * (1 - frac) / np.maximum(cu + zn, 1)).astype(np.float32),
                                                 cb.wframe, grid, antialias=False)
        thr, sep = _otsu(nan_gaussian(maps["eds_zn_fraction"], 2.0))
        maps["eds_phase_zn_rich"] = np.where(np.isfinite(maps["eds_zn_fraction"]),
                                             (nan_gaussian(maps["eds_zn_fraction"], 2.0) > thr).astype(np.float32), np.nan)
    return maps


def composition_cross_check(fld: Field, grid: Frame, maps: dict):
    """Does BSD composition agree with EDS? Correlate raw and topography-corrected BSD composition
    (smoothed to the EDS pixel) with each EDS evidence map."""
    if "bsd_comp_z" not in maps:
        return None
    eds_ch = fld.first("eds_map", "eds_total")
    if eds_ch is None:
        return None
    p = abs(grid.px)
    s = max(0.5, 0.5 * abs(eds_ch.wframe.px) / p)
    raw, corr = nan_gaussian(maps["bsd_comp_raw_z"], s), nan_gaussian(maps["bsd_comp_z"], s)
    out = {"smoothing_to_eds_pixel_um": _r(abs(eds_ch.wframe.px))}
    keys = [k for k in maps if k.startswith("eds_") and not k.endswith("sigma") and not k.startswith("eds_phase")]
    for k in keys:
        e = maps[k]
        ok = np.isfinite(e) & np.isfinite(raw) & np.isfinite(corr)
        if ok.sum() < 200 or np.nanstd(e[ok]) == 0:
            continue
        out[k] = {"r_raw_bsd": _r(np.corrcoef(raw[ok], e[ok])[0, 1], 3),
                  "r_topography_corrected_bsd": _r(np.corrcoef(corr[ok], e[ok])[0, 1], 3), "n_px": int(ok.sum())}
    return out


def extract_rois(fld: Field, grid: Frame, maps: dict, topo: dict | None, max_rois=25):
    """Two-tier candidates: *context* regions (EDS phases, large areas) and *feature* regions
    (compact anomalies). Features merge only with comparable-size overlapping features; much
    smaller overlapping candidates become sub-features (supporting evidence); context regions
    containing a feature are attached as context labels."""
    p = abs(grid.px)
    min_px = max(8, int((0.25 / p) ** 2))
    cands = []

    def add(mask_list, trigger, zmap, label, family, context=False):
        for m in mask_list:
            strength = float(np.nanmean(np.abs(zmap[m]))) if zmap is not None else 3.0
            cands.append({"mask": m, "triggers": {trigger: _r(strength, 3)}, "labels": {label},
                          "families": {family}, "context": context})

    sm = lambda z, s=1.0: nan_gaussian(z, s)
    if "bsd_comp_z" in maps:
        z = sm(maps["bsd_comp_z"])
        add(_regions(z > 3, min_px), "bsd_composition_high", z, "BSD Z-bright (topography-corrected)", "bsd")
        add(_regions(z < -3, min_px), "bsd_composition_low", z, "BSD Z-dark (topography-corrected)", "bsd")
    if "afm_h_z" in maps:
        z = sm(maps["afm_h_z"])
        add(_regions(z > 3, min_px), "afm_protrusion", z, "AFM protrusion", "afm")
        add(_regions(z < -3, min_px), "afm_depression", z, "AFM depression", "afm")
    if "bsd_h_z" in maps:
        z = sm(maps["bsd_h_z"])
        nocov = ~np.isfinite(maps.get("afm_h", np.full(grid.shape, np.nan)))
        add([m & nocov for m in _regions((np.abs(z) > 3.5) & nocov, min_px)], "bsd_predicted_relief_no_afm", z,
            "BSD-predicted relief outside AFM", "bsd_topo")
    if "bsd_afm_resid_rms" in maps:
        z = robust_z(maps["bsd_afm_resid_rms"])
        add(_regions(z > 4, min_px), "bsd_afm_discrepancy", z, "BSD vs AFM height discrepancy", "discrepancy")
    if "bsd_comp_z" not in maps and "se_z" in maps:
        z = sm(maps["se_z"], 1.5)
        add(_regions(np.abs(z) > 3.5, min_px), "se_contrast", z, "SE contrast feature", "se")
    # EDS: two-phase segmentation (context) or enrichment hot-spots (features)
    eds_keys = [k for k in maps if k.startswith("eds_") and not k.endswith("sigma") and not k.startswith("eds_phase")]
    if "eds_zn_fraction" in maps:
        eds_keys = ["eds_zn_fraction"]
    for k in eds_keys:
        v = sm(maps[k], 2.0)
        if not np.isfinite(v).any() or np.nanstd(v) == 0:
            continue
        name = "Zn" if k == "eds_zn_fraction" else k[4:]
        thr, sep = _otsu(v)
        z = robust_z(v)
        if sep >= 0.5:
            hi = (v > thr) & np.isfinite(v)
            lo = (v <= thr) & np.isfinite(v)
            pos = {"Zn": ("Zn-rich phase", "Cu-rich phase")}.get(name, (f"{name}-rich phase", f"{name}-poor phase"))
            add(_regions(hi, min_px * 4, max_frac=0.95), f"{k}_phase_high", z, pos[0], "eds", context=True)
            add(_regions(lo, min_px * 4, max_frac=0.95), f"{k}_phase_low", z, pos[1], "eds", context=True)
        add(_regions(z > 3.5, min_px * 2), f"{k}_hotspot", z, f"{name} enriched spot", "eds")

    n_tot = grid.ny * grid.nx
    for c in cands:
        if c["mask"].sum() > 0.1 * n_tot:
            c["context"] = True
    feats = sorted([c for c in cands if not c["context"]], key=lambda c: -max(c["triggers"].values()))
    ctxs = [c for c in cands if c["context"]]
    rois = []
    for c in feats:
        a = c["mask"].sum()
        placed = False
        for r in rois:
            inter = (r["mask"] & c["mask"]).sum()
            if inter == 0:
                continue
            ra = r["mask"].sum()
            if inter > 0.3 * min(a, ra) and 1 / 3 <= a / ra <= 3:           # same feature
                r["triggers"].update(c["triggers"])
                r["labels"] |= c["labels"]
                r["families"] |= c["families"]
                placed = True
                break
            if a < ra / 3 and inter > 0.5 * a:                                # sub-feature
                for t, s in c["triggers"].items():
                    r["subfeatures"][t] = r["subfeatures"].get(t, 0) + 1
                r["families"] |= c["families"]
                placed = True
                break
        if not placed and rois:
            union = np.zeros_like(c["mask"])
            for r in rois:
                union |= r["mask"]
            if (union & c["mask"]).sum() > 0.5 * a:  # large halo around existing features -> surrounding evidence
                for r in rois:
                    if (r["mask"] & c["mask"]).sum() > 0.5 * r["mask"].sum():
                        for t, sv in c["triggers"].items():
                            r["triggers"][f"surrounding:{t}"] = sv
                        r["families"] |= c["families"]
                placed = True
        if not placed:
            rois.append({**c, "mask": c["mask"].copy(), "triggers": dict(c["triggers"]), "labels": set(c["labels"]),
                         "families": set(c["families"]), "subfeatures": {}, "context_labels": set()})
    for c in ctxs:  # context ROIs (merge near-duplicates by IoU)
        for r in [r for r in rois if r["context"]]:
            inter = (r["mask"] & c["mask"]).sum()
            if inter > 0.5 * ((r["mask"] | c["mask"]).sum()):
                r["triggers"].update(c["triggers"])
                r["labels"] |= c["labels"]
                break
        else:
            rois.append({**c, "mask": c["mask"].copy(), "triggers": dict(c["triggers"]), "labels": set(c["labels"]),
                         "families": set(c["families"]), "subfeatures": {}, "context_labels": set()})
    for r in rois:
        if r["context"]:
            continue
        a = r["mask"].sum()
        for c in ctxs:
            if (r["mask"] & c["mask"]).sum() > 0.5 * a:
                r["context_labels"] |= c["labels"]
    a0 = (8 * p) ** 2
    for r in rois:
        area = r["mask"].sum() * p * abs(grid.py)
        s = sum(min(v, 10.0) for v in r["triggers"].values()) + 0.5 * sum(min(n, 4) for n in r["subfeatures"].values())
        nf = len(r["families"])
        base = 1 - math.exp(-s / 8.0)
        r["interest"] = min(1.0, base * (0.4 + 0.6 * area / (area + a0)) * (1 + 0.15 * (nf - 1)))
        if r["context"]:
            r["interest"] *= 0.8  # phases are context: still listed, ranked below compact multi-modal features
    rois.sort(key=lambda r: -r["interest"])
    ctx_keep = [r for r in rois if r["context"]][:6]
    feat_keep = [r for r in rois if not r["context"]][: max_rois - len(ctx_keep)]
    return sorted(feat_keep + ctx_keep, key=lambda r: -r["interest"])


def _annulus(mask, width_px):
    d = ndi.binary_dilation(mask, iterations=max(1, int(width_px)))
    return d & ~ndi.binary_dilation(mask, iterations=1)


def roi_metrics(fld: Field, grid: Frame, maps: dict, roi: dict, rid: int):
    p, m = abs(grid.px), roi["mask"]
    rr, cc = np.nonzero(m)
    x, y = grid.pix_to_world(rr, cc)
    area = m.sum() * p * abs(grid.py)
    eqd = 2 * math.sqrt(area / math.pi)
    ring = _annulus(m, max(2, 0.5 * eqd / p))
    out: dict[str, Any] = {
        "roi_id": rid, "labels": sorted(roi["labels"]), "triggers": roi["triggers"],
        "type": "context region" if roi.get("context") else "feature",
        "evidence_families": sorted(roi.get("families", [])),
        "subfeature_counts": roi.get("subfeatures", {}),
        "context": sorted(roi.get("context_labels", [])),
        "interest": _r(roi["interest"], 3),
        "centroid_um": [_r(x.mean(), 7), _r(y.mean(), 7)],
        "bbox_um": [_r(x.min() - p / 2, 7), _r(x.max() + p / 2, 7), _r(y.min() - p / 2, 7), _r(y.max() + p / 2, 7)],
        "area_um2": _r(area), "equiv_diameter_um": _r(eqd),
    }
    # coverage per modality
    cov = {}
    for k, ch in fld.channels.items():
        fr = ch.wframe
        cr, ccol = fr.world_to_pix(x, y)
        cov[k] = _r(np.mean((cr >= -0.5) & (cr <= fr.ny - 0.5) & (ccol >= -0.5) & (ccol <= fr.nx - 0.5)), 3)
    out["coverage"] = cov
    afm_cov = max([v for k, v in cov.items() if fld.channels[k].kind == "afm_height"] or [0.0])
    eds_cov = max([v for k, v in cov.items() if fld.channels[k].kind in ("eds_map", "eds_total")] or [0.0])
    bsd_cov = max([v for k, v in cov.items() if fld.channels[k].kind == "bsd_quadrant"] or [0.0])

    def contrast(key):
        a = maps.get(key)
        if a is None:
            return None
        i, o = a[m], a[ring]
        i, o = i[np.isfinite(i)], o[np.isfinite(o)]
        if i.size < 3 or o.size < 3:
            return None
        return {"inside_mean": _r(i.mean()), "ring_mean": _r(o.mean()), "delta": _r(i.mean() - o.mean()),
                "inside_std": _r(i.std()), "n_inside": int(i.size)}
    ev = {}
    for k in ("bsd_comp_z", "se_z", "afm_h", "bsd_h", "bsd_afm_resid_rms"):
        cval = contrast(k)
        if cval:
            ev[k] = cval
    for k in [k for k in maps if k.startswith("eds_") and not k.endswith("sigma")]:
        cval = contrast(k)
        if cval:
            if k == "eds_zn_fraction" and "eds_zn_fraction_sigma" in maps:
                sg = maps["eds_zn_fraction_sigma"][m]
                sg = sg[np.isfinite(sg)]
                # EDS pixels are coarse: count independent EDS pixels in the ROI
                cb = fld.cubes["eds"]
                n_eff = max(1.0, area / (abs(cb.wframe.px) * abs(cb.wframe.py)))
                se_mean = float(np.mean(sg)) / math.sqrt(n_eff) if sg.size else float("nan")
                cval["sigma_inside_mean"] = _r(se_mean)
                cval["z_vs_ring"] = _r((cval["delta"] or 0) / max(se_mean * math.sqrt(2), 1e-9))
            ev[k] = cval
    out["evidence"] = ev
    if "eds_phase_zn_rich" in maps:
        ph = maps["eds_phase_zn_rich"][m]
        ph = ph[np.isfinite(ph)]
        if ph.size:
            out["eds_phase"] = {"zn_rich_fraction": _r(ph.mean(), 3), "cu_rich_fraction": _r(1 - ph.mean(), 3)}
    if "bsd_afm_resid" in maps:
        # scan-line diagnostic: fraction of residual variance explained by per-row means
        res = np.where(m, maps["bsd_afm_resid"], np.nan)
        rows_ok = np.isfinite(res).sum(1) >= 3
        if rows_ok.sum() >= 3:
            rm = np.nanmean(res[rows_ok], 1)
            vals = res[rows_ok]
            fin = np.isfinite(vals)
            tot = np.nanvar(vals)
            if tot > 0:
                row_var = np.var(np.broadcast_to(rm[:, None], vals.shape)[fin])
                out["bsd_afm_residual_rowwise_fraction"] = _r(row_var / tot, 3)
    # topography metrics (AFM)
    if "afm_h" in maps:
        h = maps["afm_h"][m]
        h = h[np.isfinite(h)]
        if h.size > 5:
            out["afm_topography"] = {"rq_nm": _r(1000 * h.std()), "peak_to_valley_nm": _r(1000 * (h.max() - h.min())),
                                     "mean_rel_ring_nm": _r(1000 * (ev.get("afm_h", {}).get("delta") or 0)),
                                     "covered_fraction": _r(h.size / m.sum(), 3)}
    # attribution inside ROI
    if "attribution" in maps:
        a = maps["attribution"][m]
        a = a[np.isfinite(a) & (a >= 0)]
        if a.size:
            fr = {n: _r((a == k).mean(), 3) for k, n in ((0, "none"), (1, "composition"), (2, "topography"), (3, "mixed"))}
            out["contrast_attribution"] = fr
            dom = max(("composition", "topography", "mixed"), key=lambda n: fr[n] or 0)
            out["dominant_contrast"] = dom if (fr[dom] or 0) > 0.15 else "weak/undetermined"
    # ---- uncertainty components (0 = certain, 1 = uncertain)
    sig_afm = group_sigma(fld, fld.first("afm_height").group) if fld.first("afm_height") else NOMINAL_SIGMA_UM
    eds_ch = fld.first("eds_map", "eds_total")
    sig_eds = group_sigma(fld, eds_ch.group) if eds_ch else NOMINAL_SIGMA_UM
    sig_reg = max(sig_afm if afm_cov > 0 else 0.0, sig_eds if eds_cov > 0 else 0.0)
    u = {}
    u["registration"] = _r(min(1.0, sig_reg / max(0.5 * eqd, 1e-6)), 3)
    present = [afm_cov > 0.5, eds_cov > 0.5, bsd_cov > 0.5 or fld.first("bsd_quadrant") is None]
    u["coverage"] = _r(1 - sum(present) / len(present), 3)
    ca = out.get("contrast_attribution")
    if ca:
        c_, t_, mx = ca["composition"] or 0, ca["topography"] or 0, ca["mixed"] or 0
        tot = c_ + t_ + mx
        u["attribution"] = _r(1.0 if tot < 0.05 else (mx + min(c_, t_)) / tot, 3)
    zr = ev.get("eds_zn_fraction", {}).get("z_vs_ring")
    if zr is not None:
        u["eds_counting"] = _r(1 / (1 + (abs(zr) / 3) ** 2), 3)
    elif eds_cov > 0:
        eds_pitch = max(abs(eds_ch.wframe.px), 1e-9)
        u["eds_sampling"] = _r(min(1.0, (2 * eds_pitch) / max(eqd, 1e-6)), 3)
    if "bsd_afm_resid_rms" in ev and out.get("afm_topography"):
        pv = (out["afm_topography"]["peak_to_valley_nm"] or 0) / 1000
        u["bsd_afm_discrepancy"] = _r(min(1.0, (ev["bsd_afm_resid_rms"]["inside_mean"] or 0) / max(pv / 2, 1e-4)), 3)
    if afm_cov < 0.5 and "bsd_slope_unc" in maps:
        su = maps["bsd_slope_unc"][m]
        su = su[np.isfinite(su)]
        if su.size:
            u["bsd_only_topography"] = _r(min(1.0, float(np.mean(su)) / 0.05), 3)
    weights = {"registration": 1.0, "coverage": 1.0, "attribution": 0.8, "eds_counting": 0.6, "eds_sampling": 0.6,
               "bsd_afm_discrepancy": 0.8, "bsd_only_topography": 0.8}
    tot_w = sum(weights[k] for k in u)
    out["uncertainty"] = {"components": u, "score": _r(sum(weights[k] * (u[k] or 0) for k in u) / max(tot_w, 1e-9), 3),
                          "registration_sigma_um": _r(sig_reg)}
    out["priority"] = _r(out["interest"] * (0.35 + 0.65 * out["uncertainty"]["score"]), 3)
    out["recommendation"] = recommend(fld, out, eqd, afm_cov, eds_cov, sig_reg)
    return out


def recommend(fld, roi, eqd, afm_cov, eds_cov, sig_reg):
    recs = []
    fov = max(2.0, round(3 * eqd + 4 * sig_reg, 1))
    ca = roi.get("contrast_attribution") or {}
    topo_relevant = (ca.get("topography") or 0) + (ca.get("mixed") or 0) > 0.2 or any(
        "afm" in t or "relief" in t or "discrepancy" in t for t in roi["triggers"])
    comp_relevant = (ca.get("composition") or 0) + (ca.get("mixed") or 0) > 0.2 or any(
        "composition" in t or "eds" in t for t in roi["triggers"])
    no_topo_evidence = fld.first("afm_height") is None and fld.first("bsd_quadrant") is None
    if no_topo_evidence:
        se_only = any(t.startswith("se_") for t in roi["triggers"]) and not any("eds" in t for t in roi["triggers"])
        topo_relevant = se_only
    if afm_cov < 0.5 and topo_relevant:
        recs.append({"measurement": "AFM topography", "fov_um": fov, "pixel_nm": _r(max(5, 1000 * eqd / 60)),
                     "why": ("SE contrast not explained by EDS composition; no topography channel in this field"
                             if no_topo_evidence else "no AFM coverage; relief is inferred from BSD only")})
    if comp_relevant:
        eds_ch = fld.first("eds_map", "eds_total")
        eds_px = abs(eds_ch.wframe.px) if eds_ch else None
        if eds_cov < 0.5 or eds_px is None:
            recs.append({"measurement": "EDS map", "fov_um": fov, "pixel_um": _r(max(0.05, eqd / 12)),
                         "why": "composition contrast seen in BSD/SE but no EDS coverage"})
        elif eds_px > eqd / 4:
            recs.append({"measurement": "EDS point spectrum or fine EDS map", "fov_um": fov,
                         "pixel_um": _r(max(0.05, eqd / 12)), "at_um": roi["centroid_um"],
                         "why": f"existing EDS pixel ({eds_px:.2f} um) undersamples a {eqd:.2f} um feature"})
        elif (roi["uncertainty"]["components"].get("eds_counting") or 0) > 0.5:
            recs.append({"measurement": "longer-dwell EDS", "fov_um": fov,
                         "why": "EDS difference vs surroundings not significant at current counts"})
    if (roi["uncertainty"]["components"].get("bsd_afm_discrepancy") or 0) > 0.5:
        rowwise = (roi.get("bsd_afm_residual_rowwise_fraction") or 0) > 0.5
        recs.append({"measurement": "slow high-resolution AFM" + (" (re-level / rescan along y)" if rowwise else ""),
                     "fov_um": max(1.0, round(1.5 * eqd, 1)),
                     "pixel_nm": _r(max(3, 1000 * eqd / 100)),
                     "why": ("residual is scan-line structured: AFM line artefact suspected rather than BSD error"
                             if rowwise else "BSD-reconstructed and AFM heights disagree: check tip convolution / "
                             "shadowing / composition-induced BSD asymmetry")})
    if (roi["uncertainty"]["components"].get("registration") or 0) > 0.5:
        recs.append({"measurement": "correlated re-acquisition (SE + target modality in one saved region)",
                     "fov_um": fov, "why": f"registration sigma {sig_reg:.2f} um is large relative to feature size"})
    if not recs:
        recs.append({"measurement": "none needed (well characterised)", "why": "low uncertainty across channels"})
    return recs


# =============================================================================== pipeline
class FieldAnalysis:
    """Full analysis of one field: registration, topography, maps, ROIs."""

    def __init__(self, fld: Field, verbose=True):
        self.field = fld
        self.verbose = verbose
        register_field(fld, verbose)
        self.topography = analyze_topography(fld, verbose=verbose)
        self.grid = analysis_grid(fld)
        self.maps = build_maps(fld, self.grid, self.topography)
        self.composition_check = composition_cross_check(fld, self.grid, self.maps)
        rois = extract_rois(fld, self.grid, self.maps, self.topography)
        self.roi_masks = {i + 1: r["mask"] for i, r in enumerate(rois)}
        self.rois = [roi_metrics(fld, self.grid, self.maps, r, i + 1) for i, r in enumerate(rois)]
        self.rois.sort(key=lambda r: -(r["priority"] or 0))

    def roi(self, rid):
        for r in self.rois:
            if r["roi_id"] == rid:
                return r
        raise KeyError(f"ROI {rid} not found in {self.field.sample}/{self.field.name}")

    def summary(self):
        topo = None
        if self.topography:
            topo = {k: v for k, v in self.topography.items() if k != "_maps"}
        return {"field": self.field.summary(), "analysis_grid": self.grid.to_dict(), "topography": topo,
                "composition_cross_check": self.composition_check,
                "n_rois": len(self.rois),
                "roi_table": [{k: r[k] for k in ("roi_id", "type", "labels", "context", "centroid_um", "area_um2",
                                                 "dominant_contrast", "interest", "priority") if k in r}
                              | {"uncertainty": r["uncertainty"]["score"],
                                 "recommendation": r["recommendation"][0]["measurement"]} for r in self.rois]}

    def save(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(self.summary(), indent=1, default=json_default))
        (out_dir / "rois.json").write_text(json.dumps(self.rois, indent=1, default=json_default))


# =============================================================================== rendering
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def short_units(u: str, maxlen: int = 22) -> str:
    """Compact unit label: drop parenthetical/explanatory tails instead of clipping mid-word.
    'a.u. (stored EDS map intensity...)' -> 'a.u.', 'Instrument signal; physical units ...' -> 'instrument signal'."""
    u = (u or "").strip()
    if not u:
        return "a.u."
    head = re.split(r"\s*[(;]", u, maxsplit=1)[0].strip() or u
    if len(head) > maxlen:
        words, out = head.split(), ""
        for w in words:
            if len(out) + len(w) + 1 > maxlen:
                break
            out = f"{out} {w}".strip()
        head = (out or head[:maxlen]) + "..."
    if head.startswith("Instrument"):
        head = "i" + head[1:]
    return head


def _disp(a, lo=1, hi=99):
    v = a[np.isfinite(a)]
    if v.size == 0:
        return None, None
    return np.percentile(v, lo), np.percentile(v, hi)


def _draw_rois(ax, rois, ids=None, color="cyan"):
    import matplotlib.patches as mp
    for r in rois:
        if ids is not None and r["roi_id"] not in ids:
            continue
        x0, x1, y0, y1 = r["bbox_um"]
        if r.get("type") == "context region":
            cx, cy = r["centroid_um"]
            ax.text(cx, cy, f"C{r['roi_id']}", color="yellow", fontsize=7, ha="center",
                    bbox=dict(fc="black", alpha=0.4, pad=0.5, lw=0), clip_on=True)
            continue
        ax.add_patch(mp.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=1.0))
        ax.text(x0, y0, str(r["roi_id"]), color=color, fontsize=7, va="bottom", ha="left",
                bbox=dict(fc="black", alpha=0.5, pad=0.5, lw=0), clip_on=True)


ATTR_COLORS = ["#d9d9d9", "#1f77b4", "#ff7f0e", "#9467bd"]  # none / composition / topography / mixed


def _attr_cmap():
    from matplotlib.colors import ListedColormap
    return ListedColormap(ATTR_COLORS)


CMAPS = {"fire_height": "viridis", "afm_height_instrument": "viridis", "se": "gray", "bsd_quadrant": "gray", "bsd_sum": "magma", "bsd_composition": "magma", "bsd_height": "viridis",
         "afm_height": "viridis", "afm_phase": "twilight", "fire": "plasma", "eds_map": "inferno", "eds_total": "inferno"}


def render_channels(fa: FieldAnalysis, channels: list[str] | None, out: Path, box_um=None, roi_ids=None,
                    show_rois=True, ncols=3, title=None, dpi=110):
    """Grid of channels resampled to a common world window (box_um = [xmin,xmax,ymin,ymax])."""
    plt = _plt()
    fld = fa.field
    channels = channels or [c for c in ("se", "bsd_sum", "bsd_sfs_height", "afm_trace", "eds_total") if c in fld.channels]
    if not channels:
        ref = fld.reference_channel().name
        channels = [ref] + [c for c in fld.channels if c != ref][:5]
    extra = [c for c in channels if c not in fld.channels and c not in fa.maps]
    if extra:
        raise KeyError(f"unknown channels {extra}; available: {sorted(fld.channels)} + maps {sorted(fa.maps)}")
    g = fa.grid
    if box_um is not None:
        xmin, xmax, ymin, ymax = box_um
        pitch = max(abs(g.px) / 4, (xmax - xmin) / 500)
        for c in channels:
            if c in fld.channels:
                pitch = max(min(pitch, (xmax - xmin) / 120), abs(fld.channels[c].wframe.px) * 0.5)
        g = Frame.from_bounds(xmin, xmax, ymin, ymax, min(pitch, (xmax - xmin) / 120))
    n = len(channels)
    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.2 * nrows), squeeze=False, layout="constrained")
    for ax, c in zip(axes.ravel(), channels):
        if c in fld.channels:
            ch = fld.channels[c]
            a = resample(ch.data, ch.wframe, g)
            cmap, units = CMAPS.get(ch.kind, "gray"), ch.units
        else:
            src = fa.maps[c]
            a = resample(src, fa.grid, g, order=0 if c == "attribution" else 1)
            cmap, units = ("tab10" if c == "attribution" else "coolwarm"), "map"
        if c == "attribution":
            im = ax.imshow(np.where(a >= 0, a, np.nan), extent=g.extent, cmap=_attr_cmap(), vmin=-0.5, vmax=3.5,
                           interpolation="nearest")
            ax.set_title("attribution: grey none / blue comp / orange topo / purple mixed", fontsize=8)
        else:
            lo, hi = _disp(a)
            im = ax.imshow(a, extent=g.extent, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title(f"{c} [{short_units(units)}]", fontsize=9)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        if show_rois:
            _draw_rois(ax, fa.rois, roi_ids)
        ax.set_xlim(g.bounds[0], g.bounds[1])
        ax.set_ylim(g.bounds[3], g.bounds[2])
        ax.set_xlabel("x (um)", fontsize=8)
        ax.set_ylabel("y (um)", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(title or f"{fld.sample}/{fld.name}: registered channels (world um, display contrast only)", fontsize=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def render_topography(fa: FieldAnalysis, out: Path):
    plt = _plt()
    t = fa.topography
    if not t or "_maps" not in t:
        return None
    M, g = t["_maps"], t["_maps"]["grid"]
    cover = M["cover"]
    rows, cols = np.nonzero(cover)
    sub = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    xs, ys = g.xs[sub[1]], g.ys[sub[0]]
    ext = [xs[0], xs[-1], ys[-1], ys[0]]
    hc = t["height_comparison"]
    panels = [("AFM height (detrended, um)", M["afm_h"], "viridis"),
              (f"BSD ridge height (OOF)  R2={hc['bsd_ridge_height_vs_afm'].get('r2')}", M["bsd_h"], "viridis")]
    if M.get("sfs_h") is not None:
        panels.append((f"instrument SfS height  R2={hc.get('instrument_sfs_height_vs_afm', {}).get('r2')}", M["sfs_h"], "viridis"))
    panels += [("residual AFM - a*BSD (um)", M["resid"], "coolwarm"),
               ("local residual RMS (um)", M["local_rms"], "magma"),
               ("attribution: grey none / blue comp / orange topo / purple mixed", M["attribution"].astype(float), "attr")]
    fig, axes = plt.subplots(2, 4, figsize=(19, 9))
    for ax, (ttl, a, cm) in zip(axes.ravel(), panels):
        aa = np.where(cover, a, np.nan)[sub]
        if cm == "attr":
            im = ax.imshow(np.where(aa >= 0, aa, np.nan), extent=ext, cmap=_attr_cmap(), vmin=-0.5, vmax=3.5,
                           interpolation="nearest")
        else:
            lo, hi = _disp(aa, 1, 99)
            if cm == "coolwarm":
                m_ = max(abs(lo), abs(hi))
                lo, hi = -m_, m_
            im = ax.imshow(aa, extent=ext, cmap=cm, vmin=lo, vmax=hi)
            plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(ttl, fontsize=9)
        ax.tick_params(labelsize=7)
    # slope scatter
    ax = axes.ravel()[len(panels)]
    ok = cover & np.isfinite(M["bsd_sx"]) & np.isfinite(M["afm_sx"])
    idx = np.flatnonzero(ok)
    idx = np.random.default_rng(0).choice(idx, min(20000, idx.size), replace=False)
    ax.hexbin(M["afm_sx"].ravel()[idx], M["bsd_sx"].ravel()[idx], gridsize=60, bins="log", cmap="Blues")
    lim = np.percentile(np.abs(M["afm_sx"].ravel()[idx]), 99)
    ax.plot([-lim, lim], [-lim, lim], "r--", lw=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("AFM dz/dx")
    ax.set_ylabel("BSD-predicted dz/dx (OOF)")
    ax.set_title(f"slope x: ridge CV R2={t['ridge_model']['cv_r2_slope_x']}", fontsize=9)
    for a in axes.ravel()[len(panels) + 1:]:
        a.axis("off")
    fig.suptitle(f"{fa.field.sample}/{fa.field.name}: BSD-reconstructed topography vs AFM", fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=95)
    plt.close(fig)
    return out


def render_registration(fa: FieldAnalysis, out: Path):
    """Edge overlays for each registered pair (target gray, moving edges in colour)."""
    plt = _plt()
    fld = fa.field
    specs = fld.reg_specs
    if not specs:
        return None
    fig, axes = plt.subplots(1, len(specs), figsize=(5.2 * len(specs), 5), squeeze=False)
    for ax, sp in zip(axes.ravel(), specs):
        tgt, mov = fld.channels[sp.target_channel], fld.channels[sp.moving_channel]
        ov = intersect_bounds(tgt.wframe.bounds, mov.wframe.bounds) or tgt.wframe.bounds
        pitch = max(abs(tgt.wframe.px), abs(mov.wframe.px), (ov[1] - ov[0]) / 600)
        g = Frame.from_bounds(*ov, pitch)
        T = resample(tgt.data, tgt.wframe, g)
        Mv = resample(mov.data, mov.wframe, g)
        Mg = _repr(Mv, "gradmag", pitch, 1.0)
        lo, hi = _disp(T)
        ax.imshow(T, extent=g.extent, cmap="gray", vmin=lo, vmax=hi)
        lo2, hi2 = _disp(Mg, 60, 99.5)
        ax.imshow(np.where(Mg > lo2, Mg, np.nan), extent=g.extent, cmap="autumn", alpha=0.6, vmin=lo2, vmax=hi2)
        r = fld.registration.get(sp.moving_group, {})
        ax.set_title(f"{sp.moving_channel} edges on {sp.target_channel}\n"
                     f"{'accepted' if r.get('accepted') else 'REJECTED (nominal)'} d=({r.get('candidate_dx_um')},"
                     f"{r.get('candidate_dy_um')}) um, NCC={r.get('peak_ncc')}, sigma={r.get('sigma_um')} um", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def render_spectrum(energy, spectra: dict[str, np.ndarray], peaks: list, out: Path, title="", emax=None):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for lab, s in spectra.items():
        ax.semilogy(energy / 1000, np.maximum(s, 0.5), lw=0.8, label=lab)
    for pk in peaks:
        e = pk["energy_eV"] / 1000
        ax.axvline(e, color="gray", lw=0.5, ls=":")
        lab = pk["candidates"][0].split(" (")[0] if pk["candidates"] else "?"
        ax.text(e, ax.get_ylim()[1] * 0.6, lab + ("*" if pk["ambiguous"] else ""), rotation=90, fontsize=7, ha="right")
    ax.set_xlim(0, (emax or energy[-1]) / 1000)
    ax.set_xlabel("energy (keV, nominal axis)")
    ax.set_ylabel("counts (log)")
    ax.legend(fontsize=8)
    ax.set_title(title + "   (* = overlapping line candidates)", fontsize=9)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


# =============================================================================== agent toolbox
class CorrelativeToolbox:
    """JSON-in / JSON-out tools for an LLM vision agent. PNG outputs are written under
    ``out_root/<sample>/<field>/`` and returned as paths."""

    def __init__(self, root: Path = DATA_ROOT, out_root: Path = OUT_ROOT, verbose=False):
        self.root, self.out_root, self.verbose = Path(root), Path(out_root), verbose
        self._fields: dict[str, dict[str, Field]] = {}
        self._analyses: dict[tuple[str, str], FieldAnalysis] = {}

    # ---- internals
    def _field(self, sample, field) -> Field:
        if sample not in LOADERS:
            raise KeyError(f"unknown sample {sample!r}; choose from {list(LOADERS)}")
        if sample not in self._fields:
            self._fields[sample] = LOADERS[sample](self.root)
        if field not in self._fields[sample]:
            raise KeyError(f"unknown field {field!r} for {sample}; choose from {list(self._fields[sample])}")
        return self._fields[sample][field]

    def analysis(self, sample, field) -> FieldAnalysis:
        key = (sample, field)
        if key not in self._analyses:
            fa = FieldAnalysis(self._field(sample, field), verbose=self.verbose)
            fa.save(self._dir(sample, field))
            self._analyses[key] = fa
        return self._analyses[key]

    def _dir(self, sample, field):
        d = self.out_root / sample / field
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ---- tools
    def list_fields(self):
        out = []
        for s in LOADERS:
            if s not in self._fields:
                self._fields[s] = LOADERS[s](self.root)
            for fname, f in self._fields[s].items():
                kinds = {c.kind for c in f.channels.values()}
                out.append({"sample": s, "field": fname, "description": f.description,
                            "channels": sorted(f.channels), "has_afm": "afm_height" in kinds,
                            "has_bsd_quadrants": "bsd_quadrant" in kinds, "has_eds_cube": bool(f.cubes),
                            "has_point_spectrum": bool(f.point_spectra)})
        return out

    def field_summary(self, sample, field):
        fa = self.analysis(sample, field)
        s = fa.summary()
        s["available_maps"] = sorted(fa.maps)
        return s

    def registration_report(self, sample, field):
        fa = self.analysis(sample, field)
        png = render_registration(fa, self._dir(sample, field) / "registration.png")
        rep = {"registration": fa.field.registration, "png": str(png) if png else None}
        if sample == "brass" and field == "main":
            rep["comparison_with_provided_anchor"] = brass_anchor_check(fa.field)
        return rep

    def topography_report(self, sample, field):
        fa = self.analysis(sample, field)
        if not fa.topography or "_maps" not in fa.topography:
            return {"available": False, "reason": (fa.topography or {}).get("error",
                    "field lacks BSD quadrants and/or AFM topography"),
                    "attribution": contrast_attribution(fa.field, fa.grid)["summary"]}
        png = render_topography(fa, self._dir(sample, field) / "topography_comparison.png")
        return {"available": True, **{k: v for k, v in fa.topography.items() if k != "_maps"}, "png": str(png)}

    def render(self, sample, field, channels=None, roi_id=None, box_um=None, margin_um=None, name=None):
        fa = self.analysis(sample, field)
        ids = None
        if roi_id is not None:
            r = fa.roi(int(roi_id))
            x0, x1, y0, y1 = r["bbox_um"]
            mg = margin_um if margin_um is not None else max(1.0, 0.75 * max(x1 - x0, y1 - y0))
            box_um = [x0 - mg, x1 + mg, y0 - mg, y1 + mg]
            ids = None
        tag = name or (f"roi{roi_id}" if roi_id is not None else ("box" if box_um else "overview"))
        tag += "_" + "-".join((channels or ["default"])[:6])
        out = self._dir(sample, field) / f"render_{re.sub(r'[^A-Za-z0-9_-]+', '', tag)[:80]}.png"
        render_channels(fa, channels, out, box_um=box_um, roi_ids=ids)
        return {"png": str(out), "box_um": box_um}

    def list_rois(self, sample, field, sort_by="priority", top_k=10, label_contains=None, requires_afm=None):
        fa = self.analysis(sample, field)
        rs = fa.rois
        if label_contains:
            rs = [r for r in rs if any(label_contains.lower() in l.lower() for l in r["labels"])
                  or any(label_contains.lower() in t.lower() for t in r["triggers"])]
        if requires_afm is not None:
            rs = [r for r in rs if ("afm_topography" in r) == bool(requires_afm)]
        key = {"priority": lambda r: -(r["priority"] or 0), "uncertainty": lambda r: -(r["uncertainty"]["score"] or 0),
               "interest": lambda r: -(r["interest"] or 0), "area": lambda r: -(r["area_um2"] or 0)}.get(sort_by)
        rs = sorted(rs, key=key) if key else rs
        return [{k: r.get(k) for k in ("roi_id", "labels", "centroid_um", "area_um2", "equiv_diameter_um",
                                       "dominant_contrast", "interest", "priority")}
                | {"uncertainty": r["uncertainty"]["score"], "afm_rq_nm": (r.get("afm_topography") or {}).get("rq_nm"),
                   "top_recommendation": r["recommendation"][0]["measurement"]} for r in rs[: int(top_k)]]

    def roi_metrics(self, sample, field, roi_id):
        return self.analysis(sample, field).roi(int(roi_id))

    def spectrum(self, sample, field, roi_id=None, box_um=None, point=False, elements=None):
        fa = self.analysis(sample, field)
        fld = fa.field
        d = self._dir(sample, field)
        if point:
            ps = next(iter(fld.point_spectra.values()), None)
            if ps is None:
                return {"error": "no point spectrum in this field"}
            e, s = ps["energy"], ps["counts"].astype(float)
            peaks = identify_peaks(s, e)
            png = render_spectrum(e, {"point spectrum": s}, peaks, d / "spectrum_point.png",
                                  f"{sample}/{field} point spectrum (location: {ps.get('location')})")
            return {"peaks": peaks, "total_counts": _r(s.sum()), "location": ps.get("location"), "png": str(png)}
        cb = fld.cubes.get("eds")
        if cb is None:
            # map-only field: ROI mean of each element map vs surroundings
            if roi_id is None:
                return {"error": "no spectrum image in this field; pass roi_id for map-based element contrast"}
            r = fa.roi(int(roi_id))
            return {"spectrum_available": False,
                    "map_based_element_contrast": {k: v for k, v in r["evidence"].items() if k.startswith("eds_")},
                    "note": "stored EDS map intensity, not counts/concentration"}
        fr = cb.wframe
        if roi_id is not None:
            gm = fa.roi_masks[int(roi_id)].astype(np.float32)
            m = resample(gm, fa.grid, fr, antialias=False) > 0.3
            if m.sum() == 0:  # sub-pixel ROI: take the EDS pixel at the centroid
                cx, cy = fa.roi(int(roi_id))["centroid_um"]
                rr, cc = fr.world_to_pix(cx, cy)
                m = np.zeros(fr.shape, bool)
                if 0 <= rr < fr.ny and 0 <= cc < fr.nx:
                    m[int(round(float(rr))), int(round(float(cc)))] = True
        elif box_um is not None:
            xs, ys = fr.xs, fr.ys
            m = ((xs[None, :] >= box_um[0]) & (xs[None, :] <= box_um[1]) & (ys[:, None] >= box_um[2]) & (ys[:, None] <= box_um[3]))
        else:
            m = np.ones(fr.shape, bool)
        if m.sum() == 0:
            return {"error": "ROI/box does not overlap the EDS spectrum image"}
        ring = _annulus(m, 2) if m.sum() < m.size * 0.5 else None
        s_in, n_in = cb.sum_spectrum(m)
        spectra = {f"inside ({n_in} px)": s_in}
        res = {"n_pixels_inside": n_in, "eds_pixel_um": _r(abs(fr.px)),
               "registration_sigma_um": _r(group_sigma(fld, cb.group))}
        if ring is not None and ring.sum():
            s_out, n_out = cb.sum_spectrum(ring)
            spectra[f"ring ({n_out} px), scaled"] = s_out * n_in / max(n_out, 1)
        peaks = identify_peaks(s_in, cb.energy)
        res["peaks"] = peaks
        els = elements or sorted({c.split()[0] for p in peaks for c in p["candidates"][:1]} |
                                 ({"Cu", "Zn"} if sample == "brass" else set()))
        quant = []
        for el in els:
            if el not in XRAY_LINES:
                continue
            a = net_counts(s_in, cb.energy, el)
            if a is None:
                continue
            row = {"element": el, "line": a["line"], "net_counts_per_px": _r(a["net"] / n_in),
                   "sigma_per_px": _r(a["sigma"] / n_in)}
            if ring is not None and ring.sum():
                b = net_counts(s_out, cb.energy, el)
                if b is not None:
                    ri, ro = a["net"] / n_in, b["net"] / n_out
                    si, so = a["sigma"] / n_in, b["sigma"] / n_out
                    row.update({"ring_net_counts_per_px": _r(ro), "enrichment_ratio": _r(ri / ro if ro else float("nan")),
                                "z_inside_vs_ring": _r((ri - ro) / math.hypot(si, so) if si or so else 0)})
            quant.append(row)
        res["element_windows"] = quant
        res["note"] = "window integrals with linear background; not standards-based quantification"
        tag = f"roi{roi_id}" if roi_id is not None else ("box" if box_um else "full")
        res["png"] = str(render_spectrum(cb.energy, spectra, peaks, d / f"spectrum_{tag}.png",
                                         f"{sample}/{field} EDS {tag}", emax=min(cb.energy[-1], 20000)))
        return res


def brass_anchor_check(fld: Field):
    """Compare our AFM registration with the package's hand-anchored feature alignment."""
    js = json.loads((DATA_ROOT / "FusionScope_Hackathon_Brass_Dataset_20261202/data/Brass/metadata/"
                     "cross_modal_registration.json").read_text())["afm_to_sem"]
    afm, sem = fld.channels["afm_trace"], fld.channels["se"]
    ax_, ay_ = js["anchor_afm_xy_pixels"]
    sx_, sy_ = js["anchor_sem_xy_pixels"]
    world_sem = sem.wframe.pix_to_world(sy_, sx_)
    ours = afm.wframe.pix_to_world(ay_, ax_)
    nominal = afm.frame.pix_to_world(ay_, ax_)
    return {"anchor_afm_px_xy": [ax_, ay_],
            "provided_anchor_world_um": [_r(world_sem[0], 7), _r(world_sem[1], 7)],
            "our_registration_world_um": [_r(ours[0], 7), _r(ours[1], 7)],
            "nominal_world_um": [_r(nominal[0], 7), _r(nominal[1], 7)],
            "ours_minus_provided_um": [_r(ours[0] - world_sem[0]), _r(ours[1] - world_sem[1])],
            "nominal_minus_provided_um": [_r(nominal[0] - world_sem[0]), _r(nominal[1] - world_sem[1])]}
