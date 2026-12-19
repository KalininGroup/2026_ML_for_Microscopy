"""Timed raster trajectory, distorted-height-map generation and image metrics.

Sign convention
---------------
At nominal pixel coordinate ``(x_j, y_i)`` and pixel-centre timestamp
``t_ij``, the distorted height map is sampled as::

    z_dist[i, j] = z_ref(x_j - d_x(t_ij), y_i - d_y(t_ij)) + d_z(t_ij)

where ``d_x, d_y`` are in um and ``d_z`` is in nm.  This follows from
``d = u_surface - u_tip``: when the sample moves +x relative to the tip, a
surface feature at material coordinate ``X_f`` is encountered when the
nominal tip coordinate is ``x_j = X_f + d_x``.  Thus a positive lateral
drift shifts features toward +x / +y in the recorded map.  A positive
``d_z`` raises apparent topography.

Trajectory convention
---------------------
Trace-only raster scan, row-major in time: slow axis y (row ``i``), fast axis
x (column ``j``).  The pixel timestamp is the centre of the pixel dwell::

    t_ij = t_start + i * (N_x * dt_pixel + t_flyback) + (j + 0.5) * dt_pixel

Line time is ``N_x * dt_pixel + t_flyback``; the full scan window is
``N_y * line_time``.  No map is recorded during flyback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .surface import SurfaceReference


@dataclass(frozen=True)
class RasterGeometry:
    nx: int
    ny: int
    fov_x_um: float
    fov_y_um: float
    pixel_dwell_s: float
    flyback_s: float
    t_start_s: float
    mode: str = "trace_only"

    @classmethod
    def from_config(cls, scan_cfg: Mapping[str, Any], scan_start_s: float | None = None) -> "RasterGeometry":
        grid = scan_cfg.get("grid", {})
        timing = scan_cfg.get("timing", {})
        nx = int(grid.get("nx", 256))
        ny = int(grid.get("ny", 256))
        fov_x = float(grid.get("fov_x_um", 4.0))
        fov_y = float(grid.get("fov_y_um", 4.0))
        if nx < 16 or ny < 16 or nx > 2048 or ny > 2048:
            raise ValueError("Scan grid dimensions must lie in [16, 2048].")
        if fov_x <= 0 or fov_y <= 0:
            raise ValueError("Field of view must be positive.")
        dwell = float(timing.get("pixel_dwell_s", 0.002))
        flyback = float(timing.get("flyback_s", 0.004))
        if dwell <= 0 or flyback < 0:
            raise ValueError("pixel_dwell_s must be > 0 and flyback_s >= 0.")
        t_start = float(timing.get("t_start_s", 0.0) if scan_start_s is None else scan_start_s)
        if t_start < 0:
            raise ValueError("Scan start time must be non-negative.")
        mode = str(timing.get("mode", "trace_only"))
        if mode != "trace_only":
            raise ValueError("Only trace_only raster mode is implemented in this scope freeze.")
        return cls(nx, ny, fov_x, fov_y, dwell, flyback, t_start, mode)

    @property
    def pixel_pitch_x_um(self) -> float:
        return self.fov_x_um / (self.nx - 1)

    @property
    def pixel_pitch_y_um(self) -> float:
        return self.fov_y_um / (self.ny - 1)

    @property
    def line_time_s(self) -> float:
        return self.nx * self.pixel_dwell_s + self.flyback_s

    @property
    def total_scan_time_s(self) -> float:
        return self.ny * self.line_time_s

    @property
    def t_end_s(self) -> float:
        return self.t_start_s + self.total_scan_time_s

    @property
    def x_um(self) -> np.ndarray:
        return np.linspace(0.0, self.fov_x_um, self.nx)

    @property
    def y_um(self) -> np.ndarray:
        return np.linspace(0.0, self.fov_y_um, self.ny)

    @property
    def t_pixel_s(self) -> np.ndarray:
        i = np.arange(self.ny, dtype=float)[:, None]
        j = np.arange(self.nx, dtype=float)[None, :]
        return self.t_start_s + i * self.line_time_s + (j + 0.5) * self.pixel_dwell_s

    def metadata(self) -> dict[str, Any]:
        t = self.t_pixel_s
        return {
            "nx": self.nx,
            "ny": self.ny,
            "fov_x_um": self.fov_x_um,
            "fov_y_um": self.fov_y_um,
            "pixel_pitch_x_um": self.pixel_pitch_x_um,
            "pixel_pitch_y_um": self.pixel_pitch_y_um,
            "pixel_dwell_s": self.pixel_dwell_s,
            "flyback_s": self.flyback_s,
            "line_time_s": self.line_time_s,
            "total_scan_time_s": self.total_scan_time_s,
            "t_start_s": self.t_start_s,
            "t_scan_end_s": self.t_end_s,
            "first_pixel_time_s": float(t[0, 0]),
            "last_pixel_time_s": float(t[-1, -1]),
            "mode": self.mode,
            "timestamp_definition": "t_ij = t_start + i*(nx*pixel_dwell + flyback) + (j+0.5)*pixel_dwell",
        }


def phase_correlation_shift(
    reference: np.ndarray,
    shifted: np.ndarray,
    window: bool = True,
) -> dict[str, float]:
    """Estimate uniform translation of ``shifted`` relative to ``reference`` in pixels.

    Positive ``dx_px`` means features appear shifted toward +x (larger
    columns); positive ``dy_px`` means shifted toward +y (larger rows).
    Uses phase correlation with a 2-D Hann window and parabolic sub-pixel
    peak refinement.  The pixel grid is treated as having unit sample spacing.
    """
    a = np.asarray(reference, dtype=float)
    b = np.asarray(shifted, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        raise ValueError("phase_correlation_shift expects two 2-D arrays of equal shape.")
    ny, nx = a.shape
    a = a - np.mean(a)
    b = b - np.mean(b)
    if window:
        wy = np.hanning(ny)
        wx = np.hanning(nx)
        win = np.outer(wy, wx)
        a = a * win
        b = b * win
    A = np.fft.fft2(a)
    B = np.fft.fft2(b)
    cross = np.conj(A) * B
    denom = np.abs(cross)
    # Suppress frequencies with negligible power to avoid amplifying noise.
    floor = 1e-12 * max(float(denom.max()), 1e-30)
    cross = np.where(denom > floor, cross / np.maximum(denom, floor), 0.0)
    corr = np.fft.ifft2(cross).real
    peak_flat = int(np.argmax(corr))
    py, px = np.unravel_index(peak_flat, corr.shape)
    lag_y = py if py <= ny // 2 else py - ny
    lag_x = px if px <= nx // 2 else px - nx

    def _subpixel(c_minus: float, c_zero: float, c_plus: float) -> float:
        den = c_minus - 2.0 * c_zero + c_plus
        if abs(den) < 1e-15:
            return 0.0
        delta = 0.5 * (c_minus - c_plus) / den
        return float(np.clip(delta, -0.5, 0.5))

    # Neighbours along x at the peak row; along y at the peak column.
    dx_sub = _subpixel(corr[py, (px - 1) % nx], corr[py, px], corr[py, (px + 1) % nx])
    dy_sub = _subpixel(corr[(py - 1) % ny, px], corr[py, px], corr[(py + 1) % ny, px])
    return {
        "dx_px": float(lag_x + dx_sub),
        "dy_px": float(lag_y + dy_sub),
        "peak": float(corr[py, px]),
        "integer_lag_x_px": int(lag_x),
        "integer_lag_y_px": int(lag_y),
    }


def image_metrics(reference_nm: np.ndarray, distorted_nm: np.ndarray) -> dict[str, float]:
    """Difference and phase-correlation metrics between two height maps (nm)."""
    ref = np.asarray(reference_nm, dtype=float)
    dist = np.asarray(distorted_nm, dtype=float)
    if ref.shape != dist.shape or ref.ndim != 2:
        raise ValueError("reference_nm and distorted_nm must be 2-D arrays of equal shape.")
    diff = dist - ref
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    ref_std = float(np.std(ref))
    ref_range = float(np.ptp(ref))
    pc = phase_correlation_shift(ref, dist)
    return {
        "image_rmse_nm": rmse,
        "image_mae_nm": mae,
        "image_mean_bias_nm": float(np.mean(diff)),
        "image_max_abs_error_nm": float(np.max(np.abs(diff))),
        "image_std_error_nm": float(np.std(diff)),
        "image_nrmse_std": float(rmse / ref_std) if ref_std > 0 else float("nan"),
        "image_nrmse_range": float(rmse / ref_range) if ref_range > 0 else float("nan"),
        "reference_std_nm": ref_std,
        "reference_range_nm": ref_range,
        "reference_min_nm": float(np.min(ref)),
        "reference_max_nm": float(np.max(ref)),
        "distorted_min_nm": float(np.min(dist)),
        "distorted_max_nm": float(np.max(dist)),
        "recovered_dx_px": pc["dx_px"],
        "recovered_dy_px": pc["dy_px"],
        "phase_correlation_peak": pc["peak"],
    }


@dataclass
class ScanData:
    geometry: RasterGeometry
    x_um: np.ndarray
    y_um: np.ndarray
    t_pixel_s: np.ndarray
    dx_um: np.ndarray
    dy_um: np.ndarray
    dz_nm: np.ndarray
    ref_nm: np.ndarray
    distorted_nm: np.ndarray
    difference_nm: np.ndarray
    metrics: dict[str, float] = field(default_factory=dict)

    def metadata(self) -> dict[str, Any]:
        meta = self.geometry.metadata()
        meta.update(
            {
                "applied_mean_dx_um": float(np.mean(self.dx_um)),
                "applied_mean_dy_um": float(np.mean(self.dy_um)),
                "applied_mean_dz_nm": float(np.mean(self.dz_nm)),
                "applied_dx_range_um": float(np.ptp(self.dx_um)),
                "applied_dy_range_um": float(np.ptp(self.dy_um)),
                "applied_dz_range_nm": float(np.ptp(self.dz_nm)),
                "applied_peak_abs_dx_um": float(np.max(np.abs(self.dx_um))),
                "applied_peak_abs_dy_um": float(np.max(np.abs(self.dy_um))),
                "applied_peak_abs_dz_nm": float(np.max(np.abs(self.dz_nm))),
            }
        )
        # Flatten image metrics into the metadata dict for convenient tabular export.
        meta.update(self.metrics)
        meta["metrics"] = dict(self.metrics)
        return meta


def build_scan(
    surface: SurfaceReference,
    geometry: RasterGeometry,
    dx_um: np.ndarray,
    dy_um: np.ndarray,
    dz_nm: np.ndarray,
    reference_nm: np.ndarray | None = None,
) -> ScanData:
    """Generate reference and distorted height maps for supplied drift maps."""
    shape = (geometry.ny, geometry.nx)
    dx = np.asarray(dx_um, dtype=float)
    dy = np.asarray(dy_um, dtype=float)
    dz = np.asarray(dz_nm, dtype=float)
    if dx.shape != shape or dy.shape != shape or dz.shape != shape:
        raise ValueError(f"Drift maps must have shape {shape}.")
    X, Y = np.meshgrid(geometry.x_um, geometry.y_um)
    ref = surface.sample(X, Y) if reference_nm is None else np.asarray(reference_nm, dtype=float)
    if ref.shape != shape:
        raise ValueError(f"Reference map must have shape {shape}.")
    # Apparent-coordinate sampling: x_query = x_nominal - d_x, y_query = y_nominal - d_y.
    dist = surface.sample(X - dx, Y - dy) + dz
    diff = dist - ref
    metrics = image_metrics(ref, dist)
    metrics["applied_mean_dx_um"] = float(np.mean(dx))
    metrics["applied_mean_dy_um"] = float(np.mean(dy))
    metrics["applied_mean_dz_nm"] = float(np.mean(dz))
    metrics["applied_mean_dx_px"] = float(np.mean(dx) / geometry.pixel_pitch_x_um)
    metrics["applied_mean_dy_px"] = float(np.mean(dy) / geometry.pixel_pitch_y_um)
    metrics["recovered_dx_um"] = float(metrics["recovered_dx_px"] * geometry.pixel_pitch_x_um)
    metrics["recovered_dy_um"] = float(metrics["recovered_dy_px"] * geometry.pixel_pitch_y_um)
    metrics["phase_shift_dx_error_px"] = float(metrics["recovered_dx_px"] - metrics["applied_mean_dx_px"])
    metrics["phase_shift_dy_error_px"] = float(metrics["recovered_dy_px"] - metrics["applied_mean_dy_px"])
    return ScanData(
        geometry=geometry,
        x_um=geometry.x_um.copy(),
        y_um=geometry.y_um.copy(),
        t_pixel_s=geometry.t_pixel_s,
        dx_um=dx.copy(),
        dy_um=dy.copy(),
        dz_nm=dz.copy(),
        ref_nm=ref,
        distorted_nm=dist,
        difference_nm=diff,
        metrics=metrics,
    )


def inject_uniform_shift(
    surface: SurfaceReference,
    geometry: RasterGeometry,
    shift_x_px: float,
    shift_y_px: float,
    offset_nm: float = 0.0,
) -> ScanData:
    """Inject a known uniform lateral shift (pixels) and vertical offset (nm)."""
    shape = (geometry.ny, geometry.nx)
    dx_um = np.full(shape, float(shift_x_px) * geometry.pixel_pitch_x_um, dtype=float)
    dy_um = np.full(shape, float(shift_y_px) * geometry.pixel_pitch_y_um, dtype=float)
    dz_nm = np.full(shape, float(offset_nm), dtype=float)
    return build_scan(surface, geometry, dx_um, dy_um, dz_nm)
