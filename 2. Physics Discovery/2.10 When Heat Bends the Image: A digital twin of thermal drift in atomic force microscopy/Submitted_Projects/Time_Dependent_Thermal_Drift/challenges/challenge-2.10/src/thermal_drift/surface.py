"""Deterministic synthetic reference surface for AFM scan distortion.

The surface is not an external dataset or a measurement.  It is generated
from declared analytic features (a curved terrace step, a hexagonal lattice
patch, Gaussian particles, a narrow ridge, weak long-wave ripples) plus
seeded, band-limited roughness.  Values are stored on an extended grid with
a margin around the field of view so that laterally shifted sampling remains
inside the interpolation domain.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.interpolate import RectBivariateSpline


def _rotated_coords(x: np.ndarray, y: np.ndarray, x0: float, y0: float, theta_deg: float):
    a = np.deg2rad(theta_deg)
    dx = x - x0
    dy = y - y0
    xr = np.cos(a) * dx + np.sin(a) * dy
    yr = -np.sin(a) * dx + np.cos(a) * dy
    return xr, yr


def _segment_distance(x: np.ndarray, y: np.ndarray, p1: tuple[float, float], p2: tuple[float, float]) -> np.ndarray:
    x1, y1 = p1
    x2, y2 = p2
    vx, vy = x2 - x1, y2 - y1
    denom = vx * vx + vy * vy
    if denom <= 0:
        return np.hypot(x - x1, y - y1)
    tproj = np.clip(((x - x1) * vx + (y - y1) * vy) / denom, 0.0, 1.0)
    px = x1 + tproj * vx
    py = y1 + tproj * vy
    return np.hypot(x - px, y - py)


def evaluate_surface_features(x: np.ndarray, y: np.ndarray, spec: Mapping[str, Any]) -> np.ndarray:
    """Evaluate all deterministic features (nm) at coordinates x, y in um."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.zeros(np.broadcast_shapes(x.shape, y.shape), dtype=float)
    x, y = np.broadcast_arrays(x, y)

    step = spec.get("step")
    if step:
        period = float(step.get("wiggle_period_um", 4.0))
        xb = (
            float(step["boundary_x_um"])
            + float(step.get("wiggle_amplitude_um", 0.0)) * np.sin(2.0 * np.pi * y / period + float(step.get("wiggle_phase_rad", 0.0)))
            + float(step.get("boundary_tilt", 0.0)) * (y - 0.5 * float(step.get("reference_y_um", 2.0)))
        )
        width = float(step.get("edge_width_um", 0.04))
        z = z + float(step["height_nm"]) * 0.5 * (1.0 + np.tanh((x - xb) / width))

    lattice = spec.get("lattice_patch")
    if lattice:
        xr, yr = _rotated_coords(x, y, float(lattice["center_x_um"]), float(lattice["center_y_um"]), float(lattice.get("angle_deg", 0.0)))
        rx, ry = float(lattice["radius_x_um"]), float(lattice["radius_y_um"])
        rn = np.sqrt((xr / rx) ** 2 + (yr / ry) ** 2)
        edge = float(lattice.get("edge_width_um", 0.06))
        envelope = 0.5 * (1.0 - np.tanh((rn - 1.0) / max(edge, 1e-6)))
        period = float(lattice["period_um"])
        k = 2.0 * np.pi / period
        # Three plane waves 60 degrees apart give a hexagonal (triangular) lattice.
        hex_pattern = (
            np.cos(k * xr)
            + np.cos(k * (-0.5 * xr + 0.5 * np.sqrt(3.0) * yr))
            + np.cos(k * (-0.5 * xr - 0.5 * np.sqrt(3.0) * yr))
        ) / 3.0
        z = z + envelope * (float(lattice["amplitude_nm"]) * hex_pattern + float(lattice.get("pedestal_nm", 0.0)))

    for p in spec.get("particles", []):
        xr, yr = _rotated_coords(x, y, float(p["x_um"]), float(p["y_um"]), float(p.get("theta_deg", 0.0)))
        sx, sy = float(p["sigma_x_um"]), float(p["sigma_y_um"])
        z = z + float(p["amplitude_nm"]) * np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))

    for r in spec.get("ridges", []):
        d = _segment_distance(x, y, (float(r["x1_um"]), float(r["y1_um"])), (float(r["x2_um"]), float(r["y2_um"])))
        w = float(r["width_um"])
        z = z + float(r["amplitude_nm"]) * np.exp(-0.5 * (d / w) ** 2)

    ripple = spec.get("ripples")
    if ripple:
        a = np.deg2rad(float(ripple.get("angle_deg", 0.0)))
        period = float(ripple["period_um"])
        phase = 2.0 * np.pi * (x * np.cos(a) + y * np.sin(a)) / period + float(ripple.get("phase_rad", 0.0))
        z = z + float(ripple["amplitude_nm"]) * np.sin(phase)

    return z


def roughness_field(nx: int, ny: int, dx_um: float, dy_um: float, rms_nm: float,
                    correlation_um: float, seed: int) -> np.ndarray:
    """Seeded, zero-mean, Gaussian-correlated roughness with prescribed RMS (nm)."""
    if rms_nm <= 0:
        return np.zeros((ny, nx), dtype=float)
    rng = np.random.default_rng(int(seed))
    white = rng.standard_normal((ny, nx))
    fy = np.fft.fftfreq(ny, d=dy_um)
    fx = np.fft.fftfreq(nx, d=dx_um)
    FX, FY = np.meshgrid(fx, fy)
    # Gaussian correlation kernel in real space -> Gaussian amplitude filter in k-space.
    filt = np.exp(-2.0 * (np.pi * correlation_um) ** 2 * (FX ** 2 + FY ** 2))
    filtered = np.fft.ifft2(np.fft.fft2(white) * filt).real
    filtered -= filtered.mean()
    std = filtered.std()
    if std <= 0:
        raise ValueError("Roughness filter produced zero variance; adjust correlation_um or grid.")
    return rms_nm * filtered / std


@dataclass
class SurfaceReference:
    """Reference topography sampler built from a scan-config 'surface' block."""

    spec: dict[str, Any]
    x_ext_um: np.ndarray
    y_ext_um: np.ndarray
    z_ext_nm: np.ndarray
    spline: RectBivariateSpline
    grid_nx: int
    grid_ny: int
    fov_x_um: float
    fov_y_um: float

    @classmethod
    def from_scan_config(cls, scan_cfg: Mapping[str, Any]) -> "SurfaceReference":
        spec = dict(scan_cfg.get("surface", {}))
        grid = scan_cfg.get("grid", {})
        if not spec:
            raise ValueError("scan config needs a non-empty 'surface' section.")
        fov_x = float(grid.get("fov_x_um", scan_cfg.get("fov_x_um", 4.0)))
        fov_y = float(grid.get("fov_y_um", scan_cfg.get("fov_y_um", 4.0)))
        margin = float(spec.get("extended_margin_um", 2.5))
        if margin <= 0:
            raise ValueError("surface.extended_margin_um must be positive.")
        nx_ext = int(spec.get("extended_nx", 600))
        ny_ext = int(spec.get("extended_ny", 600))
        if nx_ext < 16 or ny_ext < 16:
            raise ValueError("Extended reference grid is too small.")
        x_ext = np.linspace(-margin, fov_x + margin, nx_ext)
        y_ext = np.linspace(-margin, fov_y + margin, ny_ext)
        X, Y = np.meshgrid(x_ext, y_ext)
        z = evaluate_surface_features(X, Y, spec)
        dx = float(x_ext[1] - x_ext[0])
        dy = float(y_ext[1] - y_ext[0])
        z = z + roughness_field(
            nx_ext,
            ny_ext,
            dx,
            dy,
            float(spec.get("roughness_rms_nm", 0.0)),
            float(spec.get("roughness_correlation_um", 0.04)),
            int(spec.get("seed", 0)),
        )
        spline = RectBivariateSpline(y_ext, x_ext, z, kx=3, ky=3)
        return cls(
            spec=spec,
            x_ext_um=x_ext,
            y_ext_um=y_ext,
            z_ext_nm=z,
            spline=spline,
            grid_nx=nx_ext,
            grid_ny=ny_ext,
            fov_x_um=fov_x,
            fov_y_um=fov_y,
        )

    def sample(self, x_um: np.ndarray | float, y_um: np.ndarray | float) -> np.ndarray:
        """Cubic-spline sample (nm) at physical coordinates x, y (um).

        Raises ValueError if a query lies outside the extended interpolation
        domain, preventing silent extrapolation artefacts.
        """
        xq, yq = np.broadcast_arrays(np.asarray(x_um, dtype=float), np.asarray(y_um, dtype=float))
        if not (np.all(np.isfinite(xq)) and np.all(np.isfinite(yq))):
            raise ValueError("Non-finite surface query coordinates.")
        eps = 1e-9
        if (
            xq.min() < self.x_ext_um[0] - eps
            or xq.max() > self.x_ext_um[-1] + eps
            or yq.min() < self.y_ext_um[0] - eps
            or yq.max() > self.y_ext_um[-1] + eps
        ):
            raise ValueError(
                "Query lies outside the extended reference domain; increase surface.extended_margin_um."
            )
        vals = self.spline.ev(yq.ravel(), xq.ravel())
        return vals.reshape(xq.shape)
