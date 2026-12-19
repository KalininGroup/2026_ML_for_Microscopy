"""Matched replay estimators. Inputs are paid readings, coordinates and probe constants only."""
from functools import lru_cache

import numpy as np
from scipy.interpolate import Akima1DInterpolator, CubicSpline

from .physics import weights
from .reconstruct import DECAY, LEVELS, SIGMA, equilibrium, plane_gp, split, transform

FINE = np.linspace(0., 30., 1501)
FAR = LEVELS > 3.2


def spatial_basis(xy):
    """Slow fractional change over the field, with no free constant."""
    u, v = ((xy - 9.95)/9.45).T
    return np.column_stack([u, v, u*v, u*u-1/3, v*v-1/3])


def far_shape(points, z, df):
    """Profile out separate plane means, then fit one smooth shape to distant data."""
    design, residual = [], []
    for level in LEVELS[(LEVELS >= 4.5) & (LEVELS <= 16)]:
        select = z == level
        basis, values = spatial_basis(points[select]), df[select]
        design.append(values.mean() * (basis - basis.mean(axis=0)))
        residual.append(values - values.mean())
    x, y = np.vstack(design), np.concatenate(residual)
    # Prior scale: a 5% modulation per broad mode, nominal frequency noise 0.04 Hz.
    return np.linalg.solve(x.T @ x + (SIGMA/0.05)**2 * np.eye(x.shape[1]), x.T @ y)


def paired_maps(log, xy, probe):
    """Shared near maps and two far models: pooled (primary) or separable with shape."""
    points = np.array([(r.x, r.y) for r in log])
    z = np.array([r.z for r in log])
    df = equilibrium(log, probe)
    if not np.array_equal(np.unique(z), LEVELS):
        raise ValueError("Expected a complete fixed-design packet")
    maps = []
    for level in LEVELS:
        sel = z == level
        mean, _, _ = plane_gp(points[sel], df[sel], xy, level, pool=level > 3.2)
        maps.append(mean)
    maps = np.array(maps)
    primary = maps + DECAY[:, None] * (maps[4] - maps[4].mean())

    coeff = far_shape(points, z, df)

    def shape(pt):
        return 1. + np.clip(spatial_basis(pt) @ coeff, -0.25, 0.25)

    field = shape(xy)
    # Remove broad structure at 2.3 Å before continuing the remaining contrast.
    local = maps[4] - maps[4].mean()*field/field.mean()
    adjusted = maps.copy()
    for j in np.flatnonzero(FAR):
        sample_mean = shape(points[z == LEVELS[j]]).mean()
        adjusted[j] = maps[j] * field/sample_mean + DECAY[j]*local
    return primary, adjusted, field


def split_model(total, xy, model, field=None):
    """Return additive estimates; their physical assignment requires assumptions."""
    if model == "corner":
        return split(total, xy)
    corners = (np.abs(xy-9.95) >= 7.5).all(axis=1)
    if model == "tilted":
        basis = np.column_stack([np.ones(len(xy)), spatial_basis(xy)[:, :2]])
        coeff = np.linalg.lstsq(basis[corners], total[:, corners].T, rcond=None)[0]
        bulk = (basis @ coeff).T
    elif model == "range":
        if field is None or np.any(field <= 0):
            raise ValueError("A positive spatial field is required")
        bulk = total[:, corners].mean(axis=1, keepdims=True) * field/field[corners].mean()
    else:
        raise ValueError("Unknown separation model")
    return dict(bulk=bulk, apex=total-bulk)


def power_tail(maps, z):
    """Fit attractive power laws in Hz, avoiding logs of noisy or positive shifts."""
    powers = np.linspace(0.5, 4., 141)
    basis = (LEVELS[FAR][None, :]/4.5)**(-powers[:, None])
    norm = np.linalg.norm(basis, axis=1)
    projection = np.maximum(0., -(basis @ maps[FAR])/norm[:, None])
    best = np.argmax(projection, axis=0)
    amplitude = projection[best, np.arange(maps.shape[1])]/norm[best]
    return -amplitude * (z[:, None]/4.5)**(-powers[best])


def blend_curves(maps, z):
    """Wang-inspired (Fig. S3), not the authors' original software or data."""
    spline = Akima1DInterpolator(LEVELS, maps, method="makima", axis=0)(z)
    blended = spline.copy()
    far = z > 3.
    alpha = np.minimum(1., (z[far, None]-3.)/6.)
    blended[far] = (1.-alpha)*spline[far] + alpha*power_tail(maps, z[far])
    return spline, blended


@lru_cache
def fine_weights(probe, heights):
    return weights(FINE, heights, probe)


def interpolate_energies(primary, probe, heights):
    """Compare interpolators without changing acquisition, knots or quadrature."""
    w = fine_weights(probe, tuple(heights))
    makima = np.empty((len(heights), primary.shape[1]))
    wang = np.empty_like(makima)
    for i in range(0, primary.shape[1], 256):
        cols = slice(i, i+256)
        spline, blended = blend_curves(primary[:, cols], FINE)
        makima[:, cols], wang[:, cols] = w @ spline, w @ blended
    return makima, wang


def replay(log, xy, heights, probe, sites, site_z):
    primary, adjusted, field = paired_maps(log, xy, probe)
    w = transform(probe, tuple(heights))
    cubic = w @ primary
    makima, wang = interpolate_energies(primary, probe, heights)
    totals = dict(cubic=cubic, makima=makima, wang=wang, tilted=cubic, range=w @ adjusted)
    estimates = {}
    for name, total in totals.items():
        mode = name if name in ("tilted", "range") else "corner"
        estimates[name] = dict(total=total, **split_model(total, xy, mode, field))

    # Predictions at fixed withheld sites. No withheld or dense values enter this module.
    curves = {}
    for name, knots in (("cubic", primary), ("range", adjusted)):
        curves[name] = CubicSpline(LEVELS, knots[:, sites], bc_type="natural")(site_z)
    curves["makima"], curves["wang"] = blend_curves(primary[:, sites], site_z)
    curves["tilted"] = curves["cubic"]
    return estimates, curves
