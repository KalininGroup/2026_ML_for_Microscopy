"""Projected Gaussian illumination and radial sheet Green functions."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import i0e, roots_legendre


@dataclass(frozen=True)
class Spot:
    """R, wx, wy and offset in metres. Projected irradiance radii at 1/e²."""

    R: float = 1.25e-6
    wx: float = 5.2e-6
    wy: float = 3.7e-6
    dx: float = 0.0
    dy: float = 0.0

    def __post_init__(self):
        if (
            min(self.R, self.wx, self.wy) <= 0
            or not np.isfinite(list(vars(self).values())).all()
        ):
            raise ValueError("Invalid spot dimensions or position")

    def density(self, r):
        """Azimuthal mean incident irradiance per watt of incident power (m⁻²)."""
        r = np.asarray(r)
        a, b = self.wx**-2, self.wy**-2
        if self.dx == 0 and self.dy == 0:
            z = abs(a - b) * r**2
            g = np.exp(-2 * min(a, b) * r**2) * i0e(z)
        else:
            phi = np.arange(128) * 2 * np.pi / 128
            g = np.exp(
                -2
                * (
                    a * (r[..., None] * np.cos(phi) - self.dx) ** 2
                    + b * (r[..., None] * np.sin(phi) - self.dy) ** 2
                )
            ).mean(axis=-1)
        return 2 * g / (np.pi * self.wx * self.wy)

    def rings(self, edges):
        """Incident fractions by annulus, 8-point Gauss quadrature in r."""
        lo, hi = np.asarray(edges[:-1]), np.asarray(edges[1:])
        x, w = quad(8)
        r = lo[:, None] + (hi - lo)[:, None] * x
        return (hi - lo) * ((2 * np.pi * r * self.density(r)) @ w)

    @lru_cache(maxsize=256)
    def overlap(self):
        return float(self.rings(np.linspace(0, self.R, 33)).sum())

    @lru_cache(maxsize=512)
    def shape(self, observation="mean"):
        """Steady dimensionless coefficient b in (Tobs-Trim)/P_abs = b / K_s.

        A unit ring at u=r/R contributes -ln(max(x,u))/(2π) at radius x.
        The disk average of this kernel is (1-u²)/(4π). Integrate by parts
        at the centre to avoid evaluating a log singularity directly.
        """
        x, w = quad(64)
        if observation == "mean":
            r = x * self.R
            return float(
                w
                @ (2 * np.pi * r * self.R * self.density(r) * (1 - x * x) / (4 * np.pi))
                / self.overlap()
            )
        t = float(observation)
        if not 0 <= t <= 1:
            raise ValueError("Use 'mean' or an observation radius in [0,1]")
        u = t + (1 - t) * x
        r = self.R * u[:, None] * x
        fraction = (
            (self.R * u) * ((2 * np.pi * r * self.density(r)) @ w) / self.overlap()
        )
        return float((1 - t) * w @ (fraction / u) / (2 * np.pi))


@lru_cache(maxsize=8)
def quad(n):
    x, w = roots_legendre(n)
    return (x + 1) / 2, w / 2


def stack(substrate, precursor=0.05, loading=1.0):
    """Single pass. The 5% precursor estimate already refers to the whole deposit."""
    af = precursor * loading
    if not np.isfinite(af).all() or not np.isfinite(substrate).all():
        raise ValueError("Absorptance must be finite")
    if np.any((np.asarray(af) < 0) | (np.asarray(af) > 1)) or np.any(
        (np.asarray(substrate) < 0) | (np.asarray(substrate) > 1)
    ):
        raise ValueError("Absorptance must be between zero and one")
    return af + (1 - af) * substrate


def infer_edge(slope, spot, sheet, absorption, observation="mean", delivery=1.0):
    """Signed diagnostic in K/W of absorbed disk power. Never clamp infeasible fits."""
    if any(
        not np.isfinite(x).all() or np.any(np.asarray(x) <= 0)
        for x in (sheet, slope, absorption, delivery)
    ):
        raise ValueError("Calibration inputs must be finite and positive")
    if np.any(np.asarray(absorption) > 1):
        raise ValueError("Absorptance cannot exceed unity")
    return (
        slope * 1e3 / (spot.overlap() * absorption * delivery)
        - spot.shape(observation) / sheet
    )


def point_green(spot, x, y=0.0, n=96):
    """Independent 2-D sheet coefficient, isothermal circle, point (x,y) in R units.

    Polar integration centred at the probe. The Dirichlet Green function is
    log(|1-conj(probe)*source|/|probe-source|)/(2π). Ray substitution s=t²
    regularizes the integrable log singularity. Includes beam misalignment.
    """
    if x * x + y * y >= 1:
        raise ValueError("Probe must be inside the disk")
    t, w = quad(n)
    theta = np.arange(4 * n)[:, None] * (2 * np.pi / (4 * n))
    c, s = np.cos(theta), np.sin(theta)
    b = x * c + y * s
    L = np.sqrt(1 - x * x - y * y + b * b) - b
    u = L * t**2
    X, Y = x + u * c, y + u * s
    q = (
        2
        / (np.pi * spot.wx * spot.wy)
        * np.exp(
            -2
            * (
                ((X * spot.R - spot.dx) / spot.wx) ** 2
                + ((Y * spot.R - spot.dy) / spot.wy) ** 2
            )
        )
    )
    kernel = np.log(np.hypot(1 - x * X - y * Y, x * Y - y * X) / u)
    return float(spot.R**2 * np.mean((q * u * kernel * 2 * L * t) @ w) / spot.overlap())
