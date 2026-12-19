"""Conservative annular finite volumes. All internal temperatures are rises in K.

Each cell holds C_A * area. A dynamic edge node can store energy but adds
no new series resistance. The same edge-to-bath term is used in static and
dynamic calculations. There is deliberately no lumped total G in this file.
"""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh_tridiagonal, solve_banded
from .optics import Spot


@dataclass(frozen=True)
class Membrane:
    sheet: float  # k*d [W/K], optional parallel precursor contribution
    capacity: float  # areal heat capacity [J/m²/K]
    edge: float = 0.0  # total rim-to-bath resistance [K/W]
    reservoir: float = 0.0  # heat capacity of support [J/K]
    external: float = 0.0  # heat delivered to support / disk absorbed power

    def __post_init__(self):
        if (
            not np.isfinite(list(vars(self).values())).all()
            or min(self.sheet, self.capacity) <= 0
        ):
            raise ValueError("Nonphysical sheet parameters")
        if min(self.edge, self.reservoir, self.external) < 0:
            raise ValueError("Negative boundary resistance, heat capacity or heating")
        if self.edge == 0 and (self.reservoir or self.external):
            raise ValueError(
                "An imposed bath has no active reservoir or extra source here"
            )


class Disk:
    """Cell-centred finite volumes, exact-in-time modal solution for constant properties."""

    def __init__(self, mat, spot=Spot(), n=80, uniform=False):
        if n < 3:
            raise ValueError("At least three rings required")
        self.m, self.spot, self.n = mat, spot, n
        self.faces = np.linspace(0, spot.R, n + 1)
        self.r = (self.faces[:-1] + self.faces[1:]) / 2
        self.dr = spot.R / n
        self.area = np.pi * np.diff(self.faces**2)
        self.weights = self.area / self.area.sum()
        self.frac = self.weights if uniform else spot.rings(self.faces) / spot.overlap()
        self.capacity = mat.capacity * self.area
        self.dynamic = mat.reservoir > 0
        # The zero-area face at r=0 carries exactly zero heat flow.
        self.g = 2 * np.pi * mat.sheet * self.faces[1:-1] / self.dr
        self.half = 2 * np.pi * mat.sheet * spot.R / (self.dr / 2)
        self.source = self.frac.copy()
        if self.dynamic:
            self.g = np.r_[self.g, self.half]
            self.capacity = np.r_[self.capacity, mat.reservoir]
            self.source = np.r_[self.source, mat.external]
            self.leak = 1 / mat.edge
        else:
            self.leak = 1 / (1 / self.half + mat.edge)
            # Static elimination of the rim, including directly absorbed support power.
            self.source[-1] += mat.external * mat.edge * self.leak
        self.diag = np.r_[self.g, self.leak] + np.r_[0.0, self.g]
        self._modes = None

    def steady(self, power):
        """Exact static FV solution by cumulative face flux [power in W]."""
        rim = power * (1 + self.m.external) * self.m.edge
        drops = power * np.cumsum(self.frac) / np.r_[self.g[: self.n - 1], self.half]
        film = rim + np.cumsum(drops[::-1])[::-1]
        return np.r_[film, rim] if self.dynamic else film

    def _basis(self):
        if self._modes is None:
            c = np.sqrt(self.capacity)
            rates, V = eigh_tridiagonal(
                self.diag / self.capacity, -self.g / (c[1:] * c[:-1])
            )
            # Rayleigh quotient in flux form avoids cancellation for very slow modes.
            D = V / c[:, None]
            rates = (
                np.sum(self.g[:, None] * np.diff(D, axis=0) ** 2, axis=0)
                + self.leak * D[-1] ** 2
            )
            if (rates <= 0).any():
                raise ArithmeticError("Nonpositive diffusive eigenvalue")
            self._modes = (rates, D, V.T @ (c * self.steady(1.0)))
        return self._modes

    def response(self, times, width, power):
        """Rise in every cell, with optional last support node, shape (time,node)."""
        t = np.atleast_1d(np.asarray(times, float))
        if (
            t.ndim != 1
            or np.any(t < 0)
            or width <= 0
            or power < 0
            or not np.isfinite(np.r_[t, width, power]).all()
        ):
            raise ValueError("Use finite nonnegative times, power and positive width")
        rates, D, q = self._basis()
        on = np.minimum(t, width)[:, None]
        off = np.maximum(t - width, 0)[:, None]
        return (power * q * (-np.expm1(-on * rates)) * np.exp(-off * rates)) @ D.T

    def edge_rise(self, state, applied=0.0):
        """Face temperature. applied is disk power at read-out, pre-off at t=w."""
        state = np.asarray(state)
        if self.dynamic:
            return state[..., -1]
        return (
            self.m.edge
            * self.leak
            * (state[..., -1] + np.asarray(applied) * self.m.external / self.half)
        )

    def observe(self, state, applied=0.0, local=0.5):
        """Reconstruct face, r=0 by even quadratic, and local temperature by interpolation."""
        if not 0 <= local <= 1:
            raise ValueError("Fractional radius outside the hole")
        y = np.asarray(state)
        u = y[..., : self.n]
        centre = (9 * u[..., 0] - u[..., 1]) / 8
        edge = self.edge_rise(y, applied)
        x = np.r_[0.0, self.r / self.spot.R, 1.0]
        z = np.concatenate((centre[..., None], u, edge[..., None]), axis=-1)
        i = min(np.searchsorted(x, local, side="right") - 1, self.n)
        a = (local - x[i]) / (x[i + 1] - x[i])
        return dict(
            centre=centre,
            edge=edge,
            mean=u @ self.weights,
            local=z[..., i] * (1 - a) + z[..., i + 1] * a,
            gradient=centre - edge,
        )

    def losses(self, state, applied):
        if self.dynamic:
            return state[..., -1] * self.leak
        return (state[..., -1] + applied * self.m.external / self.half) * self.leak

    def backward(self, times, width, power, exponent=0.0, heat_growth=0.0, bath=298.0):
        """Independent backward Euler integration with nonlinear material options.

        K(T)=K0*(T0/T)^exponent. C_A(T)=C0*(1+heat_growth*rise/T0).
        Newton solves for temperature using enthalpy storage and the Kirchhoff
        primitive of K for shared face flux. Reservoir properties stay constant.
        """
        t = np.asarray(times, float)
        if (
            t[0] != 0
            or not np.all(np.diff(t) > 0)
            or (width < t[-1] and width not in t)
        ):
            raise ValueError(
                "Supply increasing times starting at zero and split exactly at off"
            )
        if (
            min(width, bath) <= 0
            or min(power, heat_growth, exponent) < 0
            or not np.isfinite(
                np.r_[times, width, power, bath, exponent, heat_growth]
            ).all()
        ):
            raise ValueError("Invalid transient or material parameters")
        if exponent and not self.dynamic and self.m.edge:
            raise ValueError(
                "Variable K uses a prescribed bath or an explicit support node"
            )
        h = np.full(len(self.capacity), heat_growth / (2 * bath))
        if self.dynamic:
            h[-1] = 0.0

        def enthalpy(u):
            return self.capacity * u * (1 + h * u)

        def potential(u):
            if not exponent:
                return u, 1.0 + np.zeros_like(u)
            log = np.log1p(u / bath)
            p = 1 - exponent
            return (bath * log if p == 0 else bath * np.expm1(p * log) / p), np.exp(
                -exponent * log
            )

        y = np.zeros((len(t), len(self.capacity)))
        loss = np.zeros(len(t))
        for j, dt in enumerate(np.diff(t), 1):
            applied = power if t[j] <= width else 0.0
            old = enthalpy(y[j - 1])
            v = y[j - 1].copy()
            for _ in range(25):
                p, k = potential(v)
                flow = self.g * (p[:-1] - p[1:])
                f = (enthalpy(v) - old) / dt - applied * self.source
                f[:-1] += flow
                f[1:] -= flow
                f[-1] += self.leak * (v[-1] if self.dynamic else p[-1])
                diag = self.capacity * (1 + 2 * h * v) / dt + self.diag * k
                if self.dynamic:
                    diag[-1] += self.leak * (1 - k[-1])
                band = np.array(
                    [np.r_[0.0, -self.g * k[1:]], diag, np.r_[-self.g * k[:-1], 0.0]]
                )
                du = solve_banded((1, 1), band, f, check_finite=False)
                v -= du
                if not exponent and not heat_growth or np.max(abs(du)) < 1e-8:
                    break
            else:
                raise ArithmeticError("Enthalpy iteration failed to converge")
            y[j] = v
            sink = (
                self.losses(v, applied)
                if self.dynamic or not exponent
                else self.leak * potential(v)[0][-1]
            )
            loss[j] = loss[j - 1] + dt * sink
        stored = np.array([enthalpy(v).sum() for v in y])
        energy = power * (1 + self.m.external) * np.minimum(t, width)
        return y, dict(
            input_J=energy,
            stored_J=stored,
            sink_J=loss,
            residual_J=energy - stored - loss,
        )


def time_axis(width, tau, n=140, fast=1e-11):
    """Elapsed seconds from turn-on with the pulse discontinuity represented once."""
    if width <= 0 or tau < 0:
        raise ValueError("Invalid duration")
    tail = max(9 * tau, 1e-6)
    return np.unique(
        np.r_[
            0.0,
            np.geomspace(min(fast, width / 100), width, n),
            np.linspace(0, width, n),
            width + np.geomspace(fast, tail, n),
            width + np.linspace(0, tail, n),
        ]
    )


def implicit_axis(width, tau, per_decade=50, start=1e-12):
    """Geometric steps including switch-off for independent convergence tests."""

    def segment(end):
        return np.geomspace(
            min(start, end / 1000), end, max(5, int(np.log10(end / start) * per_decade))
        )

    return np.r_[0.0, segment(width), width + segment(max(8 * tau, 1e-6))]
