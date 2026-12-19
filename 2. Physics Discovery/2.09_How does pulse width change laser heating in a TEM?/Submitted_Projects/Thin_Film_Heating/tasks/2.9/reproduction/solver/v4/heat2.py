"""Axisymmetric finite-volume thermal model with an exact linear propagator.

Temperatures are represented as rises above T0.  The 1-D radial mesh is a
surrogate for a circular membrane; it cannot represent square-window corners,
local contact defects, or separate film and membrane temperatures.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh_tridiagonal

T0 = 298.0
SIGMA = 5.670374419e-8


class Radial:
    def __init__(
        self,
        material="MoSe2",
        n=80,
        ka=30.0,
        ks=6.0,
        cs=2.2e6,
        absorb=0.06,
        spot_scale=1.0,
        emissivity=0.18,
        gas=0.0,
        support_factor=1.0,
        outer_radius=250e-6,
        uniform_flux=False,
        disc_sheet=None,
        disc_cv=1.0,
    ):
        if n < 1:
            raise ValueError("n must be positive")
        if n == 1:
            self.edges = np.array([0.0, outer_radius])
        else:
            n_hole = max(20, n // 8)
            n_core = max(n_hole + 1, int(0.9 * n))
            n_outer = n - n_core
            if n_outer < 1:
                n_core, n_outer = n - 1, 1
            self.edges = np.r_[
                np.linspace(0, 1.25e-6, n_hole + 1),
                np.linspace(1.25e-6, 5e-6, n_core - n_hole + 1)[1:],
                np.geomspace(5e-6, outer_radius, n_outer + 1)[1:],
            ]
        self.r = (self.edges[:-1] + self.edges[1:]) / 2
        self.n = len(self.r)
        self.area = np.pi * np.diff(self.edges**2)
        self.hole = self.r < 1.25e-6
        phi = np.pi / 4 * (2.5 / 4.5) ** 2
        thick = 0.65e-9 if material == "MoSe2" else 0.335e-9
        film_capacity = (0.65e-9 * 6.9e6 * 0.28 if material == "MoSe2"
                         else 0.335e-9 * 2.2e6 * 0.72)

        if disc_sheet is None:
            self.C = self.area * (
                film_capacity + np.where(self.hole, 0.0, cs * 200e-9 * (1 - phi))
            )
            sheet = ka * thick + np.where(
                self.hole, 0.0, support_factor * ks * 200e-9 * (1 - phi) / (1 + phi)
            )
            self.uniform_flux = bool(uniform_flux)
            self.absorb = float(absorb)
            beam = np.exp(-2 * self.r**2 / (2.6e-6 * spot_scale) ** 2)
            self.q = self.area / np.sum(self.area) if uniform_flux else beam * self.area / np.dot(beam, self.area)
            self.emissivity = float(emissivity)
            self.gas = float(gas)
        else:
            # Test fixture: a homogeneous thin disc with sheet conductance k*t.
            self.C = self.area * float(disc_cv)
            sheet = np.full_like(self.r, float(disc_sheet))
            self.uniform_flux = True
            self.absorb = 1.0
            self.q = self.area / np.sum(self.area)
            self.emissivity = 0.0
            self.gas = 0.0

        sheet_face = (sheet[:-1] + sheet[1:]) / 2
        conductance = 2 * np.pi * sheet_face / np.log(self.r[1:] / self.r[:-1])
        diagK = np.zeros(self.n)
        offK = -conductance
        diagK[:-1] += conductance
        diagK[1:] += conductance
        self.gedge = 2 * np.pi * sheet[-1] / np.log(self.edges[-1] / self.r[-1])
        diagK[-1] += self.gedge
        self.hrad = 8 * self.emissivity * SIGMA * T0**3 * self.area
        self.hgas = self.gas * self.area
        diagK += self.hrad + self.hgas
        self.diagK = diagK
        self.offK = offK
        diagL = diagK / self.C
        offL = offK / np.sqrt(self.C[:-1] * self.C[1:])
        self.val, self.vec = eigh_tridiagonal(diagL, offL)
        if np.min(self.val) < -1e-12:
            raise ValueError("thermal operator is not positive semidefinite")

    def _forcing_modes(self, power):
        # q is a unit-sum vector of cell power fractions.
        src = self.q * power * self.absorb
        return self.vec.T @ (src / np.sqrt(self.C))

    def steady(self, power=0.0092):
        """Return steady temperature-rise profile for constant incident power."""
        z = self._forcing_modes(power)
        y = z / np.where(self.val > 1e-30, self.val, np.inf)
        return self.vec @ y / np.sqrt(self.C)

    def solve(self, power=0.0092, width=0.01, t_end=None, dt=None):
        """Return rows: time, hole mean, center cell, hole rim, absorbed,
        frame loss, radiation loss, gas loss, and cumulative energy residual.

        The propagator and loss integrals are exact for each constant-power
        interval.  A pulse edge is inserted into the saved-time grid.
        """
        if width < 0 or power < 0:
            raise ValueError("power and pulse width must be nonnegative")
        t_end = width * 1.5 if t_end is None else float(t_end)
        dt = min(width / 200 if width else 1e-5, 2e-5) if dt is None else float(dt)
        if dt <= 0 or t_end < width:
            raise ValueError("dt must be positive and t_end must include the pulse end")
        ts = np.arange(0, t_end + dt * 0.5, dt)
        ts = np.unique(np.r_[ts[ts <= t_end], width, t_end])
        C = self.C
        z = self._forcing_modes(power)
        y = np.zeros(self.n)
        Ein = Eedge = Erad = Egas = 0.0
        rows = []
        lam = self.val

        def loss_integral(y0, h, on):
            decay = np.exp(-lam * h)
            f = np.divide(1 - decay, lam, out=np.full_like(lam, h), where=lam > 1e-30)
            integ = y0 * f
            if on:
                # Integral of z*(1-exp(-lambda*t))/lambda.
                g = np.divide(h - f, lam, out=np.full_like(lam, 0.5 * h * h), where=lam > 1e-30)
                integ = integ + z * g
            return self.vec @ integ / np.sqrt(C)

        for j, t in enumerate(ts):
            if j:
                t0 = ts[j - 1]
                h = t - t0
                on = (t0 < width) and (t <= width + 1e-14)
                y0 = y.copy()
                decay = np.exp(-lam * h)
                if on:
                    f = np.divide(1 - decay, lam, out=np.full_like(lam, h), where=lam > 1e-30)
                    y = y * decay + z * f
                    Ein += power * self.absorb * h
                else:
                    y = y * decay
                integrated_rise = loss_integral(y0, h, on)
                Eedge += self.gedge * integrated_rise[-1]
                Erad += float(np.dot(self.hrad, integrated_rise))
                Egas += float(np.dot(self.hgas, integrated_rise))
            rise = self.vec @ y / np.sqrt(C)
            stored = float(np.dot(C, rise))
            residual = Ein - stored - Eedge - Erad - Egas
            rows.append((
                t,
                T0 + float(np.average(rise[self.hole], weights=self.area[self.hole])),
                T0 + float(rise[0]),
                T0 + float(rise[self.hole][-1]),
                Ein,
                Eedge,
                Erad,
                Egas,
                residual,
            ))
        return np.asarray(rows)
