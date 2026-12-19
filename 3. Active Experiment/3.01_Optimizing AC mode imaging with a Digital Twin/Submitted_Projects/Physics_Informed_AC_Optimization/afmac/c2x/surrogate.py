"""A synthetic repulsive/attractive AM-AFM line model for offline tests. NOT the twin.

Qualitative behaviour taken from the saved twin runs (scripts/c2x_offline.py):
* no repulsive branch below a critical free amplitude A_c (twin AC240: 37-67 nm);
* above it, the tip is repulsive when r is below a transition r_t(A0) that rises with A0;
  approached from the attractive side it needs r below r_t - hysteresis (bistability);
* the phase margin shrinks as r rises toward r_t and, on 'stiff_low_r' samples, also at very
  low r; a second domain type (mixed stiffness) has a smaller margin;
* the peak force grows with A0 and, near the transition, as r falls; the first line after
  a setting change reads higher (settling); a line-start transient appears above gain 18;
* above a gain cliff the loop oscillates and the force jumps.
"""
from __future__ import annotations

import numpy as np

from afmac import core

NM, NN = 1e-9, 1e-9

AC240 = core.Instrument(k=3.43, f0=60.5e3, q=120.0, drive_freq=60.42e3, m_per_drive_volt=5.177e-7,
                        amp_invols=5.45e-8, free_phase=90.0, A0_tune=54.5e-9, probe="AC240")


class RepToy:
    def __init__(self, A_c=50 * NM, mixed=0.0, stiff_low_r=False, hysteresis=0.08, depth=8 * NM,
                 points=128, period=64, gain_cliff=38.0, f_scale=1.0, seed=0, inst=AC240):
        self.A_c, self.mixed, self.stiff_low_r, self.hyst = A_c, mixed, stiff_low_r, hysteresis
        self.points, self.gain_cliff, self.f_scale, self.inst = points, gain_cliff, f_scale, inst
        self.rng = np.random.default_rng(seed)
        x = np.arange(points)
        self.truth = depth * ((x // (period // 2)) % 2).astype(float)
        self.domain = ((x // (period // 2)) % 2).astype(bool)      # True: the second material
        self.state_rep = False
        self.last = None
        self.n = 0

    def r_t(self, A0, ac):
        if A0 <= ac:
            return -1.0
        return min(0.9, 0.3 + 0.9 * np.log(A0 / ac))

    def margin(self, A0, r, ac):
        """Phase margin (deg) of a repulsive pixel."""
        rt = self.r_t(A0, ac)
        m = 30.0 * (rt - r) + 3.0
        if self.stiff_low_r and r < 0.25:
            m -= 40.0 * (0.25 - r)
        return m

    def __call__(self, A0, r, gain, rate):
        changed = self.last is not None and self.last != (A0, r, gain, rate)
        first = self.last is None
        self.last = (A0, r, gain, rate)
        A_sp = r * A0
        osc = gain > self.gain_cliff
        rt_main = self.r_t(A0, self.A_c)
        need = rt_main if self.state_rep else rt_main - self.hyst
        rep_line = r < need
        self.state_rep = rep_line
        data = {c: {} for c in ("Height", "Amplitude", "Phase", "MaxForce", "MinForce", "Truth")}
        for j, k in enumerate(core.DIRS):
            ac = np.where(self.domain, self.A_c * (1 + self.mixed), self.A_c)
            ph = np.empty(self.points)
            f = np.empty(self.points)
            for i in range(self.points):
                rt = self.r_t(A0, ac[i])
                if rep_line and r < rt:
                    ph[i] = 90.0 - self.margin(A0, r, ac[i]) + 1.0 * self.rng.standard_normal()
                    base = 0.35 * NN / NM * A0 * (1.0 + 1.5 * max(0.0, rt - r)) * self.f_scale
                    if r < 0.2:
                        base *= 0.7
                    f[i] = base * np.exp(0.15 * self.rng.standard_normal())
                else:
                    ph[i] = 110.0 + 40.0 * (1 - r) + 1.0 * self.rng.standard_normal()
                    f[i] = 0.05 * NN / NM * A0 * self.rng.random()
            if changed and j == 0:
                f[:16] *= 1.4
            if gain > 18 and j == 0 and (first or self.rng.random() < 0.05):
                ph[0], f[0] = 155.0, f[0] * 3
            if osc:
                f = f * 10 + 50 * NN
            data["Phase"][k] = ph
            data["MaxForce"][k] = f
            data["MinForce"][k] = np.full(self.points, -5 * NN)
            t = self.truth if j == 0 else self.truth
            data["Truth"][k] = t
            data["Height"][k] = t + 0.1 * NM * self.rng.standard_normal(self.points)
            amp = A_sp + 0.02 * A_sp * self.rng.standard_normal(self.points)
            if osc:
                amp = amp + 0.3 * A_sp * np.sin(np.arange(self.points) * 2.6)
            data["Amplitude"][k] = amp
        self.n += 1
        return dict(number=self.n, setpoint=A_sp, data=data,
                    applied={"drive_amp": A0 / self.inst.m_per_drive_volt, "setpoint_ac": A_sp / self.inst.amp_invols,
                             "gain": gain, "scan_rate": rate})
