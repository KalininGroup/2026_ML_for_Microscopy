"""A synthetic AM-AFM line model for offline tests and replay. NOT the twin, and nothing
measured on it is reported as a twin result.

It reproduces the qualitative behaviour that matters for Challenge 1:
* the height follows the surface through an integral loop whose error signal saturates at
  the tracking reserve A0 - A_sp on downhill edges (parachuting) and at A_sp uphill;
* the peak force grows as the setpoint ratio falls (energy-balance scale times a contact
  term), with impacts on uphill edges that a higher gain reduces;
* above a sample- and amplitude-dependent gain the loop goes unstable without warning and
  the force jumps by an order of magnitude;
* single-pixel peak force is noisy (log-normal, sigma 0.3) with occasional 3x outliers.
"""
from __future__ import annotations

import math

import numpy as np

from afmac import core
from afmac.c1x import features

NM, NN = 1e-9, 1e-9

AC240 = core.Instrument(k=3.43, f0=60.5e3, q=120.0, drive_freq=60.42e3, m_per_drive_volt=5.177e-7,
                        amp_invols=5.45e-8, free_phase=90.0, A0_tune=54.5e-9, probe="AC240")


class ToySample:
    def __init__(self, depth=10 * NM, period=64, contact=0.6, stiffness=1.0, cliff_scale=1.0,
                 points=128, seed=0, outlier_p=0.03, inst=AC240):
        self.depth, self.period, self.points = depth, period, points
        self.contact, self.stiffness, self.cliff_scale = contact, stiffness, cliff_scale
        self.outlier_p, self.inst = outlier_p, inst
        self.rng = np.random.default_rng(seed)
        x = np.arange(points)
        self.truth = depth * ((x // (period // 2)) % 2).astype(float)
        self.n = 0

    def cliff(self, A0):
        return self.cliff_scale * 59.6 * (A0 / (6.3 * NM)) ** -0.372

    def _track(self, z, A0, A_sp, gain):
        out = np.empty_like(z)
        err = np.empty_like(z)
        h = z[0]
        k = min(0.95, gain / 25.0)
        for i, zi in enumerate(z):
            e = np.clip(zi - h, -A_sp, A0 - A_sp)   # amplitude saturates both ways
            h += k * e
            out[i], err[i] = h, e
        return out, err

    def __call__(self, A0, r, gain, rate):
        A_sp = r * A0
        noise = 0.05 * NM
        tr, et = self._track(self.truth, A0, A_sp, gain)
        rt, er = self._track(self.truth[::-1], A0, A_sp, gain)
        rt, er = rt[::-1], er[::-1]
        unstable = gain > self.cliff(A0)
        base = self.contact * features.force_scale(self.inst.k, self.inst.q, A0, r) * \
            math.exp(4.0 * max(0.0, 0.8 - r)) * self.stiffness
        mf = []
        for e in (et, er):
            impact = 0.15 * NN / NM * np.clip(-e - 0.5 * A_sp, 0, None)
            f = base * (0.5 + 0.5 * self.rng.random(self.points)) + impact
            f *= np.exp(0.3 * self.rng.standard_normal(self.points))
            if self.rng.random() < self.outlier_p:
                f[self.rng.integers(self.points)] *= 3.0
            if unstable:
                f = f * 30 + 5 * NN
            f[base < 0.02 * NN] = np.minimum(f[base < 0.02 * NN], 0.0)
            mf.append(f)
        amp = [A_sp + e + noise * self.rng.standard_normal(self.points) for e in (et, er)]
        if unstable:
            amp = [a + 0.3 * A_sp * np.sin(np.arange(self.points) * 2.6) for a in amp]
        h = [tr + noise * self.rng.standard_normal(self.points), rt + noise * self.rng.standard_normal(self.points)]
        self.n += 1
        d = dict(number=self.n, setpoint=A_sp, data=dict(
            Height=dict(Trace=h[0], Retrace=h[1]),
            Amplitude=dict(Trace=amp[0], Retrace=amp[1]),
            Phase=dict(Trace=np.full(self.points, 100.0), Retrace=np.full(self.points, 100.0)),
            MaxForce=dict(Trace=mf[0], Retrace=mf[1]),
            MinForce=dict(Trace=np.full(self.points, -1 * NN), Retrace=np.full(self.points, -1 * NN))))
        return d

    def true_error(self, A0, r, gain, rate, lines=8):
        """Evaluation only: RMS of measured minus true height over a few lines."""
        errs = []
        for _ in range(lines):
            d = self(A0, r, gain, rate)
            for k, t in (("Trace", self.truth), ("Retrace", self.truth)):
                e = d["data"]["Height"][k] - t
                errs.append(e - np.median(e))
        return float(np.sqrt(np.mean(np.concatenate(errs) ** 2)))
