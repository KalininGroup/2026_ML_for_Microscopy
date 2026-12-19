"""Toy plant for offline tests of C4 logic (not a physics model of the twin; it only reproduces
the regularities measured on it): amplitude error rms = a/K + white noise below a cliff gain
K_c(A0); above it the error alternates (period 2 pixels), grows 4x and the force jumps.
Optional: topographic force spikes independent of gain, a flat noise-dominated surface
(white error, lag1 < 0), and a change of tracking demand from a given line on."""
from __future__ import annotations

import math

import numpy as np

NM, NN = 1e-9, 1e-9


class Toy:
    def __init__(self, a=1.5e-9, kc_coef=160.0, noise=0.0, white=False, relief=8 * NM, spike_every=0,
                 spike=30 * NN, f_base=0.5 * NN, seed=0, points=128, change_at=None, change_factor=2.0,
                 force_gain=None):
        self.a, self.kc_coef, self.noise, self.white = a, kc_coef, noise, white
        self.relief, self.spike_every, self.spike, self.f_base = relief, spike_every, spike, f_base
        self.rng = np.random.default_rng(seed)
        self.points, self.n = points, 0
        self.change_at, self.change_factor = change_at, change_factor
        self.force_gain = force_gain            # optional: K above which force rises (no instability)
        self.calls = []

    def kc(self, A0):
        return self.kc_coef / math.sqrt(A0 / NM)

    def __call__(self, A0, r, gain, rate, index=None):
        i = self.n
        self.n += 1
        self.calls.append((A0, r, gain, rate))
        n, A_sp = self.points, A0 * r
        a = self.a * rate * (self.change_factor if (self.change_at is not None and i >= self.change_at) else 1.0)
        x = np.linspace(0, 2 * np.pi * 4, n)
        surf = 0.5 * self.relief * np.sin(x)
        unstable = gain >= self.kc(A0)
        out = {}
        for k, sgn in (("Trace", 1), ("Retrace", -1)):
            if self.white:
                e = self.rng.normal(0, 1, n + 1)
                e = np.diff(e) / math.sqrt(2)                       # lag1 ~ -0.5, no growth with gain
                e *= a / gain
            else:
                base = np.cos(x) + 0.3 * self.rng.normal(0, 1, n)
                base = np.convolve(base, np.ones(3) / 3, mode="same")
                e = base / np.sqrt(np.mean(base ** 2)) * a / gain
            if unstable:
                e = 4 * a / gain * (-1) ** np.arange(n) * (1 + 0.2 * self.rng.normal(0, 1, n))
            if self.noise:
                e = e + self.rng.normal(0, self.noise, n)
            out[k] = dict(amp=A_sp + e, h=surf - sgn * (a / gain) * 3 * np.sin(x + 0.3))
        fmax = np.full(n, self.f_base * (1 + 2 * (1 - r)) * (A0 / (13.3 * NM)))
        if unstable:
            fmax = fmax + 50 * NN
        if self.force_gain and gain > self.force_gain:
            fmax = fmax + 8 * NN
        fm = {"Trace": fmax.copy(), "Retrace": fmax.copy()}
        if self.spike_every and i % self.spike_every == 0:
            fm["Trace"][n // 3] = self.spike
        ph = np.full(n, 100.0)
        return {"number": i, "setpoint": A_sp, "data": {
            "Amplitude": {k: out[k]["amp"] for k in out}, "Height": {k: out[k]["h"] for k in out},
            "MaxForce": fm, "MinForce": {k: -0.5 * NN * np.ones(n) for k in out},
            "Phase": {k: ph for k in out}}}
