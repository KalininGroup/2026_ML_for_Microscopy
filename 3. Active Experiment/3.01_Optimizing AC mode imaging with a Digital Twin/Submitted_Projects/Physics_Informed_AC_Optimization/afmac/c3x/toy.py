"""A toy attractive-mode line model for offline tests and replay of the C3 procedures.
NOT the twin: a few rules with the shape seen in A's saved runs (scripts/c3x_offline.py):

* attractive below a critical free amplitude ``a_c`` unless r is too low; repulsive above;
* trace-retrace error and relief loss grow with rate / gain (tracking lag);
* the tip loses the surface on the steepest downhill pixels when the lag-limited drop per
  pixel exceeds the tracking reserve A0 (1 - r): phase back to ~90 deg (free);
* above ``g_cliff`` the loop oscillates: alternating error, large forces.
"""
from __future__ import annotations

import numpy as np

NM, NN = 1e-9, 1e-9


class Toy:
    def __init__(self, relief=20 * NM, a_c=35 * NM, g_cliff=30.0, n=128, seed=0, steep=0.1, A0_tune=20 * NM,
                 extra_force=None):
        self.relief, self.a_c, self.g_cliff, self.n, self.steep = relief, a_c, g_cliff, n, steep
        self.rng = np.random.default_rng(seed)
        x = np.linspace(0, 1, n)
        self.z = relief * (np.sin(2 * np.pi * 3 * x) > 0)           # lamellae: 6 edges
        self.calls = []
        self.extra_force = extra_force      # optional f(A0, r, gain, rate) -> added force (N)

    def __call__(self, A0, r, gain, rate):
        self.calls.append((A0, r, gain, rate))
        rng, n = self.rng, self.n
        lag = 0.02 * rate * 20.0 / max(gain, 1e-3)                     # fraction of relief lost per edge
        repulsive = A0 >= self.a_c or (A0 > 12 * NM and r < 0.35)
        osc = gain > self.g_cliff
        out = {k: {} for k in ("Height", "Amplitude", "Phase", "MaxForce", "MinForce")}
        for k, z in (("Trace", self.z), ("Retrace", self.z[::-1])):
            h = z * (1 - min(lag, 0.9)) + rng.normal(0, 0.05 * NM, n)
            h = np.convolve(h, np.ones(1 + int(4 * lag)) / (1 + int(4 * lag)), mode="same")
            if k == "Retrace":
                h = h[::-1]
            dz = np.diff(z, prepend=z[0])
            drop = np.where(dz < 0, -dz, 0) * self.steep * rate / 2      # downhill demand per pixel
            lost = drop > A0 * (1 - r)
            A_sp = A0 * r
            amp = A_sp + rng.normal(0, 0.003 * A_sp, n) + lag * 0.05 * A_sp
            amp[lost] = A_sp + 0.8 * (A0 - A_sp)
            ph = 120 + rng.normal(0, 1.0, n)
            ph[lost] = 89.5
            F = 0.3 * NN + rng.normal(0, 0.05 * NN, n)
            if repulsive:
                ph = 60 + rng.normal(0, 2, n)
                F = F + 20 * NN
            if osc:
                amp = A_sp + 0.05 * A_sp * (-1) ** np.arange(n)
                F = F + 40 * NN
            if self.extra_force is not None:
                F = F + self.extra_force(A0, r, gain, rate)
            out["Height"][k] = h
            out["Amplitude"][k] = amp
            out["Phase"][k] = ph
            out["MaxForce"][k] = F
            out["MinForce"][k] = -1 * NN + 0 * F
        return {"number": len(self.calls) - 1, "data": out}
