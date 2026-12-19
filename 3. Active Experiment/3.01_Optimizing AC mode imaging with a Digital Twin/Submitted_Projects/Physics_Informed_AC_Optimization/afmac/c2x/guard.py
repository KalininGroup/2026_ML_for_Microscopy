"""Final-image guard for Challenge 2, modelled on what an operator does.

After every line it classifies the non-repulsive readings (features.classify_pixels) and
acts only on causes that a setting change can fix:

* engagement, change transients, turnarounds, isolated boundary noise: no action.  Raising
  the interaction to hide a one-pixel transient would raise the force on all later lines.
* oscillation signature, or a peak force above 3x the first lines' level: gain x 0.8.
* marginal or switching readings that persist (>= 2 on one line, or on two lines in a
  row), or a line margin below 1 deg twice in a row: step r toward the measured safest
  setpoint at this amplitude (r_safe, the largest tuning margin) by 0.025, or 0.05 for
  switching.  If r is already at r_safe: raise A0 by 5 % (at most twice).
* tracking loss on >= 3 pixels in two lines in a row: scan rate x 0.8 (never below 0.1 Hz).
* after 8 clean lines with margin >= m_req + 3 deg, step back toward the chosen setpoint
  by 0.025 (never past it): the extra margin costs force.

Every change and its reason is recorded in ``history``.
"""
from __future__ import annotations

import numpy as np

from afmac import core
from afmac.c2x import drive, features

RATE_MIN = 0.1


class OperatorGuard:
    name = "operator-guard-c2x"

    def __init__(self, inst, A0, r, gain, rate, r_safe=None, m_req=3.0, A0_steps=2, osc_rule="lag1"):
        self.inst, self.A0, self.r, self.gain, self.rate = inst, A0, r, gain, max(rate, RATE_MIN)
        self.r0, self.A00 = r, A0
        self.r_safe = r if r_safe is None else r_safe
        self.m_req, self.A0_steps = m_req, A0_steps
        self.prev_key, self.first = None, True
        self.bad_streak, self.low_margin_streak, self.track_streak, self.clean = 0, 0, 0, 0
        self.f_ref, self.history = None, []
        self.osc_rule, self.fmed_ref = osc_rule, None

    def settings(self):
        self.r = min(self.r, drive.r_max(self.inst, self.A0))       # twin setpoint ceiling (5 V)
        return {**self.inst.scan_for(self.A0, self.r), "gain": self.gain, "scan_rate": self.rate}

    def start(self, scan):
        return {**scan, **self.settings()}

    def _toward_safe(self, step):
        if abs(self.r - self.r_safe) > 1e-9:
            d = np.sign(self.r_safe - self.r) * min(step, abs(self.r_safe - self.r))
            self.r = float(np.clip(self.r + d, 0.05, 0.95))
            return f"r -> {self.r:.3f} (toward r_safe {self.r_safe:.3f})"
        if self.A0_steps > 0:
            self.A0 *= 1.05
            self.A0_steps -= 1
            return f"A0 -> {self.A0*1e9:.1f} nm (r already at r_safe)"
        return "no safer setting left"

    def update(self, line):
        A_sp = self.r * self.A0
        f = features.line_features(line, A0=self.A0, A_sp=A_sp)
        key = (self.A0, self.r, self.gain, self.rate)
        changed = self.prev_key is not None and key != self.prev_key
        cl = features.classify_pixels(line, f, changed=changed, run_start=self.first, A0=self.A0, A_sp=A_sp,
                                      osc_rule=self.osc_rule)
        self.first, self.prev_key = False, key
        actions = []
        if features.oscillating(f, self.osc_rule, {"fmed": self.fmed_ref} if self.fmed_ref else None):
            self.gain *= 0.8
            actions.append("gain x0.8 (oscillation)")
        elif self.f_ref is not None and f["fmax"] > 3 * self.f_ref:
            self.gain *= 0.8
            actions.append("gain x0.8 (force spike)")
        if len(self.history) < 3:
            self.f_ref = f["f99"] if self.f_ref is None else max(self.f_ref, f["f99"])
            self.fmed_ref = f["fmed"] if self.fmed_ref is None else max(self.fmed_ref, f["fmed"])
        persistent = cl["marginal"] + cl["switching"]
        self.bad_streak = self.bad_streak + 1 if persistent >= 1 else 0
        self.low_margin_streak = self.low_margin_streak + 1 if f["margin_inner"] < 1.0 else 0
        self.track_streak = self.track_streak + 1 if cl["tracking_loss"] >= 3 else 0
        if persistent >= 2 or self.bad_streak >= 2 or self.low_margin_streak >= 2:
            actions.append(self._toward_safe(0.05 if cl["switching"] else 0.025))
            self.bad_streak = self.low_margin_streak = 0
            self.clean = 0
        elif self.track_streak >= 2 and self.rate > RATE_MIN:
            self.rate = max(RATE_MIN, self.rate * 0.8)
            actions.append(f"rate -> {self.rate:.2f} Hz (tracking loss)")
            self.track_streak = 0
        elif f["nonrep"] == 0 and f["margin"] >= self.m_req + 3:
            self.clean += 1
            if self.clean >= 8 and abs(self.r - self.r0) > 1e-9:
                d = np.sign(self.r0 - self.r) * min(0.025, abs(self.r0 - self.r))
                self.r = float(self.r + d)
                actions.append(f"r -> {self.r:.3f} (relax toward the chosen setpoint)")
                self.clean = 0
        else:
            self.clean = 0
        self.history.append(dict(number=line.get("number"), A0=self.A0, r=self.r, gain=self.gain, rate=self.rate,
                                 nonrep=f["nonrep"], margin=f["margin"], fmax=f["fmax"], classes=cl,
                                 action="; ".join(actions) or "hold"))
        return self.settings()

    def report(self):
        return {"guard": self.history}


__all__ = ["OperatorGuard", "core"]
