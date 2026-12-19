"""Line-by-line supervisor for the final Challenge-3 frame, as an operator would run it:
look at each finished line (trace + retrace) and make at most one gradual change for the
next line.  It reacts to the CAUSE, not just to a failure (A's guard raised r for every
non-attractive line, which on c01's downhill tracking losses removed tracking reserve):

  oscillation (C2-B2 growth rule)                  gain x 0.7
  repulsive touch (phase <= 90 with force)  or      r + 0.05 (gentler), at most 0.9
    f99 > 2 nN
  force spike > 6 nN at an attractive reading       rate x 0.85, once per frame (an edge impact;
                                                    on dev c03 the spikes stayed at lower rates)
  tracking loss / switching without force          rate x 0.8 (the tip lost the surface)
  fidelity: trace-retrace RMS above the tuning     adaptive only: rate x 0.85
    limit (A's rule)
  adaptive only: two clean lines since the last     rate x 1.15, up to the cap (0.95 x the
    change, tr_rt <= 0.6 x limit, no miss           first bad tuning rate, else 10 Hz)

The rate never goes below the tuning reference rate.  Every decision is logged.
"""
from __future__ import annotations

from afmac.c3x import features

NN = 1e-9


class Supervisor:
    name = "c3x-supervisor"

    def __init__(self, inst, A0, r, gain, rate, ref, tr_limit, adaptive=False, rate_floor=1.0, rate_cap=10.0,
                 r_max=0.9, f99_max=2 * NN, spike_max=6 * NN):
        self.inst, self.A0, self.r, self.gain, self.rate = inst, A0, r, gain, rate
        self.ref, self.tr_limit, self.adaptive = ref, tr_limit, adaptive
        self.rate_floor, self.rate_cap, self.r_max = rate_floor, min(rate_cap, 10.0), r_max
        self.f99_max, self.spike_max = f99_max, spike_max          # B3 passes relative limits when needed
        self.decisions, self.clean_run, self.first, self.spike_slowed = [], 0, True, False

    def settings(self):
        return {**self.inst.scan_for(self.A0, self.r), "gain": self.gain, "scan_rate": self.rate}

    def start(self, scan):
        return {**scan, **self.settings()}

    def update(self, line):
        f = features.line_features(line, self.A0, self.A0 * self.r)
        cls, _ = features.classify_nonattractive(line, self.A0, self.A0 * self.r, changed=not self.first and
                                                 self.clean_run == 0, run_start=self.first)
        self.first = False
        touch, lost = cls["repulsive_touch"], cls["tracking_loss"] + cls["switching"]
        spike_att = f.get("fmax", 0) > self.spike_max and touch == 0
        act, why = "hold", ""
        if features.oscillating(f, self.ref):
            self.gain *= 0.7
            act, why = "gain_cut", "oscillation"
        elif touch or f.get("f99", 0) > self.f99_max:
            if self.r < self.r_max - 1e-9:
                self.r = min(self.r + 0.05, self.r_max)
                act, why = "r_up", "repulsive touch" if touch else "f99 above the limit"
            else:
                act, why = self._slower(0.85, "force at the r ceiling")
        elif spike_att and not self.spike_slowed:
            self.spike_slowed = True          # once: on dev c03 (blazed wall) slowing did not remove them
            act, why = self._slower(0.85, "force spike at an attractive reading")
        elif lost:
            act, why = self._slower(0.8, "tracking loss")
        elif self.adaptive and f["tr_rt"] > self.tr_limit:
            act, why = self._slower(0.85, "trace-retrace above the tuning limit")
        elif self.adaptive and self.clean_run >= 2 and f["tr_rt"] <= 0.6 * self.tr_limit and not f["nonatt"] \
                and self.rate < self.rate_cap * 0.999:
            self.rate = min(self.rate * 1.15, self.rate_cap)
            act, why = "faster", "two clean lines with fidelity margin"
        self.clean_run = 0 if act != "hold" else self.clean_run + 1
        self.decisions.append(dict(number=line["number"], action=act, why=why, r=self.r, gain=self.gain,
                                   rate=self.rate, nonatt=f["nonatt"], classes=cls, fmax=f.get("fmax"),
                                   f99=f.get("f99"), tr_rt=f["tr_rt"], amp_err=f.get("amp_err")))
        return self.settings() if act != "hold" else None

    def _slower(self, k, why):
        if self.rate <= self.rate_floor * 1.001:
            return "hold", why + " (at the rate floor)"
        self.rate = max(self.rate * k, self.rate_floor)
        return "slower", why

    def report(self):
        return dict(guard=self.decisions)
