"""Hard force constraint bookkeeping for Challenge 1 (algorithms B and C).

The cap is hard in every phase. The ledger sees every measured line (the driver records it
before the search sees it), so no excursion can go unreported:

* a line above the cap is a *violation*: it is recorded, the setting and every setting at
  least as aggressive (A0 not smaller, r not larger, gain not smaller, rate not smaller) is
  banned, and the selection margin tightens;
* a line between the margin and the cap is *uncertain*: it may be re-measured once;
* tuning and final-image compliance are reported separately.

A line's MaxForce is one pixel's worst case, so a clean history does not prove the next
line is safe: the ledger never claims that an excursion was prevented.
"""
from __future__ import annotations

import math

NN = 1e-9

# Integral-gain stability on AC240 at 1 Hz, measured on the twin (results/map_AC240_gain.json
# and the benchmark's first unstable gains): the first unstable gain falls with the free
# amplitude roughly as A0^-0.37. GAIN_ENVELOPE is the lower envelope through every observed
# onset (59.6 @ 6.3 nm, 47.7 @ 9.1, 45 @ 15, 42.8 @ 19.2, 38.1 @ 27.9, 30 @ 40 nm).
GAIN_ENVELOPE = dict(g_ref=54.7, A0_ref=6.3e-9, exponent=0.372, probe="AC240")
GAIN_FRACTION = 0.6          # stay this far below the envelope: the twin gives no warning
# The envelope is not monotonic at the small-amplitude end: on dev sample c00 (A0 3 nm, r 0.35,
# 1 nm setpoint) the loop oscillated at gain 33 (lag1 -0.62, amplitude error x gain up 43 %)
# with no force warning, while 25.4 was stable. Absolute ceiling: 0.73 x that lowest onset.
GAIN_ABS_MAX = 24.0


def gain_ceiling(inst, A0: float, fraction: float = GAIN_FRACTION) -> float:
    """Largest integral gain algorithms B and C will use at free amplitude A0.

    Measured for AC240. For another lever it is scaled by its amplitude bandwidth f0/(2Q)
    relative to AC240's and never raised above AC240's value: an untested assumption, so
    a stricter fraction (0.5) is used."""
    g = GAIN_ENVELOPE["g_ref"] * (A0 / GAIN_ENVELOPE["A0_ref"]) ** (-GAIN_ENVELOPE["exponent"])
    if (getattr(inst, "probe", "") or "AC240") != GAIN_ENVELOPE["probe"]:
        bw = inst.f0 / (2 * inst.q)
        bw_ref = 60.5e3 / (2 * 120.0)
        return float(min(0.5 * g, GAIN_ABS_MAX) * min(1.0, bw / bw_ref))
    return float(min(fraction * g, GAIN_ABS_MAX))


class ForceLedger:
    def __init__(self, cap: float, margin_frac: float = 0.5):
        self.cap = float(cap)
        self.base_frac = float(margin_frac)
        self.records: list[dict] = []
        self.banned: list[tuple] = []
        self.violations: list[dict] = []
        self.scatter = 1.0                       # worst max/min ratio of repeated lines

    # ------------------------------------------------------------------ margin
    def margin(self) -> float:
        """Selection margin: half the cap, tightened by 0.8 per violation (twice at most)
        and by 0.8 more if repeated lines at one setting scatter by more than 2x."""
        frac = self.base_frac * 0.8 ** min(len(self.violations), 2)
        if self.scatter > 2.0:
            frac *= 0.8
        return frac * self.cap

    # ------------------------------------------------------------------ record
    def record(self, phase: str, A0: float, r: float, gain: float, rate: float, fmax: float,
               note: str = "") -> dict:
        rec = dict(phase=phase, A0=A0, r=r, gain=gain, rate=rate, fmax=fmax,
                   over=bool(fmax > self.cap), note=note, index=len(self.records))
        same = [x for x in self.records if x["phase"] == phase and _same((A0, r, gain, rate), _key(x))]
        if same:
            vals = [max(x["fmax"], 0.05 * NN) for x in same] + [max(fmax, 0.05 * NN)]
            self.scatter = max(self.scatter, max(vals) / min(vals))
        self.records.append(rec)
        if rec["over"]:
            self.violations.append(rec)
            self.banned.append((A0, r, gain, rate))
        return rec

    # ------------------------------------------------------------------ queries
    def is_banned(self, A0: float, r: float, gain: float, rate: float) -> bool:
        """At least as aggressive as a setting that already broke the cap."""
        for a, rr, g, ra in self.banned:
            if A0 >= 0.97 * a and r <= rr + 1e-6 and gain >= 0.97 * g and rate >= 0.97 * ra:
                return True
        return False

    def status(self, fmax: float) -> str:
        if fmax > self.cap:
            return "violation"
        if fmax > self.margin():
            return "uncertain"
        return "safe"

    def summary(self, phase: str) -> dict:
        rs = [x for x in self.records if x["phase"] == phase]
        if not rs:
            return dict(lines=0)
        over = [x for x in rs if x["over"]]
        return dict(lines=len(rs), fmax_nN=max(x["fmax"] for x in rs) / NN,
                    over_cap_lines=len(over),
                    max_excess_nN=max((x["fmax"] - self.cap for x in over), default=0.0) / NN,
                    compliant=not over)


def _key(x):
    return (x["A0"], x["r"], x["gain"], x["rate"])


def _same(a, b):
    return all(math.isclose(u, v, rel_tol=1e-3, abs_tol=1e-6) for u, v in zip(a, b))
