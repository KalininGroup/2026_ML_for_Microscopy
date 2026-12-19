"""Independent checks for cyclic PTO spectra and persistent cAFM sensitivity loss."""
import numpy as np


def loop_span(curve):
    """Robust response range in the recorded units. No signed-current log on PTO."""
    low, high = np.percentile(curve, [5, 95])
    return float(high - low)


def cyclic_check(voltage):
    """Find complete repeated sweeps from voltage alone, then compare corresponding phases.

    A rising current is not a valid assumption for hysteresis. These are heuristics
    for the replay benchmark, not universal physical criteria for rejecting data.
    """
    v = np.asarray(voltage)
    period = next((p for p in range(2, len(v) // 3 + 1)
                   if len(v) % p == 0 and np.allclose(v[:-p], v[p:])), None)
    if not period or np.ptp(v) == 0:
        raise ValueError("Expected at least three complete voltage cycles")

    def shape(curve):
        cycles = np.asarray(curve).reshape(-1, period)
        template = np.median(cycles, axis=0)
        scale = max(loop_span(curve), 1e-30)
        residual = np.abs(cycles - template)
        if np.max(residual) > 2 * scale:
            return "spike"
        if np.count_nonzero(cycles == cycles.max()) >= 3:
            return "flat top"
        if np.median(residual) > 0.12 * scale:
            return "noisy"
        return None
    return shape


class TipReplay:
    """Inject persistent gain loss starting at a 1-based call, with optional gain jitter.

    Ramp from unit gain to the specified gain over ramp_calls affected readings.
    The default of one reproduces a step. Only the measurement channel changes.
    """
    def __init__(self, twin, onset, gain, seed, jitter=0.05, ramp_calls=1):
        if onset < 1 or not 0 <= gain <= 1 or jitter < 0:
            raise ValueError("Invalid onset, gain or jitter")
        if not isinstance(ramp_calls, (int, np.integer)) or ramp_calls < 1:
            raise ValueError("ramp_calls must be a positive integer")
        self.ramp_calls = ramp_calls
        self.twin, self.onset, self.gain = twin, onset, gain
        self.jitter = jitter
        self.rng = np.random.default_rng([seed, 314])
        self.n_measured = 0
        self.energy = twin.energy

    def overview(self):
        return self.twin.overview()

    def full_spectra_for_scoring(self):
        return self.twin.full_spectra_for_scoring()

    def measure(self, row, col):
        curve = self.twin.measure(row, col)
        self.n_measured += 1
        elapsed = max(0, self.n_measured - self.onset + 1)
        gain = self.gain if elapsed >= self.ramp_calls else 1. - (1. - self.gain) * elapsed / self.ramp_calls
        return curve * gain * self.rng.lognormal(0., self.jitter)


def _reference_sites(values, roles, used):
    """Select the two highest-current retained seeds, before seeing any probes."""
    seeds = [i for i, role in enumerate(roles) if role == "seed" and used[i]]
    return sorted(seeds, key=values.__getitem__, reverse=True)[:2]


class ReferenceGuard:
    """One per run. Check two previously conductive seed sites before declaring a fault.

    Values must be log10 currents. All references are billed to the same budget.
    A confirmed drop at both sites stops the run and quarantines new observations
    since the previous successful check. This assumes a stable sample and a healthy
    initial scan. A health alarm is not a diagnosis of tip wear.
    """
    def __init__(self, interval=8, ratio=0.5):
        if interval < 1 or not 0 < ratio < 1:
            raise ValueError("Invalid reference interval or ratio")
        self.interval, self.drop = interval, np.log10(ratio)
        self.last_good = self.alarm = None
        self.references = []

    def poll(self, values, roles, used, remaining, read):
        if self.last_good is None:
            self.references = _reference_sites(values, roles, used)
            self.last_good = roles.count('seed')
        if len(self.references) < 2 or len(values) - self.last_good < self.interval or remaining < 2:
            return False
        for ref in self.references:
            if read(ref) >= values[ref] + self.drop:
                self.last_good = len(values)
                return False
        self.alarm = len(values)
        return True


class DriftGuard:
    """Monitor log10 current with sparse probes and two-site confirmation.

    A one-sided cumulative sum of prediction errors can request a check early.
    Only reference measurements can trigger warnings or stops. A warning keeps
    the scan running. A stop discards the batch since the last non-stop check.
    Use a new instance for each run, starting with healthy conductive sites.
    warning and alarm are one-based call numbers, or None. Each entry in checks
    stores (last call, reason, less-negative log10 ratio among probed sites).
    """

    def __init__(self, interval=18, watch_interval=6, warning_ratio=.82, stop_ratio=.5,
                 trigger=3.5):
        if not 0 < stop_ratio < warning_ratio < 1:
            raise ValueError("Require 0 < stop_ratio < warning_ratio < 1")
        if not 1 <= watch_interval <= interval or not np.isfinite(trigger) or trigger <= 0:
            raise ValueError("Invalid interval or trigger")
        self.interval = interval
        self.watch_interval = watch_interval
        self.warn_drop = np.log10(warning_ratio)
        self.stop_drop = np.log10(stop_ratio)
        self.trigger = trigger
        self.score = 0.
        self.watch = False
        self.references = []
        self.last_good = self.warning = self.alarm = None
        self.checks = []

    def observe(self, value, mean, std):
        # Clip a single spatial surprise, and ignore small fluctuations.
        residual = (mean - value) / max(std, .05)
        self.score = max(0., self.score + np.clip(residual, -2., 2.) - .4)
        # Do not wait for a long trend after an abrupt fivefold shortfall.
        if mean - value >= .70:
            self.score = self.trigger

    def poll(self, values, roles, used, remaining, read):
        if self.last_good is None:
            self.references = _reference_sites(values, roles, used)
            self.last_good = roles.count("seed")
        if len(self.references) < 2 or remaining < 2:
            return False
        gap = len(values) - self.last_good
        if self.score >= self.trigger and gap >= 3:
            reason = "residual"
        elif self.watch and gap >= self.watch_interval:
            reason = "watch"
        elif gap >= self.interval:
            reason = "scheduled"
        elif remaining <= 4 and gap >= self.watch_interval:
            reason = "final"
        else:
            return False

        first, second = self.references
        delta = read(first) - values[first]
        # The less affected of the two sites determines the verdict.
        if delta < self.warn_drop:
            delta = max(delta, read(second) - values[second])
        self.score = 0.
        self.checks.append((len(values), reason, float(delta)))
        self.watch = delta < max(self.warn_drop, np.log10(.90))
        if delta < self.warn_drop and self.warning is None:
            self.warning = len(values)
        if delta < self.stop_drop:
            self.alarm = len(values)
            return True
        self.last_good = len(values)
        return False
