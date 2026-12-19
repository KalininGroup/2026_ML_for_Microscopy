"""One-pass scalar decisions, with a separate evaluator for simulations with ground truth."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import inputs, starter
from .integrity import numeric
from .stopping import measure
from .stopping._pins import PINS
from .stopping.controller import harmonic
from .stopping.serial import ARMS, FIXED, serial

METHODS = (*ARMS, "matched")
REPORT_LOOKS = (4, 8, 16)
ASSETS = Path(__file__).resolve().parent / "stopping"


@lru_cache(maxsize=1)
def constants():
    return tuple(numeric(ASSETS, key, PINS) for key in ("models.json", "cuts.json", "matched.json"))


def information(pairs):
    """Information after each paid pair. Identical weights to the serial controller."""
    amp, noise = np.zeros(2), np.zeros(2)
    trace = []
    for p in pairs:
        row, _ = measure.observe(p)
        h, c = row[:2], row[2:]
        weight = np.clip(np.sqrt(h / c), .002, .65)
        amp += weight * np.sqrt(c * h)
        noise += c * weight**2
        trace.append(float(harmonic(amp**2 / np.maximum(noise, 1e-14))))
    return trace


@dataclass(frozen=True)
class Result:
    method: str
    issue: bool
    reason: str
    pairs: int
    image: np.ndarray
    estimate: float
    width: float
    object_counts: float
    reference_counts: float
    history: tuple

    def record(self):
        """No quantitative value is exposed on a refusal."""
        return dict(
            method=self.method, decision="report" if self.issue else "withhold",
            reason=self.reason, object_frames=self.pairs, reference_frames=self.pairs,
            total_frames=2 * self.pairs, object_counts_per_pixel=self.object_counts,
            reference_counts_per_pixel=self.reference_counts,
            contrast_rad=self.estimate if self.issue else None,
            width_rad=self.width if self.issue else None,
            band_rad=[self.estimate - self.width / 2, self.estimate + self.width / 2] if self.issue else None,
            band_type="three-look Student" if is_arithmetic(self.method) else "fixed tolerance",
            information_by_paid_pair=list(self.history), simulation_only=True,
            quantitative_use=False,
        )


def is_arithmetic(method):
    return method in ("starter", "matched") or method.startswith("arithmetic")


def arithmetic(history, name, tolerance):
    phase, visibility = [], []
    for n in range(1, 17):
        item = starter.reconstruct(*next(history))
        phase.append(item.phase)
        visibility.append(item.visibility)
        if n not in REPORT_LOOKS:
            continue
        fixed = name in FIXED
        if fixed and name != f"arithmetic{n}":
            continue
        decision = starter.estimate(phase, visibility, tolerance=tolerance)
        which = decision["decision"]
        if fixed or which != "acquire_more" or n == 16:
            reason = "fixed" if fixed else {
                "accept": "width_threshold",
                "invalid": "weak_sideband",
                "acquire_more": "precision_budget_exhausted",
            }[which]
            return n, fixed or which == "accept", np.mean(phase, axis=0), reason, decision
    raise ValueError("Arithmetic schedule failed.")


def replay(source, method="wait"):
    """Advance one controller up to its own terminal look. No truth parameter exists."""
    if not __debug__:
        raise ValueError("Keep input and consistency checks enabled.")
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}.")
    model, cuts, match = constants()
    seen = []

    def paid():
        for p in source:
            value = inputs.pair(p)
            seen.append(value)
            yield value

    stream = paid()
    try:
        if is_arithmetic(method):
            tol = float(match["tolerance"]) if method == "matched" else .030
            n, issue, image, reason, detail = arithmetic(stream, method, tol)
            value, width = detail["estimate_rad"], 2 * detail["half_width_rad"]
        else:
            n, issue, image = serial(stream, method, model, cuts)
            value, width = starter.measurement(image), .060
            if method in FIXED:
                reason = "fixed"
            elif issue:
                reason = "information_reached"
            elif n == 16:
                reason = "budget_exhausted"
            else:
                reason = "predicted_shortfall"
    except StopIteration as exc:
        raise ValueError("The controller requested another pair, but none remained.") from exc
    if n != len(seen) or (issue and n not in REPORT_LOOKS):
        raise ArithmeticError("Incorrect stopping time or accounting.")
    if not np.isfinite(image).all() or not np.isfinite([value, width]).all() or width < 0:
        raise ArithmeticError("Invalid terminal estimate.")
    if abs(starter.measurement(image) - value) > 1.e-10:
        raise ArithmeticError("Terminal scalar differs from the rectangle contrast.")
    dose = np.array([p.mean((-1, -2)) for p in seen]).sum(axis=0)
    return Result(method, bool(issue), reason, int(n), image, float(value), float(width),
                  float(dose[0]), float(dose[1]), tuple(information(seen)))


def compare(raw, methods=METHODS):
    """Offline, matched support. Each controller independently requests its own prefix."""
    if len(methods) != len(set(methods)) or not methods:
        raise ValueError("Choose a nonempty set of distinct methods.")
    return {name: replay(iter(raw), name) for name in methods}


def evaluate(result, target):
    """Score a fixed simulation output. Report quality and attempted-map diagnostics differ."""
    q = starter.metrics(result.image, inputs.phase(target))
    err = q["measurement_error_rad"]
    return dict(**result.record(), phase_rmse_rad=q["phase_rmse_rad"],
                gradient_rmse_rad_per_pixel=q["gradient_rmse_rad_per_pixel"],
                abs_error_rad=err if result.issue else None,
                wrong=bool(err > .030) if result.issue else None,
                vulnerable=bool(err > .020) if result.issue else None,
                band_covers=bool(err <= result.width / 2) if result.issue else None)
