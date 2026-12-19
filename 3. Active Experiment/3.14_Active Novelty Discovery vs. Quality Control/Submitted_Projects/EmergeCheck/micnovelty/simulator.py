"""Recorded microscope interface and deterministic measurement failures."""

from collections import Counter
from copy import copy
from dataclasses import dataclass
from hashlib import blake2b, file_digest
from pathlib import Path

import mexpsimu
import numpy as np

from .signals import CycleGeometry

PRESETS = ("PTO_BEPS_1d3um", "PTO_BEPS_1d7um", "PTO_BEPS_3um")
FAMILIES = ("spikes", "low_snr", "contact_loss", "clipping")
SCENARIOS = ("replay", "transient", "mixed", "drift_holdout")
DRIFT_STRESS = {"drift_step_holdout": "drift_step", "drift_smooth_holdout": "drift_smooth"}
FAMILY_SCENARIOS = {f"{family}_only": family for family in FAMILIES}
PREVALENCE = 0.10
BURST_CALLS = 10


def rng_for(*tokens):
    data = "|".join(map(str, tokens)).encode("utf-8")
    entropy = int.from_bytes(blake2b(data, digest_size=16).digest(), "little")
    return np.random.default_rng(entropy)


@dataclass
class Scene:
    """Evaluator data. This object never enters the policy."""

    name: str
    topography: np.ndarray
    response_mean: np.ndarray
    cube: np.ndarray
    geometry: CycleGeometry
    regions: np.ndarray
    opening: np.ndarray
    opening_threshold: float
    dataset_sha256: str


def load_scene(name):
    scope = mexpsimu.Microscope(name)
    voltage, _ = scope.spectroscopy()
    geometry = CycleGeometry(voltage)
    regions, opening, threshold = geometry.reference_regions(scope.dataset.spectra)
    with Path(scope.dataset.path).open("rb") as data:
        digest = file_digest(data, "sha256").hexdigest()
    return Scene(name, scope.scan_image("image"), scope.scan_image("image2"),
                 scope.dataset.spectra, geometry, regions, opening, threshold, digest)


def distort(y, family, rng, *, persistent_rng=None):
    """Apply one labeled perturbation. The floor also models background jitter."""
    q05, q95 = np.quantile(y, [0.05, 0.95])
    span = max(float(q95 - q05), np.finfo(float).eps)
    mid = (q05 + q95) / 2
    jitter = rng.normal(0.0, 0.008 * span, y.size)
    control = persistent_rng if persistent_rng is not None else rng
    severity = control.uniform()
    if family == "none":
        return y + jitter
    if family == "spikes":
        out = y + jitter
        ix = rng.choice(y.size, rng.integers(1, 6), replace=False)
        out[ix] += rng.choice([-1.0, 1.0], len(ix)) * span * (0.18 + 1.1 * severity)
        return out
    if family == "low_snr":
        return y + jitter + rng.normal(0, span * (0.04 + 0.3 * severity), y.size)
    if family == "contact_loss":
        return mid + (0.015 + 0.13 * severity) * (y - mid) + rng.normal(
            0, span * (0.025 + 0.12 * severity), y.size
        )
    if family == "clipping":
        width = span * (0.23 + 0.42 * severity)
        side = control.choice([-1.0, 1.0])
        limit = mid + side * width / 2
        return np.minimum(y + jitter, limit) if side > 0 else np.maximum(y + jitter, limit)
    if family == "drift":
        sign = rng.choice([-1.0, 1.0])
        return y + jitter + sign * span * (0.14 + 0.95 * severity) * np.linspace(-0.5, 0.5, y.size)
    if family in DRIFT_STRESS.values():
        time = np.linspace(0, 1, y.size)
        onset = rng.uniform(.25, .75)
        change = rng.choice([-1., 1.]) * span * (.14 + .95 * severity)
        profile = (time >= onset) if family == "drift_step" else (
            0.5 + 0.5 * np.tanh((time - onset) / rng.uniform(.13, .33))
        )
        return y + jitter + change * profile
    raise ValueError(f"Unknown artifact family {family}")


def persistent_mask(shape, seed, name):
    row, col = np.indices(shape)
    rng = rng_for("patch", seed, name)
    r, c = rng.uniform(0.18, 0.82, size=2)
    distance = ((row / (shape[0] - 1) - r) / 0.8) ** 2 + (col / (shape[1] - 1) - c) ** 2
    mask = np.zeros(shape, dtype=bool)
    nearest = np.argsort(distance.ravel(), kind="stable")[:round(mask.size * 0.05)]
    mask.ravel()[nearest] = True
    return mask


def burst_timeline(seed, name):
    """Yield the fault of each successive call, whatever its position.

    A two-state Markov chain starts from its stationary law, so every call is faulty with
    probability PREVALENCE. Bursts last BURST_CALLS calls on average and keep one family.
    """
    rng = rng_for("burst", seed, name)
    family, onset = "none", PREVALENCE
    while True:
        if family == "none":
            if rng.uniform() < onset:
                family = str(rng.choice(FAMILIES))
        elif rng.uniform() < 1 / BURST_CALLS:
            family = "none"
        onset = PREVALENCE / ((1 - PREVALENCE) * BURST_CALLS)
        yield family


class ControlledMicroscope:
    """Drop-in acquisition methods. Evaluator metadata lives in a separate ledger."""

    def __init__(self, name, scenario, seed, truth, *, base_scope=None):
        if scenario not in (*SCENARIOS, *DRIFT_STRESS, *FAMILY_SCENARIOS, "burst"):
            raise ValueError(f"Unknown scenario {scenario}")
        # mexpsimu 0.1.1 stores the tip in an immutable position object and
        # replaces that object on a move. A shallow copy shares only read data.
        self._scope = mexpsimu.Microscope(name) if base_scope is None else copy(base_scope)
        self._name = name
        self._scenario = scenario
        self._seed = seed
        self._truth = truth
        self._counts = Counter()
        shape = self._scope.dataset.measurement_shape
        self._patch = persistent_mask(shape, seed, name) if scenario == "mixed" else None
        self._timeline = burst_timeline(seed, name) if scenario == "burst" else None

    @property
    def position(self):
        return self._scope.position

    def scan_image(self, channel=None):
        return self._scope.scan_image(channel)

    def move_tip(self, x, y, units="um"):
        return self._scope.move_tip(x, y, units=units)

    def spectroscopy(self, x=None, y=None, units="um"):
        v, native = self._scope.spectroscopy(x, y, units=units)
        row, col = self.position.row, self.position.col
        location = (row, col)
        self._counts[location] += 1
        attempt = self._counts[location]
        family = "none"
        if self._scenario == "replay":
            response = native
        else:
            rng = rng_for("reading", self._name, self._scenario, self._seed, row, col, attempt)
            persistent = self._patch is not None and self._patch[row, col]
            probability = 0.05 if self._scenario == "mixed" else PREVALENCE
            if persistent:
                family = "clipping"
            elif self._timeline is not None:
                family = next(self._timeline)
            elif rng.uniform() < probability:
                if self._scenario == "drift_holdout":
                    family = "drift"
                elif self._scenario in DRIFT_STRESS:
                    family = DRIFT_STRESS[self._scenario]
                elif self._scenario in FAMILY_SCENARIOS:
                    family = FAMILY_SCENARIOS[self._scenario]
                else:
                    family = str(rng.choice(FAMILIES))
            setting = rng_for("persistent", self._name, self._seed, row, col) if persistent else None
            response = distort(native, family, rng, persistent_rng=setting)
        self._truth.append((row, col, attempt, family))
        return v.copy(), response
