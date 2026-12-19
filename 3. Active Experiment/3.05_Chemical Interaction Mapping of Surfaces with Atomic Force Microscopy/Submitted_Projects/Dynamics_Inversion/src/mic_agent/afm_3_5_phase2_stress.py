# SPDX-License-Identifier: MIT
"""Challenge 3.5 evaluator-side stress truths (``bench/AFM_3_5_PROTOCOL.md`` section 4.2).

Control ``mismatch_and_drift_lag_stress`` (``blocks: false``, reported only). The gated Phase-2
evaluator may call :func:`stress_twin` only on ``design_dev`` (10-19), only after Council gate C-3
and the SF2 reservation, and only inside the isolated ``python -I -B`` evaluator subprocess. This
module has no CLI and no production entry point. It never runs a stress suite by itself, never
reads ``MIC_3_5_SALT`` and never derives seeds: the caller passes explicit truth and noise streams.

The three frozen stresses reuse ``d(x,y) = apex_depth_ev`` and ``z_eq(x,y) = z_eq_a`` of the
unmodified ``SyntheticTruth``. Each runs under the same empirical noisy condition as the primary
run, except for the stated perturbation:

1. ``short_range_non_morse``: apex term
   ``0.25 U_Morse + 0.75 d [2.8 (r0/r) exp(-(r - r0)/lam) - 3.8 (r0/r)^6]`` with
   ``r = z - z_eq + r0``, ``r0 = 2.50 A``, ``lam = 0.35 A``. Unshifted well depth is exactly ``-d``
   with zero slope at ``z = z_eq``. The bulk term is the original one. ``noisy`` condition.
2. ``bulk_form_mismatch``: original Morse apex, bulk ``BulkVdWModel(p=2, c0=100, cx=100 cx/c0,
   cy=100 cy/c0, delta_a=9.5)`` plus ``-V_es(x,y)/(z + 6.0)`` with
   ``V_es = 0.30 [1 + 0.50 sin(2 pi x/18 + phi_x) cos(2 pi y/18 + phi_y)]`` eV A. ``noisy`` condition.
3. ``drift_lag``: original truth, the frozen ``drift_lag`` condition (1x empirical noise,
   ``(0.003, 0, 0)`` A/s drift, ``tau_z_s = 0.030`` s).

Far-zero gauge follows the baseline convention: ``potentials_ev(..., z_far_a=29.0)`` subtracts the
value at 29.0 A from each term (``score_reconstruction`` passes ``z_far_a = z_eval[-1] = 29.0``).
Forces are the analytic ``F = -dU/dz``. ``df_eq_hz`` and ``current_eq_na`` are inherited unchanged
from ``SyntheticTruth``, so the frequency shift uses the same 32-point Gauss-Chebyshev quadrature
over ``force_ev_per_a``, and the tunnelling current is the original function.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import numpy as np

from mic_agent.afm_3_5_baseline import (
    ProbeDynamicsParams,
    SyntheticAFMTwin,
    SyntheticTruth,
    make_synthetic_truth,
)
from mic_agent import afm_3_5_phase2_eval as _p2

__all__ = [
    "STRESS_CONDITIONS",
    "STRESS_BASE_CONDITION",
    "ShortRangeNonMorseTruth",
    "BulkFormMismatchTruth",
    "stress_truth",
    "stress_twin",
]

# Frozen section 4.2 constants
R0_A = 2.50
LAMBDA_Y_A = 0.35
MORSE_WEIGHT = 0.25
CORE_WEIGHT = 0.75
YUKAWA_COEF = 2.8
TAIL_COEF = 3.8
STRESS_Z_FAR_A = 29.0
P2_C0 = 100.0
P2_DELTA_A = 9.5
ES_V0_EV_A = 0.30
ES_MOD = 0.50
ES_PERIOD_A = 18.0
ES_DELTA_A = 6.0

STRESS_CONDITIONS = ("short_range_non_morse", "bulk_form_mismatch", "drift_lag")
# Each stress runs under the primary empirical noisy condition, except drift_lag (its own frozen row).
STRESS_BASE_CONDITION = {
    "short_range_non_morse": "noisy",
    "bulk_form_mismatch": "noisy",
    "drift_lag": "drift_lag",
}
# Expected frozen pins in the Phase-2 evaluator; any mismatch or absence fails closed.
_EXPECTED_CONDITIONS = {
    "noisy": {"noise_scale": 1.0, "tau_z_s": 0.015, "drift": (0.0, 0.0, 0.0)},
    "drift_lag": {"noise_scale": 1.0, "tau_z_s": 0.030, "drift": (0.003, 0.0, 0.0)},
}
_EXPECTED_NOISE_CSV_SHA256 = "d23e9904b69383dc4caf68d952aa5a2dd4c8c3e2ebc63f522e0cdd4575a5980e"

GuardViolation = _p2.GuardViolation


# ---------------------------------------------------------------------------
# Stress truths
# ---------------------------------------------------------------------------

def _core_bracket(r: np.ndarray) -> np.ndarray:
    """g(r) = 2.8 (r0/r) exp(-(r - r0)/lam) - 3.8 (r0/r)^6; g(r0) = -1, g'(r0) = 0."""
    return YUKAWA_COEF * (R0_A / r) * np.exp(-(r - R0_A) / LAMBDA_Y_A) - TAIL_COEF * (R0_A / r) ** 6


def _core_bracket_deriv(r: np.ndarray) -> np.ndarray:
    """dg/dr, analytic."""
    yuk = YUKAWA_COEF * R0_A * np.exp(-(r - R0_A) / LAMBDA_Y_A) * (-1.0 / r**2 - 1.0 / (LAMBDA_Y_A * r))
    tail = 6.0 * TAIL_COEF * R0_A**6 / r**7
    return yuk + tail


@dataclasses.dataclass(frozen=True)
class ShortRangeNonMorseTruth(SyntheticTruth):
    """Stress 1: Morse/Yukawa/r^-6 short-range apex with the original bulk and current."""

    def _r(self, x_a, y_a, z_a) -> np.ndarray:
        r = np.asarray(z_a, dtype=float) - self.z_eq_a(x_a, y_a) + R0_A
        if not np.all(np.isfinite(r)) or np.any(r <= 0.0):
            raise ValueError("short_range_non_morse: r must be finite and positive")
        return r

    def _apex_unshifted(self, x_a, y_a, z_a) -> np.ndarray:
        d = self.apex_depth_ev(x_a, y_a)
        zeq = self.z_eq_a(x_a, y_a)
        m = np.exp(-self.alpha_inv_a * (np.asarray(z_a, dtype=float) - zeq))
        u_morse = d * (m**2 - 2.0 * m)
        return MORSE_WEIGHT * u_morse + CORE_WEIGHT * d * _core_bracket(self._r(x_a, y_a, z_a))

    def potentials_ev(self, x_a, y_a, z_a, z_far_a: float | None = None):
        """Return (u_total_ev, u_apex_ev, u_bulk_ev)."""
        u_apex = self._apex_unshifted(x_a, y_a, z_a)
        if z_far_a is not None:
            u_apex = u_apex - self._apex_unshifted(x_a, y_a, float(z_far_a))
        u_bulk = self.bulk_model().potential_ev(x_a, y_a, z_a, z_far_a=z_far_a)
        return u_apex + u_bulk, u_apex, u_bulk

    def force_ev_per_a(self, x_a, y_a, z_a) -> np.ndarray:
        """Analytic F = -dU/dz in eV/A."""
        d = self.apex_depth_ev(x_a, y_a)
        zeq = self.z_eq_a(x_a, y_a)
        m = np.exp(-self.alpha_inv_a * (np.asarray(z_a, dtype=float) - zeq))
        f_morse = 2.0 * self.alpha_inv_a * d * m * (m - 1.0)
        f_core = -CORE_WEIGHT * d * _core_bracket_deriv(self._r(x_a, y_a, z_a))
        return MORSE_WEIGHT * f_morse + f_core + self.bulk_model().force_ev_per_a(x_a, y_a, z_a)


@dataclasses.dataclass(frozen=True)
class BulkFormMismatchTruth(SyntheticTruth):
    """Stress 2: original Morse apex, p = 2 bulk plus a spatially varying electrostatic term.

    The p = 2 bulk is carried by the inherited fields (``bulk_p = 2``, ``bulk_c0 = 100``, scaled
    ``bulk_cx``/``bulk_cy``, ``bulk_delta_a = 9.5``), so ``bulk_model()`` returns it exactly.
    ``u_bulk_ev`` reports the whole non-apex background (p = 2 vdW plus electrostatic).
    """

    def v_es_ev_a(self, x_a, y_a) -> np.ndarray:
        x = np.asarray(x_a, dtype=float)
        y = np.asarray(y_a, dtype=float)
        return ES_V0_EV_A * (
            1.0 + ES_MOD * np.sin(2.0 * math.pi * x / ES_PERIOD_A + self.bg_phase_x)
            * np.cos(2.0 * math.pi * y / ES_PERIOD_A + self.bg_phase_y)
        )

    def _es_unshifted(self, x_a, y_a, z_a) -> np.ndarray:
        return -self.v_es_ev_a(x_a, y_a) / (np.asarray(z_a, dtype=float) + ES_DELTA_A)

    def potentials_ev(self, x_a, y_a, z_a, z_far_a: float | None = None):
        """Return (u_total_ev, u_apex_ev, u_bulk_ev)."""
        _u, u_apex, u_vdw = SyntheticTruth.potentials_ev(self, x_a, y_a, z_a, z_far_a=z_far_a)
        u_es = self._es_unshifted(x_a, y_a, z_a)
        if z_far_a is not None:
            u_es = u_es - self._es_unshifted(x_a, y_a, float(z_far_a))
        u_bulk = u_vdw + u_es
        return u_apex + u_bulk, u_apex, u_bulk

    def force_ev_per_a(self, x_a, y_a, z_a) -> np.ndarray:
        """Analytic F = -dU/dz in eV/A (Morse + p = 2 vdW + electrostatic)."""
        f_es = -self.v_es_ev_a(x_a, y_a) / (np.asarray(z_a, dtype=float) + ES_DELTA_A) ** 2
        return SyntheticTruth.force_ev_per_a(self, x_a, y_a, z_a) + f_es


def stress_truth(base: SyntheticTruth, condition: str) -> SyntheticTruth:
    """Map an unmodified ``SyntheticTruth`` (bulk_p = 1) to the frozen stress truth."""
    if type(base) is not SyntheticTruth:
        raise GuardViolation("stress_truth needs an unmodified SyntheticTruth")
    if condition not in STRESS_CONDITIONS:
        raise GuardViolation("unsupported stress condition")
    if base.bulk_p != 1 or not (base.bulk_c0 > 0.0):
        raise GuardViolation("stress base truth must be the primary bulk_p = 1 truth")
    fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(SyntheticTruth)}
    if condition == "short_range_non_morse":
        return ShortRangeNonMorseTruth(**fields)
    if condition == "bulk_form_mismatch":
        fields.update(
            bulk_p=2,
            bulk_c0=P2_C0,
            bulk_cx=P2_C0 * (base.bulk_cx / base.bulk_c0),
            bulk_cy=P2_C0 * (base.bulk_cy / base.bulk_c0),
            bulk_delta_a=P2_DELTA_A,
        )
        return BulkFormMismatchTruth(**fields)
    return base  # drift_lag: the truth is unchanged


# ---------------------------------------------------------------------------
# Twin construction (gated evaluator only)
# ---------------------------------------------------------------------------

def _check_pins(base_condition: str) -> dict:
    conds = getattr(_p2, "CONDITIONS", None)
    if not isinstance(conds, dict) or base_condition not in conds:
        raise GuardViolation("frozen condition pin missing")
    cond = conds[base_condition]
    exp = _EXPECTED_CONDITIONS[base_condition]
    try:
        ok = (
            float(cond["noise_scale"]) == exp["noise_scale"]
            and float(cond["tau_z_s"]) == exp["tau_z_s"]
            and tuple(float(v) for v in cond["drift"]) == exp["drift"]
        )
    except (KeyError, TypeError, ValueError):
        ok = False
    if not ok:
        raise GuardViolation("frozen condition pin mismatch")
    if getattr(_p2, "NOISE_CSV_SHA256", None) != _EXPECTED_NOISE_CSV_SHA256:
        raise GuardViolation("noise CSV pin missing or changed")
    return exp


def _require_isolated_interpreter() -> None:
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        raise GuardViolation("stress twin may only be built under python -I -B")


def stress_twin(
    truth_seed: int,
    noise_seed: int,
    condition: str,
    noise_csv: Path,
) -> tuple[SyntheticAFMTwin, SyntheticTruth]:
    """Build one stress twin with explicit truth and noise streams. Returns ``(twin, truth)``.

    Fails closed (``GuardViolation``) on an unsupported condition, non-integer streams, missing or
    changed pins, a missing or wrong noise CSV, a non-empirical noise source, or an interpreter not
    started with ``-I -B``. There is no silent noise fallback and the default noise seed is never used.
    """
    if condition not in STRESS_CONDITIONS:
        raise GuardViolation("unsupported stress condition")
    for s in (truth_seed, noise_seed):
        if isinstance(s, bool) or not isinstance(s, int):
            raise GuardViolation("stream seeds must be explicit integers")
    base_condition = STRESS_BASE_CONDITION[condition]
    cond = _check_pins(base_condition)
    _require_isolated_interpreter()
    csv_path = _p2.verify_noise_csv(noise_csv)
    truth = stress_truth(make_synthetic_truth(int(truth_seed), bulk_p=1), condition)
    twin = SyntheticAFMTwin(
        truth,
        params=ProbeDynamicsParams(tau_z_s=float(cond["tau_z_s"])),
        noise_scale=float(cond["noise_scale"]),
        noise_seed=int(noise_seed),
        noise_csv_path=csv_path,
        drift_velocity_a_per_s=tuple(cond["drift"]),
    )
    if twin._noise_seed != int(noise_seed):
        raise GuardViolation("explicit noise stream not applied")
    _p2.require_empirical_noise(twin)
    return twin, truth
