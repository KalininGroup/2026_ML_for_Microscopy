"""A one-mode AFM scanner. Units are nm, nN, N/m, GPa, Hz and microseconds."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import atan2, cos, degrees, exp, isfinite, pi, sin, sqrt
from typing import Literal, NamedTuple


@dataclass(frozen=True)
class Site:
    height_nm: float
    modulus_gpa: float  # Reduced modulus E*, including tip compliance
    adhesion_nn: float = 0.0


@dataclass(frozen=True)
class Probe:
    stiffness: float = 1.0
    radius_nm: float = 30.0
    frequency_hz: float = 80_000.0
    quality: float = 3.0


@dataclass(frozen=True)
class PID:
    # Incremental form. Gains refer to one update per oscillation period.
    kp: float = 0.18
    ki: float = 0.55
    kd: float = 0.02
    z_tau_us: float = 3.0


@dataclass(frozen=True)
class Scan:
    mode: Literal["contact", "tapping"] = "contact"
    load_nn: float = 1.0
    free_nm: float = 4.0
    amplitude_ratio: float = 0.8
    cycles_per_pixel: int = 24
    steps_per_cycle: int = 96
    settle_cycles: int = 180


class Reading(NamedTuple):
    z_nm: float
    deflection_nm: float
    mean_force_nn: float
    peak_force_nn: float
    amplitude_nm: float
    phase_lag_deg: float
    error: float


def interaction(gap_nm: float, site: Site, radius_nm: float) -> float:
    """Hertz repulsion plus an optional short-range attractive tail."""
    if gap_nm < 0:
        return (4 / 3) * site.modulus_gpa * sqrt(
            radius_nm * -gap_nm
        ) * -gap_nm - site.adhesion_nn
    return -site.adhesion_nn / (1 + gap_nm / 0.3) ** 2


def scan_line(
    sites: Iterable[Site], scan: Scan = Scan(), probe: Probe = Probe(), pid: PID = PID()
) -> list[Reading]:
    """Scan in input order. Each reading covers the final cycle at that pixel.

    The tip deflects upwards by u. Increasing z retracts the sample. Only
    deflection (contact) or its first harmonic (tapping) feeds the controller.
    """
    tapping = scan.mode == "tapping"
    if scan.mode not in ("contact", "tapping"):
        raise ValueError("Choose contact or tapping")
    for size in (scan.steps_per_cycle, scan.cycles_per_pixel, scan.settle_cycles):
        if not isinstance(size, int) or size < 1:
            raise ValueError("Use positive integer integration and dwell counts")
    k = probe.stiffness
    for value in (
        k,
        probe.quality,
        probe.radius_nm,
        probe.frequency_hz,
        pid.z_tau_us,
        scan.free_nm,
        scan.load_nn,
    ):
        if not isfinite(value) or value <= 0:
            raise ValueError(
                "Probe constants, load, amplitude and time constant must be positive"
            )
    if not 0 < scan.amplitude_ratio < 1:
        raise ValueError("Amplitude fraction must lie between zero and one")

    # Time is scaled by omega_0. z follows a held command exponentially.
    n = scan.steps_per_cycle
    dt = 2 * pi / n
    decay = exp(-0.5e6 / (probe.frequency_hz * pid.z_tau_us * n))
    phases = [
        (cos(j * dt), cos((j + 0.5) * dt), cos((j + 1) * dt), sin(j * dt))
        for j in range(n)
    ]
    inv_q = 1 / probe.quality
    drive = scan.free_nm * inv_q if tapping else 0.0
    z = command = scan.free_nm if tapping else -scan.load_nn / k
    u = 0.0
    v = scan.free_nm if tapping else 0.0
    prev = prev2 = 0.0
    result = []
    for i, site in enumerate(sites):
        if (
            not all(map(isfinite, (site.height_nm, site.modulus_gpa, site.adhesion_nn)))
            or site.modulus_gpa <= 0
            or site.adhesion_nn < 0
        ):
            raise ValueError(
                "Each site needs finite height, positive modulus and nonnegative adhesion"
            )

        def force(z0, u0, site=site):
            return interaction(z0 + u0 - site.height_nm, site, probe.radius_nm)

        for _ in range(scan.cycles_per_pixel + (scan.settle_cycles if i == 0 else 0)):
            dc = fc = fs = fsum = 0.0
            peak = -float("inf")
            for c0, cm, c1, s0 in phases:
                f = force(z, u)
                dc += u
                fc += u * c0
                fs += u * s0
                fsum += f
                peak = max(peak, f)

                # Classical RK4 for du/dtheta = v and dv/dtheta = a.
                zm = command + (z - command) * decay
                z1 = command + (zm - command) * decay
                a = drive * c0 + f / k - u - v * inv_q
                ub, vb = u + dt * v / 2, v + dt * a / 2
                b = drive * cm + force(zm, ub) / k - ub - vb * inv_q
                uc, vc = u + dt * vb / 2, v + dt * b / 2
                c = drive * cm + force(zm, uc) / k - uc - vc * inv_q
                ud, vd = u + dt * vc, v + dt * c
                d = drive * c1 + force(z1, ud) / k - ud - vd * inv_q
                u += dt * (v + 2 * vb + 2 * vc + vd) / 6
                v += dt * (a + 2 * b + 2 * c + d) / 6
                z = z1
            if not isfinite(u + v + z):
                raise ArithmeticError(
                    "Unstable scan. Refine the time step or check the feedback gains."
                )
            amp = 2 * sqrt(fc * fc + fs * fs) / n
            error = (
                scan.free_nm * scan.amplitude_ratio - amp
                if tapping
                else k * dc / n - scan.load_nn
            )
            command += (
                pid.kp * (error - prev)
                + pid.ki * error
                + pid.kd * (error - 2 * prev + prev2)
            )
            prev, prev2 = error, prev
        result.append(
            Reading(z, dc / n, fsum / n, peak, amp, degrees(atan2(fs, fc)), error)
        )
    return result


def unloaded_height(
    z_low: float, z_high: float, low_nn: float, high_nn: float, probe: Probe = Probe()
) -> float:
    """Extrapolate steady, nonadhesive contact scans to zero load at one pixel."""
    if not 0 < low_nn < high_nn:
        raise ValueError("Use two increasing positive loads")
    ratio = (low_nn / high_nn) ** (2 / 3)
    return (
        (z_low + low_nn / probe.stiffness)
        - ratio * (z_high + high_nn / probe.stiffness)
    ) / (1 - ratio)
