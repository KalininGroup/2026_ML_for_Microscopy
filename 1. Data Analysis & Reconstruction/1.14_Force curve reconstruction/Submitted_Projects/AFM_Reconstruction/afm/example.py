"""An invented two-phase surface. No measured curves or fitted parameters."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit


def surface(side=128, n=150, seed=7):
    """Return nominal probe travel in nm, then one simulated cycle per pixel in nN."""
    rng = np.random.default_rng(seed)
    field = gaussian_filter(rng.normal(size=(side, side)), side / 18, mode="wrap")
    phase = expit(6 * (field.ravel() / field.std() - 0.32))

    def noise(scale):
        return rng.normal(0, scale, len(phase))

    theta = np.arange(n) * 2 * np.pi / n
    z = 32 * (1 + np.cos(theta))

    def pulse(center, width):
        return np.exp(-0.5 * ((z - center[:, None]) / width) ** 2)

    # Broad compliant domains, scattered anomalous sites and line-to-line drift.
    rare = rng.random(len(phase)) < 0.045
    shift = noise(1.1) + 1.2 * phase + rare * noise(3)
    width = np.clip(3.1 + noise(0.4) - 1.5 * rare, 0.85, 5)
    stiffness = np.clip(1 + noise(0.075) - 0.15 * phase, 0.55, 1.45)
    load = np.clip((17 + shift) / stiffness, 6, 36)
    contact = (5 + noise(0.25))[:, None] * np.maximum(1 - z / (load[:, None]), 0) ** 1.5
    pull = (1.1 + 2.6 * phase + noise(0.12))[:, None] * pulse(
        24 + shift + noise(1.1), width[:, None]
    )
    approach = 0.55 * pulse(19 + shift, 2.25)
    force = contact - np.where(theta < np.pi, approach, pull)
    # Some simulated domains have a second, short withdrawal event.
    second = rng.random(len(phase)) < (0.06 + 0.12 * phase)
    location = rng.uniform(30, 47, len(phase))
    depth = rng.uniform(0.45, 3.3, len(phase))
    force -= (second * depth)[:, None] * (theta > np.pi) * pulse(location, 1.6)
    # A variable damped oscillation after release, plus a slowly varying baseline.
    delay = theta - (4.45 + noise(0.07))[:, None]
    ringing = (
        (0.24 + noise(0.06))[:, None]
        * np.sin(13 * delay)
        * np.exp(-1.6 * np.maximum(delay, 0))
    )
    force += np.where(delay > 0, ringing, 0)
    force += rng.normal(0, 0.06, side).repeat(side)[:, None]
    force += (0.034 + 0.025 * phase[:, None]) * rng.normal(size=force.shape)
    return z, force.astype("f")


def settings(h, n, z):
    """Fictitious probe settings for the cross-frequency example."""
    return {
        "h": h,
        "hz": h * 1000,
        "n": n,
        "z": z,
        "k": 0.8,
        "setpoint": 5.0,
        "f0": 220.0,
        "Q": 40.0,
    }
