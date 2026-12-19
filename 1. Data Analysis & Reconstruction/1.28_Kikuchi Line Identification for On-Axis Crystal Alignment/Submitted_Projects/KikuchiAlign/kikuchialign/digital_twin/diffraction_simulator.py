"""Kikuchi patterns by GEOMETRY, with kinematic intensity weights. This is not a dynamical CBED calculation.

Right: band positions, directions and widths, for any crystal, orientation, voltage, camera and projection law.
Not modelled: rocking-curve fine structure, HOLZ lines, disk contrast, thickness, true band profiles and intensities.
Dynamical patterns (abTEM, py4DSTEM Bloch waves) can be fed to the same analysis as plain images, see `microscope_model`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kikuchialign.optics.detector_projection import Camera

from .crystal_model import Crystal, band_half_width


@dataclass
class PatternSettings:
    shape: tuple = (512, 512)
    beam_xy: tuple = (255.5, 255.5)
    convergence_rad: float = 0.0125
    dose: float = 900.0                  # counts of the diffuse background close to the beam
    band_contrast: float = 0.16
    excess_deficient: float = 0.0        # 0 symmetric bands; > 0 brighter edge on the side away from the beam
    inv_d_max: float = 10.0
    noise: bool = True
    flucam: bool = False                 # brightness against distance as measured on 23.30.01 FluCam


def simulate(crystal: Crystal, n_crystal_to_lab: np.ndarray, cam: Camera, s: PatternSettings, rng=None) -> np.ndarray:
    """n_crystal_to_lab = R(alpha, beta) @ U."""
    rng = rng or np.random.default_rng(0)
    h, w = s.shape
    y, x = np.mgrid[:h, :w].astype(float)
    n = cam.vector(np.stack([x - s.beam_xy[0], -(y - s.beam_xy[1])], -1))      # direction of every pixel
    th = np.arccos(np.clip(n[..., 2], -1, 1))
    total = np.zeros((h, w))
    soft = 0.8 * cam.wavelength * cam.per_px
    for r in crystal.band_planes(s.inv_d_max):
        N = n_crystal_to_lab @ r.normal
        a = np.arcsin(np.clip(n @ N, -1, 1))                                    # signed angle from the lattice plane
        b = band_half_width(r.inv_d, cam.wavelength)
        if np.abs(a).min() > 2 * b:
            continue
        band = 1 / (1 + np.exp(np.clip((np.abs(a) - b) / soft, -50, 50)))
        if s.excess_deficient:
            side = -np.sign(N[2]) or 1.0                                        # the beam is on this side of the plane
            edge = np.exp(-0.5 * ((a * side - b) / (2 * soft)) ** 2) - np.exp(-0.5 * ((a * side + b) / (2 * soft)) ** 2)
            band = band + s.excess_deficient * edge * min(1.0, abs(np.arcsin(N[2])) / b)
        total += r.F * band
    total /= max(np.percentile(total, 99), 1e-9) / 3.0
    back = s.dose * np.exp(-th / 0.047) + 0.07 * s.dose * np.exp(-th / 0.125)
    disk = 13 * s.dose / (1 + np.exp(np.clip((th - s.convergence_rad) / (0.7 * soft / 0.8), -50, 50)))
    if s.flucam:
        r = np.hypot(x - s.beam_xy[0], y - s.beam_xy[1])
        back = s.dose * np.minimum(6.1 * np.exp(-r / 13.0) + 0.33 * np.exp(-r / 30.0), 0.7)
        disk = 3.7 * s.dose / (1 + np.exp(np.clip((th - s.convergence_rad) / (0.7 * soft / 0.8), -50, 50)))
    img = np.clip(back * (1 + s.band_contrast * total) + disk, 0, None)
    return rng.poisson(img).astype(np.int32) if s.noise else img
