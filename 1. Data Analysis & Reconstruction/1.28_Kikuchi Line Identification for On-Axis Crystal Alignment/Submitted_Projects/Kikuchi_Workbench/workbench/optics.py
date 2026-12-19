"""Electron wavelength, rotations, the stage model and the flat detector.

Taken from src/kikuchi_align/electron.py, src/kikuchi_align/nanocartographer.py (the port of the
workbook) and src/simulator/detector.py of the project. Lengths in angstrom, voltages in volts,
angles in degrees unless a name says otherwise.

Lab frame, right-handed: z points along the beam towards the camera. Pixels are (column, row) with
the row axis pointing down and pixel centres at integers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PLANCK, MASS, CHARGE, LIGHT = 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19, 299792458.0
CALIBRATION = 0.39559  # 1/nm per px, stored in the FluCam EMI files
VOLTAGE_V = 300e3  # assumed: read from the HAADF files of the same session


def wavelength(voltage: float) -> float:
    """Relativistic electron wavelength in angstrom for an accelerating voltage in V."""
    energy = CHARGE * voltage
    momentum = np.sqrt(2 * MASS * energy * (1 + energy / (2 * MASS * LIGHT**2)))
    return float(PLANCK / momentum * 1e10)


def mass_ratio(voltage: float) -> float:
    """Relativistic mass ratio m / m0."""
    return 1 + CHARGE * voltage / (MASS * LIGHT**2)


def bragg_angle(d_spacing: float, voltage: float) -> float:
    """Bragg angle theta_B in degrees; a Kikuchi band is 2 theta_B wide."""
    return float(np.degrees(np.arcsin(wavelength(voltage) / (2 * d_spacing))))


DEG_PER_PX = float(np.degrees(CALIBRATION * 0.1 * wavelength(VOLTAGE_V)))


def rot_x(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def stage_matrix(alpha: float, beta: float) -> np.ndarray:
    """Rotation applied to the specimen by the stage: Rx(-alpha) Ry(-beta).

    beta acts first and alpha last, i.e. the beta axis is carried by the alpha tilt (workbook).
    """
    return rot_x(-alpha) @ rot_y(-beta)


def tilts_from_vectors(vectors: np.ndarray) -> np.ndarray:
    """Stage tilts (alpha, beta) in degrees that bring each specimen vector onto the beam."""
    x, y, z = np.moveaxis(np.asarray(vectors, float), -1, 0)
    return np.stack([np.degrees(np.arctan2(-y, np.hypot(x, z))), np.degrees(np.arctan2(x, z))], axis=-1)


@dataclass(frozen=True)
class Geometry:
    """Flat detector perpendicular to the beam, with a small image distortion.

    scale multiplies the EMI calibration (1 = EMI value). e1 stretches rows relative to columns,
    e2 shears symmetrically; both act last, in the image.
    """

    rotation: float = 0.0  # degrees, anticlockwise in the displayed image
    scale: float = 1.0
    e1: float = 0.0
    e2: float = 0.0
    voltage: float = VOLTAGE_V

    @property
    def pixels_per_radian(self) -> float:
        return 1 / (wavelength(self.voltage) * 0.1 * CALIBRATION * self.scale)

    @property
    def matrix(self) -> np.ndarray:
        """2x2 matrix from tangent space (x/z, y/z) to (column, row) offsets in pixels."""
        c, s = np.cos(np.radians(self.rotation)), np.sin(np.radians(self.rotation))
        distortion = np.array([[1 - self.e1 / 2, self.e2 / 2], [self.e2 / 2, 1 + self.e1 / 2]])
        return self.pixels_per_radian * distortion @ np.diag([1.0, -1.0]) @ np.array([[c, -s], [s, c]])

    def project(self, directions, centre) -> np.ndarray:
        """Directions (..., 3) to pixels (..., 2); NaN where a direction does not face the camera."""
        v = np.asarray(directions, float)
        z = np.where(v[..., 2:] > 1e-9, v[..., 2:], np.nan)
        return v[..., :2] / z @ self.matrix.T + np.asarray(centre, float)

    def directions(self, pixels, centre) -> np.ndarray:
        """Unit lab directions of pixels (column, row); inverse of project."""
        tangent = (np.asarray(pixels, float) - np.asarray(centre, float)) @ np.linalg.inv(self.matrix).T
        v = np.concatenate([tangent, np.ones_like(tangent[..., :1])], axis=-1)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rotation_onto(direction) -> np.ndarray:
    """Smallest rotation that turns the beam (0, 0, 1) onto a unit direction."""
    x, y, z = direction
    k = np.array([[0, 0, x], [0, 0, y], [-x, -y, 0]])  # cross product matrix of z cross d
    return np.eye(3) + k + k @ k / (1 + z)
