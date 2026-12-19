from typing import NamedTuple

import numpy as np
import thf

from cascade_sol.config import MaterialConfig
from cascade_sol.data.sources import load_model_parameters

C_ORBITALS = 4
LEVELS = 2

_ONE = np.eye(2)
_SIGMA_X = np.array([[0, 1], [1, 0]])
_SIGMA_Y = np.array([[0, -1j], [1j, 0]])
_SIGMA_Z = np.diag([1, -1])
_UPPER_AND_LOWER_LEVEL = np.array([[1, 1], [-1j, 1j]]) / np.sqrt(2)

_GRAPHENE_MOMENTUM_PER_ANGSTROM = 1.703
_POISSON_RATIO = 0.16
_STRAIN_F_LEVELS_MEV = 4380.0
_STRAIN_C12_MEV = -8750.0
_STRAIN_C12_C34_MEV = 2050.0
_STRAIN_C34_MEV = -4580.0
_STRAIN_C12_F_MEV = -3352.0
_STRAIN_C34_F_MEV = -3362.0
_RELAXATION_C12_MEV = 14.4
_RELAXATION_C34_MEV = 4.5
_RELAXATION_C12_VELOCITY = -400.0
_RELAXATION_C12_C34_VELOCITY = 200.0


class HeavyFermions(NamedTuple):
    hamiltonians_mev: np.ndarray
    momentum_weights: np.ndarray
    f_levels_mev: np.ndarray
    f_f_repulsion_mev: float
    f_c_repulsion_mev: float
    c_c_repulsion_mev: float


def heavy_fermions(material: MaterialConfig, momentum_rings: int) -> HeavyFermions:
    parameters = load_model_parameters(material.theta, material.eps, material.w0w1)
    moire_momentum = _moire_momentum(material.theta)
    momenta, weights = thf.sample_BZ_direct(momentum_rings)
    momenta = momenta * moire_momentum / _moire_momentum(thf.THETA)
    moire_length = 4 * np.pi / (3 * moire_momentum)
    f_orbital_size = parameters["LAM_AM"] * moire_length
    f_orbital_spread = np.exp(-0.5 * f_orbital_size**2 * np.sum(momenta**2, axis=1))

    hamiltonians_mev = _unstrained(parameters, momenta, f_orbital_spread)
    hamiltonians_mev += _strain(material.strain_percent / 100, f_orbital_spread)
    if material.is_relaxed:
        hamiltonians_mev += _relaxation(momenta)
    to_levels = np.eye(C_ORBITALS + LEVELS, dtype=complex)
    to_levels[C_ORBITALS:, C_ORBITALS:] = _UPPER_AND_LOWER_LEVEL
    hamiltonians_mev = to_levels.conj().T @ hamiltonians_mev @ to_levels
    f_levels_mev = np.diagonal(hamiltonians_mev[0])[C_ORBITALS:].real
    return HeavyFermions(
        hamiltonians_mev=hamiltonians_mev,
        momentum_weights=weights / weights.sum(),
        f_levels_mev=f_levels_mev,
        f_f_repulsion_mev=parameters["U"],
        f_c_repulsion_mev=parameters["WAV"],
        c_c_repulsion_mev=parameters["V"],
    )


def _moire_momentum(theta: float) -> float:
    return 2 * _GRAPHENE_MOMENTUM_PER_ANGSTROM * np.sin(np.deg2rad(theta) / 2)


def _unstrained(
    parameters: dict[str, float], momenta: np.ndarray, f_orbital_spread: np.ndarray
) -> np.ndarray:
    kx, ky = momenta.T[:, :, None, None]
    spread = f_orbital_spread[:, None, None]
    nothing = np.zeros((len(momenta), 2, 2))
    momentum = kx * _SIGMA_X + ky * _SIGMA_Y
    return _hermitian(
        c12=nothing,
        c12_c34=parameters["VSTAR"] * (kx * _ONE + 1j * ky * _SIGMA_Z),
        c12_f=spread * (parameters["GAMMA"] * _ONE + parameters["VSTARP"] * momentum),
        c34=nothing + parameters["M"] * _SIGMA_X,
        c34_f=nothing,
        f=nothing,
    )


def _strain(strain: float, f_orbital_spread: np.ndarray) -> np.ndarray:
    isotropic = -(1 - _POISSON_RATIO) * strain / 2
    anisotropic = -(1 + _POISSON_RATIO) * strain / 2
    spread = f_orbital_spread[:, None, None]
    everywhere = np.ones_like(spread)
    return _hermitian(
        c12=everywhere * _STRAIN_C12_MEV * anisotropic * _SIGMA_Y,
        c12_c34=-everywhere * _STRAIN_C12_C34_MEV * anisotropic * _SIGMA_Y,
        c12_f=spread * 1j * _STRAIN_C12_F_MEV * isotropic * _SIGMA_Z,
        c34=everywhere * _STRAIN_C34_MEV * isotropic * _SIGMA_Y,
        c34_f=-spread * 1j * _STRAIN_C34_F_MEV * anisotropic * _SIGMA_Z,
        f=everywhere * _STRAIN_F_LEVELS_MEV * anisotropic * _SIGMA_Y,
    )


def _relaxation(momenta: np.ndarray) -> np.ndarray:
    kx, ky = momenta.T[:, :, None, None]
    nothing = np.zeros((len(momenta), 2, 2))
    momentum = kx * _SIGMA_X + ky * _SIGMA_Y
    return _hermitian(
        c12=_RELAXATION_C12_MEV * _ONE + _RELAXATION_C12_VELOCITY * momentum,
        c12_c34=_RELAXATION_C12_C34_VELOCITY * (kx * _SIGMA_X - ky * _SIGMA_Y),
        c12_f=nothing,
        c34=nothing + _RELAXATION_C34_MEV * _ONE,
        c34_f=nothing,
        f=nothing,
    )


def _hermitian(
    *,
    c12: np.ndarray,
    c12_c34: np.ndarray,
    c12_f: np.ndarray,
    c34: np.ndarray,
    c34_f: np.ndarray,
    f: np.ndarray,
) -> np.ndarray:
    return np.block(
        [
            [c12, c12_c34, c12_f],
            [_adjoint(c12_c34), c34, c34_f],
            [_adjoint(c12_f), _adjoint(c34_f), f],
        ]
    )


def _adjoint(matrices: np.ndarray) -> np.ndarray:
    return matrices.conj().swapaxes(1, 2)
