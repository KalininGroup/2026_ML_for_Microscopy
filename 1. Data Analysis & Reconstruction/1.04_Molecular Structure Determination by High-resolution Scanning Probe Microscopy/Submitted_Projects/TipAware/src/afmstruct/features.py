"""Physical descriptors extracted from the Δf(x, y, z) stack, without a simulator.

Map of the Δf(z) minimum per pixel: as the tip approaches, Δf drops (attraction) and then rises (Pauli repulsion).
The height z* of the minimum is larger where the atom below is higher (Schuler et al. 2013,
doi:10.1103/PhysRevLett.111.106103; van der Heijden et al. 2016, doi:10.1021/acsnano.6b03644).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


@dataclass
class ZminMap:
    z_star_A: np.ndarray      # (ny, nx) altura del mínimo de Δf(z); NaN donde no es válido
    df_min_Hz: np.ndarray     # (ny, nx) valor de Δf en el mínimo
    valid: np.ndarray         # (ny, nx) el mínimo cae dentro del intervalo medido (no en un extremo)
    sigma_z_A: np.ndarray     # (ny, nx) incertidumbre de z* por propagación Monte Carlo del ruido; NaN si no válido


def _parabola_vertex(z: np.ndarray, f: np.ndarray, k: np.ndarray):
    """Vértice de la parábola por los puntos k-1, k, k+1 a lo largo del eje 0 (z no uniforme)."""
    idx = lambda i: np.take_along_axis(f, i[None], 0)[0]  # noqa: E731
    z0, z1, z2 = z[k - 1], z[k], z[k + 1]
    f0, f1, f2 = idx(k - 1), idx(k), idx(k + 1)
    d01, d12 = (f1 - f0) / (z1 - z0), (f2 - f1) / (z2 - z1)
    a = (d12 - d01) / (z2 - z0)                      # curvatura
    with np.errstate(divide="ignore", invalid="ignore"):
        zv = 0.5 * (z0 + z1) - d01 / (2 * a)
        fv = f1 + a * (zv - z1) ** 2 + (d01 + a * (z1 - z0)) * (zv - z1)
    bad = ~(a > 0) | (zv < z0) | (zv > z2)
    return np.where(bad, z1, zv), np.where(bad, f1, fv)


def zmin_map(df: np.ndarray, z_A: np.ndarray, noise_Hz: np.ndarray | float = 0.0, smooth_px: float = 1.5,
             n_mc: int = 40, seed: int = 42) -> ZminMap:
    """Mapa z*(x, y) del mínimo de Δf(z).

    df: (nz, ny, nx) con z creciente. Un píxel es válido si el mínimo discreto no está en el primer ni en el
    último corte: fuera de ese caso la pila no cruza el mínimo y z* no está determinado.
    La incertidumbre se estima repitiendo el cálculo con ruido gaussiano de desviación `noise_Hz` por corte
    (el suavizado lateral se aplica también a las réplicas, así que la correlación que introduce queda incluida).
    """
    z = np.asarray(z_A, float)
    nz = len(z)
    sm = lambda a: ndi.gaussian_filter(a, (0, smooth_px, smooth_px)) if smooth_px > 0 else a  # noqa: E731

    def once(stack):
        k = np.argmin(stack, axis=0)
        valid = (k > 0) & (k < nz - 1)
        zs, fs = _parabola_vertex(z, stack, np.clip(k, 1, nz - 2))
        return zs, fs, valid

    zs, fs, valid = once(sm(df))
    sigma = np.full(zs.shape, np.nan)
    noise = np.broadcast_to(np.asarray(noise_Hz, float), (nz,))
    if n_mc > 0 and np.any(noise > 0):
        rng = np.random.default_rng(seed)
        reps = np.stack([once(sm(df + rng.normal(0, 1, df.shape) * noise[:, None, None]))[0] for _ in range(n_mc)])
        sigma = reps.std(axis=0)
    nan = lambda a: np.where(valid, a, np.nan)  # noqa: E731
    return ZminMap(z_star_A=nan(zs), df_min_Hz=nan(fs), valid=valid, sigma_z_A=nan(sigma))
