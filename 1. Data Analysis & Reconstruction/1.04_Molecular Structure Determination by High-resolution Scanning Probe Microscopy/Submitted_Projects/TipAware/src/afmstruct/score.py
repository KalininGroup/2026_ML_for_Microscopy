"""Comparison of the experimental image against the simulated one with a defined metric (nothing by eye).

Metric: zero-mean normalised cross-correlation (ZNCC) per slice, averaged over the stack. It is invariant to scale
and offset of Δf in each slice: it compares SHAPE, not values in Hz. It is used this way because the oscillation
amplitude and the absolute height are not known.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve


def zncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


@dataclass
class Registration:
    score: float                 # ZNCC media sobre los cortes
    per_slice: np.ndarray        # ZNCC de cada corte experimental
    angle_deg: float
    mirror: bool
    z0_index: int                # índice del corte simulado que corresponde al corte experimental más cercano
    shift_px: tuple              # (fila, columna) de la esquina del recorte simulado dentro del marco simulado girado
    sim_matched: np.ndarray      # (nz_exp, ny, nx) simulación registrada sobre la malla experimental


def _best_shift(exp: np.ndarray, sim: np.ndarray):
    """Desplazamiento común a todos los cortes que maximiza la suma de correlaciones (sin normalizar por ventana)."""
    acc = None
    for e, s in zip(exp, sim):
        c = fftconvolve(s - s.mean(), (e - e.mean())[::-1, ::-1], mode="valid")
        acc = c if acc is None else acc + c
    return np.unravel_index(np.argmax(acc), acc.shape)


def log_stack(df: np.ndarray, sigma_px: float) -> np.ndarray:
    """−∇²(G∗imagen) corte a corte: realza crestas de enlace y anula el fondo liso y la silueta suave."""
    return np.stack([-ndi.gaussian_laplace(s, sigma_px) for s in df])


def principal_angle(mask: np.ndarray) -> float:
    """Ángulo (grados, en el convenio de `scipy.ndimage.rotate` sobre los ejes (x, y)) del eje largo de una máscara."""
    yy, xx = np.nonzero(mask)
    c = np.cov(np.vstack([xx - xx.mean(), yy - yy.mean()]))
    w, v = np.linalg.eigh(c)
    return float(np.degrees(np.arctan2(v[1, -1], v[0, -1])))


def register(exp: np.ndarray, z_exp: np.ndarray, sim: np.ndarray, z_sim: np.ndarray, angles, mirrors=(False, True),
             pad_px: int = 40, mask: np.ndarray | None = None, z0_step: int = 1) -> Registration:
    """Busca rotación, espejo, desplazamiento lateral y desfase en z que maximizan la ZNCC media.

    `exp` y `sim` son (nz, ny, nx) con el mismo tamaño de píxel. El eje z simulado se interpola a las
    separaciones experimentales: z_sim = z0 + (z_exp - z_exp[0]); z0 recorre la malla simulada.
    La simulación se rellena con su valor de borde para que la ventana experimental quepa en cualquier giro.
    Con `mask` (ny, nx), la ZNCC de cada corte se calcula solo sobre esos píxeles (interior de la molécula); el
    desplazamiento lateral se sigue buscando con la imagen completa.
    """
    rel = z_exp - z_exp[0]
    dz = z_sim[1] - z_sim[0]
    n_z0 = int(np.floor((z_sim[-1] - z_sim[0] - rel[-1]) / dz)) + 1
    if n_z0 < 1:
        raise ValueError("la pila simulada no cubre el intervalo de alturas experimental")
    ny, nx = exp.shape[1:]
    best = None
    for mirror in mirrors:
        base = sim[:, :, ::-1] if mirror else sim
        for ang in angles:
            rot = ndi.rotate(base, ang, axes=(2, 1), reshape=True, order=1, mode="nearest")
            py, px = max(0, ny - rot.shape[1]) // 2 + pad_px, max(0, nx - rot.shape[2]) // 2 + pad_px
            rot = np.pad(rot, ((0, 0), (py, py), (px, px)), mode="edge")
            for i0 in range(0, n_z0, z0_step):
                zq = (z_sim[0] + i0 * dz + rel - z_sim[0]) / dz
                lo = np.clip(np.floor(zq).astype(int), 0, len(z_sim) - 2); w = (zq - lo)[:, None, None]
                st = (1 - w) * rot[lo] + w * rot[lo + 1]
                r, c = _best_shift(exp, st)
                crop = st[:, r:r + ny, c:c + nx]
                per = np.array([zncc(e, s) if mask is None else zncc(e[mask], s[mask]) for e, s in zip(exp, crop)])
                if best is None or per.mean() > best.score:
                    best = Registration(float(per.mean()), per, float(ang), bool(mirror), i0, (int(r), int(c)), crop)
    return best


def silhouette_angles(exp_mask: np.ndarray, sim_mask: np.ndarray, coarse_step: int = 5, window: float = 12, step: float = 3):
    """Ángulos de giro candidatos a partir de las siluetas, sin usar el contraste interno.

    Se gira la máscara simulada de 0 a 355° y se mide su máximo solape con la experimental (correlación
    cruzada). Se devuelven dos haces de ángulos: alrededor del mejor y alrededor del mejor + 180°. Así la
    orientación la fija la forma exterior, igual para todas las candidatas, y no el ajuste fino de la imagen.
    """
    e = exp_mask.astype(float)
    best, best_a = -1.0, 0.0
    for a in range(0, 360, coarse_step):
        r = ndi.rotate(sim_mask.astype(float), a, reshape=True, order=1)
        py, px = max(0, e.shape[0] - r.shape[0]) // 2 + 10, max(0, e.shape[1] - r.shape[1]) // 2 + 10
        r = np.pad(r, ((py, py), (px, px)))
        v = fftconvolve(r, e[::-1, ::-1], mode="valid").max() / np.sqrt(e.sum() * max(r.sum(), 1e-9))
        if v > best:
            best, best_a = v, float(a)
    offs = np.arange(-window, window + 1e-9, step)
    return np.concatenate([best_a + offs, best_a + 180 + offs]) % 360, best_a, best


def apply_pose(sim: np.ndarray, z_sim: np.ndarray, z_exp: np.ndarray, reg: "Registration", shape, pad_px: int = 40,
               fill: str = "nearest") -> np.ndarray:
    """Lleva una pila simulada a la malla experimental con la pose de un registro ya hecho.

    Reproduce exactamente las operaciones de `register` (espejo, giro, relleno, interpolación en z, recorte),
    de modo que otra pila simulada en el mismo marco (otra variante de la molécula, o una imagen marcadora)
    quede superpuesta igual que la que se registró. `shape` = (ny, nx) de la imagen experimental.
    """
    ny, nx = shape
    base = sim[:, :, ::-1] if reg.mirror else sim
    rot = ndi.rotate(base, reg.angle_deg, axes=(2, 1), reshape=True, order=1, mode=fill)
    py, px = max(0, ny - rot.shape[1]) // 2 + pad_px, max(0, nx - rot.shape[2]) // 2 + pad_px
    rot = np.pad(rot, ((0, 0), (py, py), (px, px)), mode="edge" if fill == "nearest" else "constant")
    dz = z_sim[1] - z_sim[0]
    zq = reg.z0_index + (z_exp - z_exp[0]) / dz
    lo = np.clip(np.floor(zq).astype(int), 0, len(z_sim) - 2); w = (zq - lo)[:, None, None]
    st = (1 - w) * rot[lo] + w * rot[lo + 1]
    r, c = reg.shift_px
    return st[:, r:r + ny, c:c + nx]
