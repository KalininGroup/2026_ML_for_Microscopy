"""Observed graph of the core: ring centres and adjacency, from the Δf stack.

An aromatic ring appears, after a Laplacian-of-Gaussian filter, as a dark hollow surrounded by a bright ridge (the
bond lines). A hollow is accepted as a ring if (a) over most of a circle of hexagon radius the filter is positive and
above a fixed level (there is a ridge, not just "less dark") and (b) it persists over several height slices. The
attractive halo at the edge of the molecule also gives hollows, but open ones: the closure criterion rejects them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial.distance import cdist
from skimage.feature import peak_local_max


def log_filter(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """−∇²(G∗img): positivo sobre crestas brillantes, negativo en huecos."""
    return -ndi.gaussian_laplace(img, sigma_px)


def molecule_mask(img: np.ndarray, border_px: int = 12, k: float = 3.0) -> np.ndarray:
    """Píxeles que se apartan del sustrato más de k desviaciones robustas, rellenos y suavizados."""
    edge = np.concatenate([img[:border_px].ravel(), img[-border_px:].ravel(), img[:, :border_px].ravel(),
                           img[:, -border_px:].ravel()])
    med = np.median(edge); mad = 1.4826 * np.median(np.abs(edge - med))
    m = ndi.binary_opening(np.abs(ndi.gaussian_filter(img, 2) - med) > k * mad, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    big = 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))
    return ndi.binary_fill_holes(lab == big)


def molecule_mask_stack(df: np.ndarray, border_px: int = 12, k: float = 4.0, min_slices: int = 2) -> np.ndarray:
    """Máscara de la molécula a partir de toda la pila.

    Un solo corte no basta: entre el halo atractivo y el centro repulsivo Δf cruza el nivel del sustrato y la
    molécula queda partida. Aquí un píxel es de la molécula si se aparta del sustrato (k desviaciones robustas,
    imagen suavizada) en al menos `min_slices` cortes. Se conserva la componente mayor, rellena.
    """
    hits = np.zeros(df.shape[1:], int)
    for img in df:
        edge = np.concatenate([img[:border_px].ravel(), img[-border_px:].ravel(), img[:, :border_px].ravel(),
                               img[:, -border_px:].ravel()])
        sm = ndi.gaussian_filter(img, 2)
        e_sm = np.concatenate([sm[:border_px].ravel(), sm[-border_px:].ravel(), sm[:, :border_px].ravel(),
                               sm[:, -border_px:].ravel()])     # los cuatro bordes de la imagen suavizada
        med = np.median(e_sm); mad = 1.4826 * np.median(np.abs(e_sm - med))
        hits += np.abs(sm - med) > k * max(mad, 1e-9)
    m = ndi.binary_opening(hits >= min_slices, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    return ndi.binary_fill_holes(lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))))


def _closure(f: np.ndarray, yx, radius_px: float, level: float, n: int = 48) -> float:
    """Fracción del círculo de radio dado, centrado en yx, donde el filtro supera `level`."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    vals = ndi.map_coordinates(f, [yx[0] + radius_px * np.sin(t), yx[1] + radius_px * np.cos(t)], order=1,
                               mode="nearest")
    return float((vals > level).mean())


def ring_centres(df: np.ndarray, z_A: np.ndarray, dx_A: float, p: dict) -> pd.DataFrame:
    """Centros de anillo persistentes. `p` = bloque `anillos` de configs/pilas.yaml.

    Devuelve una fila por anillo: posición media (px y Å), dispersión entre cortes, nº de cortes y cierre medio.
    """
    use = np.where(z_A - z_A.min() <= p["z_rel_max_A"])[0]
    r_px = p["radio_anillo_A"] / dx_A
    det = []
    for k in use:
        f = log_filter(df[k], p["log_sigma_A"] / dx_A)
        mol = ndi.binary_erosion(molecule_mask(df[k]), iterations=int(0.5 * r_px))
        if not mol.any():
            continue
        pk = peak_local_max(-f, min_distance=max(1, int(p["dist_min_A"] / dx_A)), labels=mol.astype(int))
        sd = f[mol].std()
        for y, x in pk:
            c = _closure(f, (y, x), r_px, p["contraste_min_rel"] * sd)   # cresta de verdad: nivel absoluto positivo
            if c >= p["cierre_min"]:
                det.append((k, y, x, c))
    cols = ["anillo", "y_px", "x_px", "y_A", "x_A", "disp_A", "n_cortes", "cierre"]
    if not det:
        return pd.DataFrame(columns=cols)
    det = np.array(det, float)
    # Agrupación entre cortes: cada detección se une al grupo cuyo centro medio esté a menos de radio_agrupar
    groups: list[list[int]] = []
    for i in np.argsort(-det[:, 3]):
        for g in groups:
            if np.hypot(*(det[g, 1:3].mean(0) - det[i, 1:3])) * dx_A < p["radio_agrupar_A"]:
                if det[i, 0] not in det[g, 0]:
                    g.append(i)
                break
        else:
            groups.append([i])
    rows = []
    for g in groups:
        if len(g) >= p["persistencia_min"]:
            yx = det[g, 1:3]
            rows.append({"y_px": yx[:, 0].mean(), "x_px": yx[:, 1].mean(), "y_A": yx[:, 0].mean() * dx_A,
                         "x_A": yx[:, 1].mean() * dx_A, "disp_A": float(np.hypot(*yx.std(0)) * dx_A),
                         "n_cortes": len(g), "cierre": det[g, 3].mean()})
    out = pd.DataFrame(rows, columns=cols[1:]).sort_values(["y_px", "x_px"]).reset_index(drop=True)
    out.insert(0, "anillo", np.arange(1, len(out) + 1))
    return out


def ring_adjacency(rings: pd.DataFrame, fusion_A=(2.0, 3.0)) -> pd.DataFrame:
    """Pares de anillos cuyos centros distan lo que dos anillos fusionados (comparten un enlace)."""
    if len(rings) < 2:
        return pd.DataFrame(columns=["anillo_a", "anillo_b", "dist_A"])
    xy = rings[["y_A", "x_A"]].to_numpy()
    d = cdist(xy, xy)
    i, j = np.where(np.triu((d >= fusion_A[0]) & (d <= fusion_A[1]), 1))
    return pd.DataFrame({"anillo_a": rings.anillo.to_numpy()[i], "anillo_b": rings.anillo.to_numpy()[j], "dist_A": d[i, j]})
