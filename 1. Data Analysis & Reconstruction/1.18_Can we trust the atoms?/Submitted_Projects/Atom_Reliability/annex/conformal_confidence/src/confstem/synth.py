"""Escenas sinteticas PROCEDIMENTALES para pruebas de software.

No son datos cientificos del reto: solo generan imagenes con coordenadas
conocidas para tests rapidos y sin descargas. Nunca se usan para reportar
resultados.
"""

import csv
from pathlib import Path

import numpy as np


def lattice_scene(
    size=128,
    spacing=8,
    noise=0.05,
    seed=0,
    jitter=1.5,
    amplitude=1.0,
    blur=1.2,
):
    """Picos gaussianos en una red cuadrada con ruido gaussiano aditivo.

    Devuelve (image, xy) con xy en (columna, fila).
    """
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    h = w = size
    margin = 6
    xs = np.arange(margin, w - margin, spacing, dtype=float)
    ys = np.arange(margin, h - margin, spacing, dtype=float)
    grid_x, grid_y = np.meshgrid(xs, ys)
    xy = np.column_stack(
        [
            grid_x.ravel() + rng.normal(0, jitter, grid_x.size),
            grid_y.ravel() + rng.normal(0, jitter, grid_y.size),
        ]
    )
    image = np.zeros((h, w), dtype=float)
    yy, xx = np.mgrid[0:h, 0:w]
    for x, y in xy:
        image += amplitude * np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / (2 * blur**2)))
    image = gaussian_filter(image, 0.5)
    image += rng.normal(0, noise, image.shape)
    return image, xy


def write_dataset(
    out,
    n_groups=30,
    variants=4,
    noise_start=0.03,
    noise_growth=1.9,
    size=128,
    seed=0,
):
    """Escribe un dataset en el formato preparado del starter (manifest+npz).

    El ruido crece por variante para forzar imagenes fallidas (F1 bajo) y
    que el modelo de confianza tenga algo que aprender.
    """
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for g in range(n_groups):
        group = f"synth-{g:04d}"
        scene_seed = seed * 1000 + g
        base_image, xy = lattice_scene(size=size, noise=noise_start, seed=scene_seed)
        for v in range(variants):
            noise = noise_start * (noise_growth**v)
            image, _ = lattice_scene(size=size, noise=noise, seed=scene_seed + 7919 * v)
            # Las coordenadas de referencia no dependen del ruido.
            image_id = f"{group}-noise-{v:02d}"
            path = Path("images") / f"{image_id}.npz"
            np.savez_compressed(out / path, image=image.astype(np.float32), xy=xy)
            rows.append(
                {
                    "image_id": image_id,
                    "file": path.as_posix(),
                    "group_id": group,
                    "split": "validation" if g % 4 == 0 else "test",
                    "domain": "procedural-synthetic",
                    "noise_level": f"noise-{v:02d}",
                    "pixel_size_nm": "",
                    "source": "procedural-fixture",
                }
            )
    fields = [
        "image_id",
        "file",
        "group_id",
        "split",
        "domain",
        "noise_level",
        "pixel_size_nm",
        "source",
    ]
    with (out / "manifest.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (out / "metadata.json").write_text(
        '{"dataset": "confstem procedural fixture", "scientific": false}\n'
    )
    return out
