"""Panel de vistas: variantes ligeramente distintas de la MISMA imagen.

Idea: si una columna atómica es real, debe persistir y quedarse en su sitio
casi siempre que perturbemos la imagen de forma inocua. La inestabilidad es
una señal de no-conformidad que no necesita ground truth.

Cada vista devuelve (nombre, imagen, (dx, dy)) donde (dx, dy) es el desplazamiento
que sufrió el contenido: las coordenadas detectadas en la vista se corrigen
restando ese desplazamiento para volver al marco original.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift

DEFAULT_SIGMAS = (0.5, 1.0, 1.5, 2.0)
DEFAULT_SHIFTS = ((0.5, 0.0), (0.0, 0.5), (-0.5, 0.0), (0.0, -0.5))


def view_panel(
    image,
    sigma_hat,
    sigmas=DEFAULT_SIGMAS,
    noise_repeats=3,
    shifts=DEFAULT_SHIFTS,
    seed=0,
):
    """Devuelve el panel de vistas de `image`.

    - Escalera de suavizado: suaviza progresivamente; una columna débil o un
      pico de ruido se comportan distinto que una columna real.
    - Perturbaciones de ruido: ruido gaussiano con la magnitud estimada de la
      propia imagen (sigma_hat).
    - Shifts subpíxeles: desplaza el contenido 0.5 px; la detección debe
      seguir a la columna (se corrige el desplazamiento al comparar).
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError("view_panel expects a 2D image")
    sigma_hat = max(float(sigma_hat), 1e-6)
    views = []
    for s in sigmas:
        views.append((f"smooth-{s}", gaussian_filter(image, s), (0.0, 0.0)))
    rng = np.random.default_rng(seed)
    for i in range(noise_repeats):
        noisy = image + rng.normal(0.0, sigma_hat, image.shape)
        views.append((f"noise-{i}", noisy, (0.0, 0.0)))
    for dy, dx in shifts:
        moved = nd_shift(image, (dy, dx), mode="nearest")
        views.append((f"shift-{dy:+.1f}-{dx:+.1f}", moved, (dx, dy)))
    return views
