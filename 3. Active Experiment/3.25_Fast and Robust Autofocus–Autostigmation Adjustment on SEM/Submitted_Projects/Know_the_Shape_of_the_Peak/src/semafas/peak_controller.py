"""The peak-template search as a controller for the kit's simulator, working on real micrographs."""

from __future__ import annotations

import cv2
import numpy as np

from semafas.peak import Template, features, search


def tensor(image: np.ndarray, sigma: float = 2.0) -> tuple[float, float, float]:
    """Gradient structure tensor <gx gx>, <gx gy>, <gy gy> of the smoothed image (as the kit's ``steer_lmin``)."""
    src = cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigma)
    gx = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=3).astype(np.float64)
    gy = cv2.Sobel(src, cv2.CV_32F, 0, 1, ksize=3).astype(np.float64)
    return float((gx * gx).mean()), float((gx * gy).mean()), float((gy * gy).mean())


class PeakController:
    """``controller(sim)`` for ``sem_fastgym.evaluate_controller``.

    From each acquired image it computes the sharpness (smaller eigenvalue of the gradient
    structure tensor, the kit's ``steer_lmin``) and the blur direction; nothing else is read from
    the simulator. ``settings`` are the keyword arguments of ``semafas.peak.search``.
    """

    def __init__(self, template: Template, **settings):
        self.template, self.settings = template, settings

    def __call__(self, sim) -> None:
        def acquire(pos):
            return features(*tensor(sim.acquire(*pos)))  # raises the kit's EpisodeDone when the episode ends

        search(acquire, features(*tensor(sim.image)), self.template, sim.steps_remaining + 1, **self.settings)
        sim.stop()
