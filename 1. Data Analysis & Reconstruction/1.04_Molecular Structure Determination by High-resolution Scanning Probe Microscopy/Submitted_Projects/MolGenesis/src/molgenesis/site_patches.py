"""Known-site HR-AFM patches in a common frame. No molecular target is used as input."""
from collections.abc import Mapping

from ._env import configure_runtime_env
configure_runtime_env()

import numpy as np
from scipy.ndimage import map_coordinates

WIDTH = 28
STEP_A = .18
CENTER_A = 1.35
THREE_HEIGHTS = (0, 5, 10)


def registration_stress(rows):
    """Keep complete balanced panels together if the core moves by over two pixels."""
    return {r["panel_id"] for r in rows if float(r["anchor_shift_A"]) > 2 * STEP_A}


def site_grid(label: Mapping, shape):
    """Project a site-centered patch onto a +y, +x image using the panel's H control."""
    forward = (np.arange(WIDTH) - (WIDTH - 1) / 2)
    left = forward[:, None]
    forward = forward[None, :] + CENTER_A / STEP_A
    dx = float(label["outward_x"])
    dy = float(label["outward_y"])
    if not np.isclose(dx*dx + dy*dy, 1.):
        raise ValueError("Invalid site direction")
    rows = float(label["row_px"]) + forward*dy + left*dx
    cols = float(label["column_px"]) + forward*dx - left*dy
    grid = np.stack([rows, cols])
    valid = (rows >= 0) & (rows <= shape[-2]-1) & (cols >= 0) & (cols <= shape[-1]-1)
    return grid, valid


def extract_patch(stack, label: Mapping):
    """Bilinear samples in Hz. Return a separate validity mask for off-frame pixels."""
    if stack.ndim != 3 or stack.shape[0] != 16 or stack.dtype != np.float32:
        raise ValueError("Expected a float32 stack with 16 heights")
    grid, valid = site_grid(label, stack.shape)
    patch = np.stack([map_coordinates(layer, grid, order=1, mode="constant", cval=0.,
                                       prefilter=False) for layer in stack])
    return patch, valid


def core_split(core):
    """Deterministic cross-scaffold split. Pentacene is the main transfer test."""
    if core in ("TOAT", "H2Pc", "PTCDA"):
        return "challenge"
    if core in ("pentacene", "diazapyrene", "quinacridone"):
        return "test"
    if core in ("pyrene", "fluoranthene", "benzothiophene"):
        return "val"
    return "train"
