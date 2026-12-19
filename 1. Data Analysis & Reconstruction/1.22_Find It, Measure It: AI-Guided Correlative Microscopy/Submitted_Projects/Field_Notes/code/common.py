"""Shared physical grid and plane removal."""

import numpy as np
TILE = 16

SIDE = 6 * TILE

PITCH = 0.10

BUDGET = 3

CONDITIONS = ("coupled", "decoupled", "misleading", "registration_failure")

METHODS = ("cu_relief", "uniform", "cu_zn", "local_only")

SURVEY_KEYS = ("cu", "zn", "se", "ne", "nw", "qse", "sw", "survey_support")

def rng(seed):
    return np.random.Generator(np.random.PCG64(int(seed[:32], 16)))

def independent_design():
    y, x = np.indices((TILE, TILE))
    return np.stack((np.ones_like(x), x, y), axis=-1)

DESIGN = independent_design()

def sq(height, mask):
    values = height[mask]
    design = DESIGN[mask]
    weights, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    if rank < 3:
        return None
    return float(np.sqrt(np.mean((values - design @ weights) ** 2)))

