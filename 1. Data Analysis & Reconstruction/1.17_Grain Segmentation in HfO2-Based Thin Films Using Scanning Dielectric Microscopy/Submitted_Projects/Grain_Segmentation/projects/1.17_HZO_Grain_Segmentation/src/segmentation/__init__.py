"""Reproducible, Z Height-only candidate-boundary baseline utilities.

The labels produced here are image-processing candidates, not verified physical
grain, domain, or interphase boundaries.
"""

from .evaluation import candidate_region_statistics, mask_iou
from .threshold_methods import threshold_segmentation
from .watershed_methods import marker_controlled_watershed

__all__ = [
    "candidate_region_statistics",
    "marker_controlled_watershed",
    "mask_iou",
    "threshold_segmentation",
]
