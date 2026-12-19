"""DiameterJ-style SRM and geodesic extension of the InLens substrate mask."""
import cv2
import numpy as np
from dpm_srm import SRM2D_u8


def srm_average(image):
    """Use the SRM region averages with DiameterJ Mixed Q=25."""
    processor = SRM2D_u8(np.ascontiguousarray(image, dtype=np.uint8), 25.)
    processor.segment()
    return np.asarray(processor.get_result()).copy()


def extend_substrate(height, focus, inlens):
    """Extend the focus-derived substrate height into supported pore interiors."""
    fibres = srm_average(inlens) > 89
    seed = cv2.GaussianBlur(inlens, (0, 0), 2) <= 89
    if not seed.any():
        return height.copy(), np.zeros_like(seed), None, fibres
    anchor = float(np.median(focus[seed]))
    interior = cv2.distanceTransform((~fibres).astype(np.uint8), cv2.DIST_L2, 5) >= 3
    added = interior & ~seed & (height > anchor + 1.)
    updated = height.copy()
    updated[added] = anchor
    return updated, added, anchor, fibres


def extend_connected_substrate(height, inlens, fibres, added, anchor, pixel_um, radius_um):
    """Propagate inside the pore mask using MorphoLibJ's 3–4 chamfer distances."""
    if anchor is None:
        return height, 0
    pore = ~fibres
    intensity = cv2.GaussianBlur(inlens, (0, 0), 2)
    reference = (intensity <= 89) & (np.abs(height - anchor) <= 2)
    seeds = (pore & (reference | added)).astype(np.uint8)
    if not seeds.any():
        return height, 0

    # For each integer distance budget, propagate 3 units orthogonally or
    # 4 units diagonally. The rolling buffers retain only the needed budgets.
    pore = pore.astype(np.uint8)
    orthogonal = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    diagonal = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], dtype=np.uint8)
    budget = int(np.floor(3 * radius_um / pixel_um))
    reached = [seeds] * 4
    for distance in range(3, budget + 1):
        expanded = cv2.dilate(reached[(distance - 3) % 4], orthogonal)
        if distance >= 4:
            expanded |= cv2.dilate(reached[(distance - 4) % 4], diagonal)
        reached[distance % 4] = expanded & pore

    newly_supported = (reached[budget % 4] != 0) & (seeds == 0) & (intensity <= 94)
    newly_supported &= height > anchor + 1
    updated = height.copy()
    updated[newly_supported] = anchor
    return updated, int(np.count_nonzero(newly_supported))
