"""Auditoria de detecciones: Patterson + One-Class SVM, senal en crudo,\npenalizacion de desplazamiento y atomos fantasma por Delaunay.

Extraido de ``notebooks/01_denoising_y_auditoria.ipynb`` (celda 43).
Codigo original del equipo; sin cambios logicos.
"""

import numpy as np
from scipy.spatial import cKDTree, Delaunay
from scipy.ndimage import gaussian_filter, maximum_filter
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler


def _extract_patterson_descriptors(coord_map: np.ndarray, coords: np.ndarray, patch_radius: int) -> np.ndarray:
    """
    Lee et al. (2021): Extracts translation-invariant 2D Patterson (autocorrelation)
    descriptors around each detected atomic column.
    """
    h, w = coord_map.shape
    padded = np.pad(coord_map, patch_radius, mode="constant", constant_values=0.0)
    size = 2 * patch_radius + 1

    # Circular radial mask to suppress square corner artifacts in FFT
    yy, xx = np.ogrid[-patch_radius:patch_radius + 1, -patch_radius:patch_radius + 1]
    window = (xx**2 + yy**2 <= patch_radius**2).astype(np.float32)

    descriptors = []
    for x, y in coords:
        cx, cy = int(round(x)) + patch_radius, int(round(y)) + patch_radius
        patch = padded[cy - patch_radius:cy + patch_radius + 1,
                       cx - patch_radius:cx + patch_radius + 1] * window

        # 2D Patterson function: IFFT(|FFT(patch)|^2)
        fft_patch = np.fft.fft2(patch)
        patterson = np.abs(np.fft.ifft2(np.abs(fft_patch) ** 2))
        patterson = np.fft.fftshift(patterson)  # Center zero-lag peak

        vec = patterson.ravel()
        norm = np.linalg.norm(vec) + 1e-8
        descriptors.append(vec / norm)

    return np.asarray(descriptors, dtype=np.float32)


def _render_coordinate_map(shape: tuple, coords: np.ndarray, sigma: float) -> np.ndarray:
    """Renders synthetic unit Gaussians at detected coordinates (Lee et al., 2021)."""
    canvas = np.zeros(shape, dtype=np.float32)
    h, w = shape
    for x, y in coords:
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < w and 0 <= iy < h:
            canvas[iy, ix] += 1.0
    return gaussian_filter(canvas, sigma=sigma)


def audit_atom_detections(
    raw_img: np.ndarray,
    denoised_img: np.ndarray,
    coords_denoised: np.ndarray,
    coords_raw: np.ndarray | None = None,
    nu: float = 0.12,
    raw_match_radius: float = 1.5,
) -> dict:
    """
    Audits atomic column detections from a denoised STEM image against the raw image.

    Parameters
    ----------
    raw_img : 2D np.ndarray
        Original noisy STEM image (normalized or raw counts).
    denoised_img : 2D np.ndarray
        Output of your denoising model.
    coords_denoised : (N, 2) np.ndarray
        (x, y) coordinates found by your fixed atom finder on `denoised_img`.
    coords_raw : (M, 2) np.ndarray, optional
        (x, y) coordinates found by the SAME fixed atom finder on `raw_img`.
    nu : float
        Expected outlier fraction for One-Class SVM (tune between 0.05 and 0.20).
    raw_match_radius : float
        Max pixel distance to consider a denoised atom supported by a raw detection.

    Returns
    -------
    dict with:
        - 'trust_scores': (N,) higher = more reliable detection
        - 'suspected_extra_mask': (N,) bool mask of likely hallucinated/edge-artifact columns
        - 'suspected_missed_coords': (K, 2) candidate coordinates of deleted columns
        - 'missed_scores': (K,) confidence that a real atom was missed at each candidate
    """
    if len(coords_denoised) < 6:
        return {
            "trust_scores": np.ones(len(coords_denoised)),
            "suspected_extra_mask": np.zeros(len(coords_denoised), dtype=bool),
            "suspected_missed_coords": np.empty((0, 2)),
            "missed_scores": np.empty((0,)),
        }

    # 1. Estimate local lattice spacing (median nearest-neighbor distance)
    tree = cKDTree(coords_denoised)
    dists, _ = tree.query(coords_denoised, k=min(7, len(coords_denoised)))
    nn1 = dists[:, 1]
    a_lattice = float(np.median(nn1))
    patch_radius = max(6, int(round(1.6 * a_lattice)))
    atom_sigma = max(1.0, 0.22 * a_lattice)

    # 2. Lee et al. (2021): Patterson + One-Class SVM on detected lattice geometry
    coord_map = _render_coordinate_map(denoised_img.shape, coords_denoised, sigma=atom_sigma)
    descriptors = _extract_patterson_descriptors(coord_map, coords_denoised, patch_radius)
    descriptors_scaled = StandardScaler().fit_transform(descriptors)

    ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=nu)
    ocsvm.fit(descriptors_scaled)
    geom_normality = ocsvm.decision_function(descriptors_scaled)  # >0 normal, <0 outlier

    # 3. Physics / Raw-Signal Consistency Check (StatSTEM-inspired SNR + shift check)
    raw_smooth = gaussian_filter(raw_img.astype(np.float32), sigma=max(0.8, 0.15 * a_lattice))
    raw_bg = np.percentile(raw_smooth, 15)
    raw_std = np.std(raw_smooth[raw_smooth <= np.percentile(raw_smooth, 50)]) + 1e-8

    h, w = raw_img.shape
    raw_z_scores = np.zeros(len(coords_denoised), dtype=np.float32)
    for i, (x, y) in enumerate(coords_denoised):
        ix = np.clip(int(round(x)), 0, w - 1)
        iy = np.clip(int(round(y)), 0, h - 1)
        raw_z_scores[i] = (raw_smooth[iy, ix] - raw_bg) / raw_std

    # Distance to nearest raw detection (penalizes hallucinated peaks & large shifts)
    if coords_raw is not None and len(coords_raw) > 0:
        raw_tree = cKDTree(coords_raw)
        raw_shift, _ = raw_tree.query(coords_denoised, k=1)
        shift_penalty = np.clip(raw_shift / raw_match_radius, 0.0, 3.0)
    else:
        shift_penalty = np.zeros(len(coords_denoised), dtype=np.float32)

    # Normalize components to comparable scales and combine into single Trust Score
    geom_z = (geom_normality - np.mean(geom_normality)) / (np.std(geom_normality) + 1e-8)
    snr_z = (raw_z_scores - np.mean(raw_z_scores)) / (np.std(raw_z_scores) + 1e-8)
    trust_scores = 0.55 * geom_z + 0.45 * snr_z - 0.35 * shift_penalty

    # Flag likely false positives (low lattice normality AND weak raw signal)
    suspected_extra_mask = (geom_normality < 0) & (raw_z_scores < np.percentile(raw_z_scores, 15))

    # 4. Missed-Atom ("Ghost" Column) Detection via Delaunay Circumcenters
    # Finds large interior triangles (lattice vacancies/deletions) with positive raw signal
    tri = Delaunay(coords_denoised)
    pts = coords_denoised[tri.simplices]  # (T, 3, 2)

    # Edge lengths of each Delaunay triangle
    e0 = np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1)
    e1 = np.linalg.norm(pts[:, 2] - pts[:, 1], axis=1)
    e2 = np.linalg.norm(pts[:, 0] - pts[:, 2], axis=1)
    max_edge = np.maximum(e0, np.maximum(e1, e2))
    min_edge = np.minimum(e0, np.minimum(e1, e2))

    # Interior holes have an elongated edge (~1.5x to 2.3x lattice constant) without spanning vacuum
    hole_mask = (max_edge > 1.45 * a_lattice) & (max_edge < 2.35 * a_lattice) & (min_edge > 0.7 * a_lattice)

    candidate_coords = []
    candidate_scores = []
    for simplex in pts[hole_mask]:
        # Midpoint of the longest edge is the expected missing lattice site
        edges = [(simplex[0], simplex[1], np.linalg.norm(simplex[1] - simplex[0])),
                 (simplex[1], simplex[2], np.linalg.norm(simplex[2] - simplex[1])),
                 (simplex[2], simplex[0], np.linalg.norm(simplex[0] - simplex[2]))]
        p_a, p_b, _ = max(edges, key=lambda item: item[2])
        mid = 0.5 * (p_a + p_b)

        ix, iy = int(round(mid[0])), int(round(mid[1]))
        if 2 <= ix < w - 2 and 2 <= iy < h - 2:
            # Ensure no detected atom is already near this midpoint
            d_exist, _ = tree.query(mid, k=1)
            if d_exist > 0.65 * a_lattice:
                raw_peak_z = (raw_smooth[iy - 1:iy + 2, ix - 1:ix + 2].max() - raw_bg) / raw_std
                if raw_peak_z > 1.5:  # Raw image has signal that the denoiser erased
                    candidate_coords.append(mid)
                    candidate_scores.append(float(raw_peak_z))

    # Deduplicate nearby ghost candidates
    if candidate_coords:
        candidate_coords = np.array(candidate_coords)
        candidate_scores = np.array(candidate_scores)
        keep = []
        order = np.argsort(-candidate_scores)
        for idx in order:
            if not keep or np.min(np.linalg.norm(candidate_coords[keep] - candidate_coords[idx], axis=1)) > 0.6 * a_lattice:
                keep.append(idx)
        candidate_coords = candidate_coords[keep]
        candidate_scores = candidate_scores[keep]
    else:
        candidate_coords = np.empty((0, 2))
        candidate_scores = np.empty((0,))

    return {
        "trust_scores": trust_scores,
        "suspected_extra_mask": suspected_extra_mask,
        "suspected_missed_coords": candidate_coords,
        "missed_scores": candidate_scores,
    }


def compute_error_vs_coverage(
    pred_coords: np.ndarray,
    gt_coords: np.ndarray,
    trust_scores: np.ndarray,
    match_radius: float = 2.0,
    coverages: np.ndarray = np.linspace(1.0, 0.5, 11),
) -> dict:
    """
    Computes localization RMSE and precision/recall across retained-coverage thresholds
    for your hackathon evaluation plots.
    """
    order = np.argsort(-trust_scores)  # Highest trust first
    pred_sorted = pred_coords[order]
    gt_tree = cKDTree(gt_coords)

    results = {"coverage": [], "rmse": [], "precision": [], "recall": []}
    for cov in coverages:
        k = max(1, int(round(cov * len(pred_sorted))))
        sub_pred = pred_sorted[:k]
        dists, gt_idx = gt_tree.query(sub_pred, k=1)
        matched = dists <= match_radius

        rmse = float(np.sqrt(np.mean(dists[matched] ** 2))) if np.any(matched) else np.nan
        precision = float(np.mean(matched))
        recall = float(len(np.unique(gt_idx[matched])) / len(gt_coords))

        results["coverage"].append(float(cov))
        results["rmse"].append(rmse)
        results["precision"].append(precision)
        results["recall"].append(recall)

    return results