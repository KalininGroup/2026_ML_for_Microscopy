"""Named feature sets (column names of the feature table) used by the models."""

from src.data.feature_table import FEATURE_GROUPS

MODEL_FEATURES = ["mean", "coarse_std", "fine_std", "wall_center_dist", "junctions",
                  "periodicity", "anisotropy", "n_regions", "boundary_at_border"]
HISTORY_FEATURES = ["dist_nearest_visited"]
PIXEL_FEATURES = [f"pixel_pc{i}" for i in range(30)]
SINGLE_FEATURE_POOL = [f for g in ("generic", "walls", "flatness", "composition") for f in FEATURE_GROUPS[g]]
SINGLE_FEATURE_POOL.append("periodicity")

DIRECTION = ["vertical_structure", "diagonal_structure"]
UNIFORMITY = ["local_contrast_cv"]
WALL_SHAPE = ["wall_segments", "background_texture"]
ROUND2 = MODEL_FEATURES + DIRECTION + UNIFORMITY

LINEAR = ["mean", "coarse_std", "fine_std", "local_contrast_cv", "wall_center_dist", "junctions",
          "wall_segments", "background_texture", "wall_detail_share", "periodicity", "anisotropy", "n_regions",
          "boundary_at_border", "vertical_structure", "diagonal_structure"]
SQUARED = ["mean", "coarse_std", "fine_std", "anisotropy", "local_contrast_cv", "background_texture"]
POOL = LINEAR + [f"{f}^2" for f in SQUARED]  # squared terms allow a preferred medium value
