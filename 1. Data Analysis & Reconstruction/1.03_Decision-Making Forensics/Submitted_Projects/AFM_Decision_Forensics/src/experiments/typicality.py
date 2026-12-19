"""Compares typicality terms (distance to the step mean) with preferred-value terms."""

from src.data.feature_table import load_table, standardized
from src.experiments.common import compare_feature_sets, save_and_print
from src.features.sets import ROUND2, WALL_SHAPE

KEY = ["mean", "coarse_std", "fine_std", "anisotropy", "local_contrast_cv", "background_texture"]

if __name__ == "__main__":
    table = load_table()
    z = standardized(table, KEY)
    step_mean = z.groupby([table["trace"], table["step"]]).transform("mean")
    for f in KEY:
        table[f"{f}_atypical"] = (z[f] - step_mean[f]) ** 2
        table[f"{f}^2"] = z[f] ** 2
    base = ROUND2 + WALL_SHAPE
    sets = {
        "round3": base,
        "+typicality": base + [f"{f}_atypical" for f in KEY],
        "+fixed ideal": base + [f"{f}^2" for f in KEY],
    }
    save_and_print(compare_feature_sets(table, sets), "typicality")
