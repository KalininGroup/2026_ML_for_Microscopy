"""Adds squared terms, list-position terms or history terms to the round-2 formula and compares accuracy."""

from src.data.feature_table import load_table, standardized
from src.experiments.common import compare_feature_sets, save_and_print
from src.features.sets import ROUND2


if __name__ == "__main__":
    table = load_table()
    squares = []
    for f in ROUND2 + ["candidate_index"]:
        table[f"{f}^2"] = standardized(table, [f])[f] ** 2
        squares.append(f"{f}^2")
    sets = {
        "round2": ROUND2,
        "+squares": ROUND2 + squares[:-1],
        "+slot": ROUND2 + ["candidate_index", "candidate_index^2"],
        "+history": ROUND2 + ["dist_nearest_visited"],
    }
    save_and_print(compare_feature_sets(table, sets), "nonlinear_terms")
