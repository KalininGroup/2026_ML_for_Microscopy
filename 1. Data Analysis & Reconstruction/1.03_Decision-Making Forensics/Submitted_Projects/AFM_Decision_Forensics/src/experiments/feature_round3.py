"""Adds the wall-shape features and a preferred-brightness term to the round-2 formula and compares accuracy."""

from src.data.feature_table import load_table, standardized
from src.experiments.common import compare_feature_sets, save_and_print
from src.features.sets import ROUND2, WALL_SHAPE


if __name__ == "__main__":
    table = load_table()
    table["mean^2"] = standardized(table, ["mean"])["mean"] ** 2
    table["wall_segments^2"] = standardized(table, ["wall_segments"])["wall_segments"] ** 2
    sets = {
        "round2": ROUND2,
        "+wall shape": ROUND2 + WALL_SHAPE,
        "+wall shape²": ROUND2 + WALL_SHAPE + ["wall_segments^2"],
        "+mean²": ROUND2 + ["mean^2"],
        "+all": ROUND2 + WALL_SHAPE + ["wall_segments^2", "mean^2"],
    }
    save_and_print(compare_feature_sets(table, sets), "feature_round3")
