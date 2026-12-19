"""Adds the direction and texture-uniformity features to the base formula and compares accuracy."""

from src.data.feature_table import load_table
from src.experiments.common import compare_feature_sets, save_and_print
from src.features.sets import DIRECTION, MODEL_FEATURES, UNIFORMITY


if __name__ == "__main__":
    sets = {
        "base": MODEL_FEATURES,
        "+direction": MODEL_FEATURES + DIRECTION,
        "+uniformity": MODEL_FEATURES + UNIFORMITY,
        "+both": MODEL_FEATURES + DIRECTION + UNIFORMITY,
    }
    save_and_print(compare_feature_sets(load_table(), sets), "feature_round2")
