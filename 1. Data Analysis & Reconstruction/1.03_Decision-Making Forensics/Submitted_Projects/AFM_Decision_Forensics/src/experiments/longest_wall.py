"""Tests the `longest_wall` feature on top of the round-3 formula."""

from src.data.feature_table import load_table
from src.experiments.common import compare_feature_sets, save_and_print
from src.features.sets import ROUND2, WALL_SHAPE

if __name__ == "__main__":
    base = ROUND2 + WALL_SHAPE + ["wall_detail_share"]
    sets = {"base+detail_share": base, "+longest_wall": base + ["longest_wall"]}
    save_and_print(compare_feature_sets(load_table(), sets), "longest_wall")
