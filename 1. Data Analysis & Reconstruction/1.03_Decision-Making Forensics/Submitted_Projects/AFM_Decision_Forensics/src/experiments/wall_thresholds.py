"""Refits the full model with the wall detector's thresholds varied."""

import pandas as pd

import src.features.patch as patch
from src.data.feature_table import chosen_of, design, load_table
from src.data.loading import GPT_TRACES, PATCH, SHORT, agent_image
from src.experiments.common import save_and_print
from src.features.sets import POOL
from src.models.choice import cross_validate, cv_metrics, nested_formula
from src.models.standardize import Standardizer

SETTINGS = [(0.05, 0.35), (0.04, 0.35), (0.06, 0.35), (0.05, 0.30), (0.05, 0.40)]
WALL_COLUMNS = patch.PATCH_GROUPS["walls"]


def with_walls(table: pd.DataFrame, ridge: float, ratio: float) -> pd.DataFrame:
    patch.WALL_RIDGE, patch.WALL_RATIO = ridge, ratio
    image = agent_image()
    windows = table[["row", "col"]].drop_duplicates()
    rows = [{"row": r, "col": c} | patch._walls(image[r : r + PATCH, c : c + PATCH].astype(float))
            for r, c in windows.itertuples(index=False)]
    out = table.drop(columns=WALL_COLUMNS).merge(pd.DataFrame(rows), on=["row", "col"], how="left")
    return out.set_index(table.index)


def main() -> None:
    table = load_table()
    rows = []
    original = patch.WALL_RIDGE, patch.WALL_RATIO
    try:
        for ridge, ratio in SETTINGS:
            t = with_walls(table, ridge, ratio)
            Z = Standardizer(t).transform(t)
            row = {"line_strength": ridge, "darkness_ratio": ratio}
            for trace in GPT_TRACES:
                m = (t["trace"] == trace).to_numpy()
                chosen = chosen_of(t, trace)
                oof = cross_validate(nested_formula(design(Z[m], POOL), chosen), len(chosen))
                row[SHORT[trace]] = cv_metrics(oof, chosen)["top1"].mean()
            rows.append(row)
            print(row, flush=True)
    finally:
        patch.WALL_RIDGE, patch.WALL_RATIO = original  # never leave other code with test thresholds
    save_and_print(pd.DataFrame(rows), "wall_thresholds")


if __name__ == "__main__":
    main()
