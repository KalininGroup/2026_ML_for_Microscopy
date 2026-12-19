"""Computes the formula features on shared-scale and auto-contrasted patches and compares accuracy."""

import numpy as np
import pandas as pd

from src.data.feature_table import design, load_feature_table, standardized
from src.data.loading import PATCH, RESULTS, SHORT, TRACES, agent_image
from src.features.patch import describe
from src.features.sets import MODEL_FEATURES
from src.models.choice import PENALTY, cross_validate, cv_metrics, formula, interval, log_likelihood

OUT = RESULTS / "experiments"


def auto_contrast(patch: np.ndarray) -> np.ndarray:
    return (patch - patch.min()) / max(patch.max() - patch.min(), 1e-6)


def auto_view_features(table: pd.DataFrame) -> pd.DataFrame:
    """MODEL_FEATURES computed on auto-contrasted windows, aligned with `table` rows."""
    image = agent_image()
    windows = table[["row", "col"]].drop_duplicates()
    rows = [{"row": r, "col": c} | describe(auto_contrast(image[r : r + PATCH, c : c + PATCH]))
            for r, c in windows.itertuples(index=False)]
    merged = table[["row", "col"]].merge(pd.DataFrame(rows), on=["row", "col"], how="left")
    return merged[MODEL_FEATURES].set_index(table.index)


def evaluate(X: np.ndarray, chosen: np.ndarray) -> dict[str, np.ndarray]:
    oof = cross_validate(formula(X, chosen, PENALTY), len(chosen))
    return cv_metrics(oof, chosen) | {"loglik": log_likelihood(oof, chosen).mean(axis=0)}


def main() -> None:
    table = load_feature_table().sort_values(["trace", "step", "candidate"]).reset_index(drop=True)
    views = {"A_shared": standardized(table, MODEL_FEATURES),
             "B_auto": standardized(auto_view_features(table), MODEL_FEATURES)}
    rows = []
    for trace in TRACES:
        m = table["trace"] == trace
        chosen = table.loc[m, "selected"].to_numpy().reshape(-1, 20).argmax(1)
        res = {v: evaluate(design(z[m], MODEL_FEATURES), chosen) for v, z in views.items()}
        row = {"trace": SHORT[trace]}
        for v, r in res.items():
            row[f"top1_{v}"], row[f"loglik_{v}"] = r["top1"].mean(), r["loglik"].mean()
        for key in ("top1", "loglik"):
            diff = res["B_auto"][key] - res["A_shared"][key]
            row[f"{key}_B_minus_A"], row[f"{key}_low"], row[f"{key}_high"] = interval(diff)
        rows.append(row)
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "view_hypothesis.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
