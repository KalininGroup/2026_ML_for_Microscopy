"""Tests the `wall_spans` feature (a wall touching two sides of the patch) in the full model."""

import numpy as np
import pandas as pd

from src.data.feature_table import chosen_of, design, load_table
from src.data.loading import GPT_TRACES, PATCH, SHORT, agent_image
from src.experiments.common import save_and_print
from src.features.patch import MIN_WALL_PIXELS, _components, wall_mask
from src.features.sets import POOL
from src.models.choice import cross_validate, cv_metrics, interval, log_likelihood, nested_formula
from src.models.standardize import Standardizer


def wall_spans(p: np.ndarray) -> float:
    segments = _components(wall_mask(p), MIN_WALL_PIXELS)
    best = 0
    for k in np.unique(segments[segments > 0]):
        s = segments == k
        sides = sum(bool(x.any()) for x in (s[:4], s[-4:], s[:, :4], s[:, -4:]))  # within 4 px of a side
        best = max(best, int(sides >= 2))
    return float(best)


def main() -> None:
    table = load_table()
    image = agent_image()
    windows = table[["row", "col"]].drop_duplicates()
    values = {(r, c): wall_spans(image[r : r + PATCH, c : c + PATCH].astype(float)) for r, c in windows.itertuples(index=False)}
    spans = pd.Series([values[(r, c)] for r, c in zip(table["row"], table["col"])], index=table.index)
    Z = Standardizer(table).transform(table)
    Z["wall_spans"] = (spans - spans.mean()) / spans.std()
    rows = []
    for trace in GPT_TRACES:
        m = (table["trace"] == trace).to_numpy()
        chosen = chosen_of(table, trace)
        picked = spans[m].to_numpy().reshape(-1, 20)[np.arange(100), chosen]
        res = {}
        for name, cols in {"full model": POOL, "+wall_spans": POOL + ["wall_spans"]}.items():
            oof = cross_validate(nested_formula(design(Z[m], cols), chosen), len(chosen))
            res[name] = cv_metrics(oof, chosen) | {"loglik": log_likelihood(oof, chosen).mean(axis=0)}
        d_top1 = interval(res["+wall_spans"]["top1"] - res["full model"]["top1"])
        d_ll = interval(res["+wall_spans"]["loglik"] - res["full model"]["loglik"])
        rows.append({"trace": SHORT[trace], "picks_spanning": picked.mean(), "offered_spanning": spans[m].mean(),
                     "top1_full": res["full model"]["top1"].mean(), "top1_plus": res["+wall_spans"]["top1"].mean(),
                     "d_top1": f"{d_top1[0]:+.3f} [{d_top1[1]:+.3f}, {d_top1[2]:+.3f}]",
                     "d_loglik": f"{d_ll[0]:+.3f} [{d_ll[1]:+.3f}, {d_ll[2]:+.3f}]"})
    save_and_print(pd.DataFrame(rows), "wall_spans")


if __name__ == "__main__":
    main()
