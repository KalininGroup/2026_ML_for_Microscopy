"""Trains the same CNN on shared-scale and auto-contrasted patches (CPU) and compares them step by step."""

import numpy as np
import pandas as pd

from src.data.feature_table import chosen_of, load_table
from src.data.loading import PATCH, SHORT
from src.experiments.common import save_and_print
from src.models.black_box import CNN_VERSION, cnn, window_pixels
from src.models.cache import cached_scores, fingerprint
from src.models.choice import cross_validate, cv_metrics, interval, log_likelihood

TRACES = ["gpt_decision_trace_0", "gpt_decision_trace_1", "simulated_decision_trace_0"]


def auto_contrast(windows: np.ndarray) -> np.ndarray:
    low = windows.min(axis=(-2, -1), keepdims=True)
    high = windows.max(axis=(-2, -1), keepdims=True)
    return (windows - low) / np.maximum(high - low, 1e-6)


def main() -> None:
    table = load_table()
    windows = window_pixels(table["row"].to_numpy(), table["col"].to_numpy())
    rows = []
    for trace in TRACES:
        m = (table["trace"] == trace).to_numpy()
        chosen = chosen_of(table, trace)
        shared = windows[m].reshape(-1, 20, PATCH, PATCH)
        views = {"shared": shared, "auto": auto_contrast(shared)}
        no_features = np.zeros((len(chosen), 20, 0))
        scores = {v: cached_scores(f"cnn view {v}", trace, fingerprint(CNN_VERSION, 1, "cpu-1rep"),
                                   lambda px=px: cross_validate(cnn(px, no_features, chosen, seeds=1), len(chosen), repeats=1))
                  for v, px in views.items()}
        res = {v: cv_metrics(s, chosen) | {"loglik": log_likelihood(s, chosen).mean(axis=0)} for v, s in scores.items()}
        row = {"trace": SHORT[trace]}
        for key in ("top1", "loglik"):
            row[f"{key}_shared"], row[f"{key}_auto"] = res["shared"][key].mean(), res["auto"][key].mean()
            mean, low, high = interval(res["auto"][key] - res["shared"][key])
            row[f"{key}_auto_minus_shared"] = f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]"
        rows.append(row)
        print(row, flush=True)
    save_and_print(pd.DataFrame(rows), "cnn_view")


if __name__ == "__main__":
    main()
