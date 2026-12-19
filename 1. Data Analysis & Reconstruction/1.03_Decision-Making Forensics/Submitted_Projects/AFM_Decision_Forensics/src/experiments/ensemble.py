"""Evaluates a 50/50 blend of the full model's and the cached CNN's log-probabilities."""

import pickle

import pandas as pd
from scipy.special import log_softmax

from src.data.loading import RESULTS, SHORT, TRACES
from src.experiments.common import save_and_print
from src.models.black_box import cnn_cache_path, load_cached_cnn
from src.models.choice import cv_metrics, interval, log_likelihood


def main() -> None:
    results = pickle.loads((RESULTS / "final" / "_results.pkl").read_bytes())
    rows = []
    for trace in TRACES:
        if not cnn_cache_path(trace).exists():
            continue
        r = results[trace]
        chosen = r["chosen"]
        full = log_softmax(r["oof"]["full model (21 terms)"], axis=-1)
        cnn = log_softmax(load_cached_cnn(trace), axis=-1)
        for name, scores in {"full model": full, "cnn": cnn, "blend 50/50": 0.5 * full + 0.5 * cnn}.items():
            met = cv_metrics(scores, chosen)
            top1, low, high = interval(met["top1"])
            rows.append({"trace": SHORT[trace], "model": name, "top1": top1, "ci": f"[{low:.0%}, {high:.0%}]",
                         "top3": met["top3"].mean(), "loglik": log_likelihood(scores, chosen).mean()})
    save_and_print(pd.DataFrame(rows), "ensemble")


if __name__ == "__main__":
    main()
