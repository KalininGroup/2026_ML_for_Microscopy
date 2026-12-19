"""Summarize paired scans in results/step.csv, with 1-based measurement indices."""
import csv
from pathlib import Path

import numpy as np


def report(rows):
    seeds = list(range(1100, 1180))
    assert len(rows) == 18 * len(seeds)
    for sample in ("recording", "uniform"):
        for gain in (1., .70, .10):
            print(sample, gain)
            scores = {}
            for method in ("local", "fixed", "adaptive"):
                group = sorted((r for r in rows if r["sample"] == sample and
                                float(r["gain"]) == gain and r["method"] == method),
                               key=lambda r: int(r["seed"]))
                assert [int(r["seed"]) for r in group] == seeds

                def col(key):
                    return np.array([float(r[key] or 0) for r in group])

                signal = col("signal")
                lag = (signal - col("onset"))[signal >= col("onset")]
                error = col("relative_rmse" if sample == "recording" else "rmse")
                scores[method] = error
                warned = signal > 0
                for key in ("events", "kept"):
                    assert np.all((col(key + "_before") + col(key + "_after"))[warned] == col(key)[warned])
                print(f'  {method} signals={warned.sum()} stops={np.count_nonzero(col("stop"))}'
                      f' median lag={np.median(lag) if len(lag) and gain < 1 else "-"}'
                      f' error={error.mean():.5f} kept={col("kept").mean():.3f}'
                      f' before={col("kept_before").mean():.3f} after={col("kept_after").mean():.3f}'
                      f' scans with events={np.count_nonzero(col("events"))}'
                      f' events={col("events").sum():.0f} before={col("events_before").sum():.0f}'
                      f' after={col("events_after").sum():.0f}')
            for baseline in ("local", "fixed"):
                diff = scores["adaptive"] - scores[baseline]
                print(f'  adaptive minus {baseline} = {diff.mean():+.5f} SE={diff.std(ddof=1)/np.sqrt(len(diff)):.5f}'
                      f' lower={np.sum(diff < 0)}')


if __name__ == "__main__":
    with (Path(__file__).resolve().parents[1] / "results" / "step.csv").open() as f:
        report(list(csv.DictReader(f)))
