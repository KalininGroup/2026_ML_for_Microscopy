"""How odd must a point be before the loop checks it? Run the 3.14 loop with surprise thresholds from 2 to 4.

Everything except the threshold (`z` in novelty.run_checked) stays as in the README's 3.14 table: same data, same
added artifacts, 50 measurements per run. Run from the repository root, then run scripts/report_threshold.py.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from novelty import ArtifactTwin, plant_regions, run_checked
from sampling import STRATEGIES, run_experiment
from twin import ArrayTwin, MexpsimuTwin

THRESHOLDS = (2.0, 2.5, 3.0, 3.5, 4.0)  # in standard deviations of the model's prediction; 3 is the loop's default
FIRST_SEEDS = range(20)  # the runs used while building the checks; only a check that the sweep gives the same numbers
FRESH_SEEDS = range(100, 200)  # the result, here and in the README: 100 new runs per strategy
EXTRA = [(34, 15, 3, 20.0), (12, 18, 3, 0.1)]  # the notebook's two hidden regions: row, col, radius, factor


@lru_cache(None)
def sample():
    """The notebook's data set: image, curves with the two hidden regions added, voltage, one mask per region."""
    raw = MexpsimuTwin("artificial_defect_cAFM")
    image, voltage = raw.overview(), raw.energy
    planted, (conducting, insulating) = plant_regions(ArrayTwin(image, raw.full_spectra_for_scoring(), voltage), EXTRA)
    rows, cols = np.indices(image.shape)
    masks = {"given": (rows - 20) ** 2 + (cols - 35) ** 2 <= 4 ** 2, "conducting": conducting, "insulating": insulating}
    return image, planted.full_spectra_for_scoring(), voltage, masks


def score(run, artifacts, masks):
    """One checked run as counts. `artifacts`: the added artifact (or None) of every measurement, in order."""
    steps = [((int(r), int(c)), role, decision, kind)
             for (r, c), role, decision, kind in zip(run.measured, run.roles, run.decisions, artifacts)]
    row = {}
    for name, mask in masks.items():
        row[f"measured_{name}"] = int(any(mask[p] for p, *_ in steps))
        row[f"confirmed_{name}"] = int(any(mask[p] and d == "novelty" and kind is None for p, _, d, kind in steps))
    # An odd point and the neighbours that agree with it are one novelty, so the neighbours are not counted again.
    starts = [(p, kind) for p, role, d, kind in steps if d == "novelty" and role != "neighbour"]
    inside = [any(mask[p] for mask in masks.values()) for p, kind in starts if kind is None]
    row.update(
        novel_inside=sum(inside), novel_outside=len(inside) - sum(inside), novel_artifact=len(starts) - len(inside),
        injected=sum(kind is not None for *_, kind in steps),
        caught=sum(kind is not None and d == "artifact" for *_, d, kind in steps),
        false_alarms=sum(kind is None and d == "artifact" for *_, d, kind in steps),
        neighbours=run.roles.count("neighbour"), repeats=run.roles.count("repeat"), follow_ups=run.roles.count("follow-up"),
        map_error=run.rmse / float(np.std(run.truth)))
    return row


def trial(job):
    """The plain loop once and the checked loop at every threshold, all on the same seed and added artifacts."""
    strategy, seed = job
    image, curves, voltage, masks = sample()
    band = (voltage >= 1.0) & (voltage <= 1.25)

    def measure_property(curve):
        return float(np.log10(max(curve[band].mean(), 1e-13)))

    def twin():
        return ArtifactTwin(ArrayTwin(image, curves, voltage), rate=0.05, seed=seed)

    plain = run_experiment(twin(), measure_property, strategy, n_seed=10, budget=40, seed=seed)
    rows = []
    for z in THRESHOLDS:
        stream = twin()
        run = run_checked(stream, measure_property, strategy, n_seed=10, budget=40, seed=seed, z=z)
        rows.append({"z": z, "strategy": strategy, "seed": seed, "plain_error": plain.rmse[-1] / float(np.std(plain.truth)),
                     **score(run, [kind for _, _, kind in stream.log], masks)})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(strategy, seed) for strategy in STRATEGIES for seed in (*FIRST_SEEDS, *FRESH_SEEDS)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = [row for rows in pool.map(trial, jobs) for row in rows]
    with (ROOT / "results" / "threshold.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(len(results), "checked runs written to results/threshold.csv")
