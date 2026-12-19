"""Do the four checks earn their measurements? The 3.14 loop with simpler ways to handle artifacts.

Same data, starting points, added artifacts and 50 measurements per scan as scripts/threshold_sweep.py:

    no checks          every reading goes into the model
    shape check only   a curve with a wrong shape is left out; no neighbours, nothing measured again
    Student-t, Huber   no checks, but a model that trusts a reading less when it is far from what the others predict
    four checks        novelty.run_checked as it is

The weights are the usual textbook values and were not tuned. The last two rows of a scan map another voltage range.

    python scripts/simpler_methods.py              # all scans, writes results/simpler.csv
    python scripts/simpler_methods.py --report     # the tables
"""
import argparse
import csv
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import report_threshold
import threshold_sweep
from novelty import ArtifactTwin, check_shape, run_checked
from sampling import STRATEGIES, run_experiment
from twin import ArrayTwin

VOLTS, OTHER_VOLTS = (1.0, 1.25), (0.8, 1.05)  # the range we map everywhere, and one below the jump of the 85 steep curves
METHODS = ("no checks", "shape check only", "Student-t", "Huber", "four checks")
FILE = ROOT / "results" / "simpler.csv"
ROUNDS = 4  # fit, weigh, fit again, ...


# ---------------------------------------------------------------------------------------------------- the robust model

WEIGHTS = {  # z = distance from the prediction in standard deviations -> weight from 1 (full trust) down to 0
    "Student-t": lambda z: np.minimum(1, 5 / (4 + z**2)),  # 4 degrees of freedom
    "Huber": lambda z: np.minimum(1, 1.345 / np.maximum(np.abs(z), 1e-12)),
}


def leave_one_out(gp, y, added):
    """For every reading: its distance from what the other readings predict there, and the spread of that prediction."""
    inverse = np.diag(cho_solve((gp.L_, True), np.eye(len(y))))
    return np.ravel(gp.alpha_) / inverse, np.sqrt(np.maximum(1 / inverse - added, 1e-10))


class RobustGP:
    """sampling.GPModel with a weight per reading: a low weight means that the reading counts as very noisy."""

    def __init__(self, kind, refit_every=5):
        self.weigh, self.refit_every, self.kernel, self.fits, self.weights = WEIGHTS[kind], refit_every, None, 0, None

    def solve(self, x, y, added, tune):
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(1.0, (0.1, 30.0), nu=2.5) + WhiteKernel(1e-2, (1e-5, 1.0)) if tune else self.kernel
        gp = GaussianProcessRegressor(kernel, alpha=1e-10 + added, optimizer="fmin_l_bfgs_b" if tune else None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # as in GPModel
            return gp.fit(x, y)

    def fit(self, x, y):
        weights, added = np.ones(len(y)), np.zeros(len(y))
        for left in reversed(range(ROUNDS)):
            centre = np.average(y, weights=weights)
            scale = max(np.sqrt(np.average((y - centre) ** 2, weights=weights)), 1e-12)
            scaled = (y - centre) / scale
            gp = self.solve(x, scaled, added, tune=self.fits % self.refit_every == 0)
            self.kernel = gp.kernel_
            if left:
                error, spread = leave_one_out(gp, scaled, added)
                weights = self.weigh(error / spread)
                added = spread**2 * (1 / weights - 1)
        self.gp, self.centre, self.scale, self.weights, self.fits = gp, centre, scale, weights, self.fits + 1

    def predict(self, x):
        mean, std = self.gp.predict(x, return_std=True)
        return mean * self.scale + self.centre, std * self.scale


# ---------------------------------------------------------------------------------------------------- the scans

def only_shape(curve):
    """The shape check, but a curve that does not rise is an artifact at once, because nobody asks the neighbours."""
    return None if check_shape(curve) is None else "noisy"


def trial(job):
    strategy, seed = job
    image, curves, voltage, masks = threshold_sweep.sample()
    in_region = lambda row, col: any(mask[row, col] for mask in masks.values())
    rows = []
    for method, volts in [(method, VOLTS) for method in METHODS] + [("no checks", OTHER_VOLTS), ("four checks", OTHER_VOLTS)]:
        band = (voltage >= volts[0]) & (voltage <= volts[1])
        prop = lambda curve: float(np.log10(max(curve[band].mean(), 1e-13)))
        twin = ArtifactTwin(ArrayTwin(image, curves, voltage), rate=0.05, seed=seed)
        settings = dict(n_seed=10, budget=40, seed=seed)
        if method in ("four checks", "shape check only"):
            alone = dict(shape_fn=only_shape, z=float("inf")) if method == "shape check only" else {}
            run = run_checked(twin, prop, strategy, **settings, **alone)
            artifacts = [kind for *_, kind in twin.log]
            counted = threshold_sweep.score(run, artifacts, masks)
            out, error = np.array([d == "artifact" for d in run.decisions]), counted["map_error"]
            confirmed = {f"confirmed_{name}": counted[f"confirmed_{name}"] for name in masks}
            extra = counted["neighbours"] + counted["repeats"]
        else:
            models = []
            robust = dict(make_model=lambda: models.append(RobustGP(method)) or models[-1]) if method in WEIGHTS else {}
            run = run_experiment(twin, prop, strategy, **settings, **robust)
            artifacts = [kind for *_, kind in twin.log]
            out = models[-1].weights < 0.5 if models else np.zeros(len(artifacts), bool)  # less than half trusted counts as left out
            error, extra, confirmed = run.rmse[-1] / float(np.std(run.truth)), 0, {f"confirmed_{name}": 0 for name in masks}
        added = np.array([kind is not None for kind in artifacts])
        region = np.array([in_region(row, col) for row, col, _ in twin.log])
        rows.append({"method": method, "volts": volts, "strategy": strategy, "seed": seed, "injected": int(added.sum()),
                     "caught": int(out[added].sum()), "false_alarms": int(out[~added].sum()), "region_readings": int((region & ~added).sum()),
                     "lost_in_regions": int(out[region & ~added].sum()), "extra": extra,
                     **{f"measured_{name}": int(any(mask[r, c] for r, c, _ in twin.log)) for name, mask in masks.items()}, **confirmed,
                     "map_error": error})
    return rows


# ---------------------------------------------------------------------------------------------------- the report

def load():
    with FILE.open(newline="") as handle:
        return list(csv.DictReader(handle))


def table(rows):
    """One line per method and voltage range. The map errors are paired by seed with our four checks at the same voltages."""
    total = lambda group, key: sum(int(row[key]) for row in group)
    lines = ["| Method | Artifacts caught | Normal curves thrown away | of them in one of the three regions | Extra measurements per scan | "
             "Regions reached (given / conducting / insulating) | Regions confirmed | Map error | Against the four checks (± SE) |", "|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for row in rows:
        groups.setdefault((row["volts"], row["method"]), []).append(row)
    for (volts, method), group in groups.items():
        error, ours = (report_threshold.by_seed(g, report_threshold.map_error) for g in (group, groups[volts, "four checks"]))
        against = "-" if method == "four checks" else "{:+.3f} ± {:.3f}".format(*report_threshold.mean_se(error - ours))
        regions = [" / ".join(str(total(group, f"{what}_{name}")) for name in report_threshold.REGIONS) for what in ("measured", "confirmed")]
        lines.append(f"| {method}, {volts} V | {total(group, 'caught')} ({total(group, 'caught') / total(group, 'injected'):.0%}) | {total(group, 'false_alarms')} | "
                     f"{total(group, 'lost_in_regions')} of {total(group, 'region_readings')} | {total(group, 'extra') / len(group):.1f} | "
                     f"{regions[0]} | {regions[1]} | {error.mean():.3f} | {against} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", action="store_true"); parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--first-only", action="store_true", help="only seeds 0-19, to see that everything runs")
    args = parser.parse_args()
    if args.report:
        for title, seeds in (("First seeds (0-19)", threshold_sweep.FIRST_SEEDS), ("Fresh seeds (100-199), the result", threshold_sweep.FRESH_SEEDS)):
            chosen = [row for row in load() if int(row["seed"]) in seeds]
            if chosen:
                print(f"\n{title}: {len(chosen) // (len(METHODS) + 2)} scans per line\n\n{table(chosen)}")
                for strategy in STRATEGIES:
                    print(f"\n{strategy}\n{table([row for row in chosen if row['strategy'] == strategy])}")
    else:
        seeds = threshold_sweep.FIRST_SEEDS if args.first_only else (*threshold_sweep.FIRST_SEEDS, *threshold_sweep.FRESH_SEEDS)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = [row for rows in pool.map(trial, [(s, seed) for s in STRATEGIES for seed in seeds]) for row in rows]
        with FILE.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=results[0], lineterminator="\n")
            writer.writeheader(); writer.writerows(results)
        print(len(results), "rows written to", FILE.name)
