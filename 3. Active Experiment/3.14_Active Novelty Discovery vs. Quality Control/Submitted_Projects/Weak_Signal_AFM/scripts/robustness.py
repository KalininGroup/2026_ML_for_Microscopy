"""Three hard questions about the four checks, on the scans of scripts/threshold_sweep.py (same seeds, 50 measurements).

1. four kinds      How does the closest earlier method do on our artifacts? Ahmed et al., https://arxiv.org/abs/2112.00600
2. weak readings   What if a bad reading has a normal shape? The shape check was written for four kinds of artifact; this is a fifth.
3. varying repeats Does measuring again still help when a repeat never gives exactly the same curve?

The loop in src/novelty.py is used as it is.

    python scripts/robustness.py              # all scans, writes results/robustness.csv
    python scripts/robustness.py --report     # the tables
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import report_threshold
import threshold_sweep
from novelty import ArtifactTwin, CheckedRun, pick_neighbours, run_checked
from sampling import STRATEGIES, GPModel, choose_next, default_features, run_experiment
from simpler_methods import RobustGP
from transfer import TipReplay
from twin import ArrayTwin

FILE = ROOT / "results" / "robustness.csv"
RULE = {"surprise rule, 1.96": 1.96, "surprise rule, 3": 3.0}  # the paper's limit for a surprise, and ours
VARIATION = {"four checks, 5%": 0.05, "four checks, 20%": 0.2, "four checks, 40%": 0.4}
CASES = [("four kinds", method) for method in (*RULE, "four checks")]
CASES += [("weak readings", method) for method in ("no checks", "Student-t", *RULE, "four checks")]
CASES += [("varying repeats", method) for method in VARIATION]
LONE = ("repeats; neighbours differ", "did not repeat", "second reading was an artifact", "no budget left to measure again")


class WeakReadingTwin(ArtifactTwin):
    """Artifacts of a fifth kind: one reading with a normal shape but only 5% to 30% of the current."""

    def measure(self, row, col):
        curve = self.twin.measure(row, col)
        weak = self.rng.random() < self.rate
        self.log.append((int(row), int(col), "weak reading" if weak else None))
        return curve * self.rng.uniform(0.05, 0.3) if weak else curve


def surprise_rule(twin, property_fn, strategy, n_seed=10, budget=40, seed=0, z=1.96):
    """The reaction to a surprise of Ahmed et al. (their section III-C), in our loop and with our model.

    A reading more than z standard deviations from the prediction is a surprise: measure one point next to it. If that is
    a surprise too, keep both, update the model and go on next to it until nothing surprises. If not, throw the first away.
    Two differences from the paper: the point next to it is the nearest free pixel (they take a small random step), and
    our four strategies choose the next place (they always go to the point furthest from all others, our "spread").
    """
    features, coords = default_features(twin.overview(), 11)
    index_of = {(int(r), int(c)): i for i, (r, c) in enumerate(coords)}
    model, rng, total = GPModel(), np.random.default_rng([seed, 1]), n_seed + budget
    idx, values, roles, decisions, used, free = [], [], [], [], [], set(index_of)

    def take(i, role):
        values.append(property_fn(twin.measure(*coords[i])))
        idx.append(int(i)); roles.append(role); decisions.append("normal"); used.append(True)
        free.discard((int(coords[i][0]), int(coords[i][1])))
        return len(idx) - 1

    def predict():
        keep = [k for k, u in enumerate(used) if u]
        model.fit(features[[idx[k] for k in keep]], np.array([values[k] for k in keep]))
        return model.predict(features)

    for i in np.random.default_rng([seed, 0]).choice(len(coords), n_seed, replace=False):
        take(i, "seed")
    while len(idx) < total:
        mean, std = predict()
        surprising = lambda j: abs(values[j] - mean[idx[j]]) > z * std[idx[j]]
        open_ = np.array(sorted(index_of[p] for p in free))
        k, confirmed = take(choose_next(strategy, open_, coords, np.array(idx), mean, std, rng), "chosen"), False
        while (surprising(k) or confirmed) and len(idx) < total:
            near = pick_neighbours((int(coords[idx[k]][0]), int(coords[idx[k]][1])), free)[:1]
            if not near:
                break
            j = take(index_of[near[0]], "neighbour")
            if not surprising(j):
                if not confirmed:
                    decisions[k], used[k] = "artifact", False
                break
            decisions[k] = decisions[j] = "novelty"
            confirmed = True
            mean, std = predict()

    prediction = predict()[0]
    spectra = twin.full_spectra_for_scoring()
    truth = np.array([property_fn(spectra[r, c]) for r, c in coords])
    return CheckedRun(strategy, coords[idx], np.array(values), roles, decisions, [""] * len(idx), np.array(used), coords=coords,
                      prediction=prediction, truth=truth, rmse=float(np.sqrt(np.mean((prediction - truth) ** 2))))


def lone_points(run, artifacts):
    """Real readings whose neighbours did not agree. Without "measure again" all of them would be thrown away."""
    lone = [decision for decision, reason, kind in zip(run.decisions, run.reasons, artifacts) if reason in LONE and kind is None]
    return {"lone_real": len(lone), "lone_lost": lone.count("artifact")}


def trial(job):
    strategy, seed = job
    image, curves, voltage, masks = threshold_sweep.sample()
    band = (voltage >= 1.0) & (voltage <= 1.25)
    prop = lambda curve: float(np.log10(max(curve[band].mean(), 1e-13)))
    settings = dict(n_seed=10, budget=40, seed=seed)
    rows = []
    for question, method in CASES:
        twin = ArrayTwin(image, curves, voltage)
        if method in VARIATION:  # every reading is multiplied by its own random factor; the tip stays healthy
            twin = TipReplay(twin, onset=1, gain=1.0, seed=seed, jitter=VARIATION[method])
        twin = (WeakReadingTwin if question == "weak readings" else ArtifactTwin)(twin, rate=0.05, seed=seed)
        row = {"question": question, "method": method, "strategy": strategy, "seed": seed}
        if method in ("no checks", "Student-t"):
            models = []
            robust = dict(make_model=lambda: models.append(RobustGP(method)) or models[-1]) if method == "Student-t" else {}
            run = run_experiment(twin, prop, strategy, **settings, **robust)
            added = np.array([kind is not None for *_, kind in twin.log])
            out = models[-1].weights < 0.5 if models else np.zeros(len(added), bool)  # as in simpler_methods.py
            row.update(injected=int(added.sum()), caught=int(out[added].sum()), called_new=0, false_alarms=int(out[~added].sum()),
                       lone_real=0, lone_lost=0, extra=0, confirmed=0, map_error=run.rmse[-1] / float(np.std(run.truth)))
        else:
            run = surprise_rule(twin, prop, strategy, **settings, z=RULE[method]) if method in RULE else run_checked(twin, prop, strategy, **settings)
            artifacts = [kind for *_, kind in twin.log]
            counted = threshold_sweep.score(run, artifacts, masks)
            called_new = sum(kind is not None and d == "novelty" for kind, d in zip(artifacts, run.decisions))
            row.update(injected=counted["injected"], caught=counted["caught"], called_new=called_new, false_alarms=counted["false_alarms"],
                       **lone_points(run, artifacts), extra=counted["neighbours"] + counted["repeats"],
                       confirmed=sum(counted[f"confirmed_{name}"] for name in masks), map_error=counted["map_error"])
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------------- the report

def load():
    with FILE.open(newline="") as handle:
        return list(csv.DictReader(handle))


def table(rows):
    """One line per question and method; map errors are paired by seed with the four checks of the same question."""
    total = lambda group, key: sum(int(row[key]) for row in group)
    lines = ["| Question | Method | Artifacts caught | Artifacts called novelty | Real readings thrown away | Real lone points: all / still thrown away | "
             "Region confirmations | Extra measurements per scan | Map error | Against the four checks (± SE) |", "|---|---|---|---|---|---|---|---|---|---|"]
    groups = {case: [row for row in rows if (row["question"], row["method"]) == case] for case in CASES}
    for (question, method), group in groups.items():
        errors = report_threshold.by_seed(group, report_threshold.map_error)
        against = "-"
        if question != "varying repeats" and method != "four checks":
            ours = report_threshold.by_seed(groups[question, "four checks"], report_threshold.map_error)
            against = "{:+.3f} ± {:.3f}".format(*report_threshold.mean_se(errors - ours))
        caught, injected = total(group, "caught"), total(group, "injected")
        lines.append(f"| {question} | {method} | {caught:,} of {injected:,} ({caught / injected:.0%}) | {total(group, 'called_new')} | "
                     f"{total(group, 'false_alarms'):,} of {50 * len(group) - injected:,} | {total(group, 'lone_real')} / {total(group, 'lone_lost')} | "
                     f"{total(group, 'confirmed')} | {total(group, 'extra') / len(group):.1f} | {errors.mean():.3f} | {against} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", action="store_true"); parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.report:
        for title, seeds in (("First seeds (0-19)", threshold_sweep.FIRST_SEEDS), ("Fresh seeds (100-199), the result", threshold_sweep.FRESH_SEEDS)):
            chosen = [row for row in load() if int(row["seed"]) in seeds]
            print(f"\n{title}: {len(chosen) // len(CASES)} scans per line\n\n{table(chosen)}")
            for strategy in STRATEGIES:
                print(f"\n{strategy}\n{table([row for row in chosen if row['strategy'] == strategy])}")
    else:
        seeds = (*threshold_sweep.FIRST_SEEDS, *threshold_sweep.FRESH_SEEDS)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = [row for rows in pool.map(trial, [(s, seed) for s in STRATEGIES for seed in seeds]) for row in rows]
        with FILE.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=results[0], lineterminator="\n")
            writer.writeheader(); writer.writerows(results)
        print(len(results), "rows written to", FILE.name)
