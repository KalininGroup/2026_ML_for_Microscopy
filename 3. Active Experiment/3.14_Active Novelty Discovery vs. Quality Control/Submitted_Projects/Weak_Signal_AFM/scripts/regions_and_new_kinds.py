"""Two tests of our own claims, on the scans of scripts/threshold_sweep.py and on 400 scans with seeds nobody used before.

1. regions     A robust model has a slightly lower map error than our checks. Is that also true inside the three regions we look for?
2. new kinds   We wrote the shape check for four kinds of artifact. How many does it catch of five other kinds?

Also here: our checks and the robust model together. The scan and its decisions stay as they are; only the final map is made with
Student-t weights, with or without full weight for the readings that the checks confirmed. The loop in src/novelty.py is used as it is.

    python scripts/regions_and_new_kinds.py              # all scans, writes results/regions-and-new-kinds.csv
    python scripts/regions_and_new_kinds.py --report     # the tables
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
from novelty import ArtifactTwin, run_checked
from robustness import RULE, WeakReadingTwin, surprise_rule
from sampling import STRATEGIES, default_features, run_experiment
from simpler_methods import RobustGP
from twin import ArrayTwin

FILE = ROOT / "results" / "regions-and-new-kinds.csv"
NEW_KINDS = ("contact lost midway", "gain step", "telegraph", "hum", "leak")
SAME_SEEDS, UNUSED_SEEDS = threshold_sweep.FRESH_SEEDS, range(200, 300)  # the scans of the README, and 400 more
TOGETHER = {"checks + Student-t": False, "checks + Student-t, confirmed kept": True}  # keep the full weight of confirmed readings?


def corrupt_new(curve, kind, rng):
    """Return a copy of `curve` with one artifact of a kind that novelty.check_shape was not written for."""
    if kind not in NEW_KINDS:
        raise ValueError(f"unknown artifact {kind!r}; choose from {NEW_KINDS}")
    curve = np.asarray(curve, dtype=float)
    out, top, n = curve.copy(), np.abs(curve).max(), curve.size
    start = int(rng.integers(int(0.2 * n), int(0.8 * n)))
    if kind == "contact lost midway":  # from here on only the noise is left
        floor = max(np.std(curve[: max(n // 10, 2)]), 1e-6 * top)
        out[start:] = rng.normal(0, floor, n - start)
    elif kind == "gain step":  # the contact gets worse at one moment
        out[start:] *= rng.uniform(0.1, 0.5)
    elif kind == "telegraph":  # the contact flips between two states, 3 to 10 points at a time
        low, at, worse = rng.uniform(0.3, 0.7), 0, False
        while at < n:
            width = int(rng.integers(3, 11))
            if worse:
                out[at : at + width] *= low
            at, worse = at + width, not worse
    elif kind == "hum":  # a wave from the mains
        out += rng.uniform(0.1, 0.3) * top * np.sin(2 * np.pi * rng.uniform(5, 20) * np.arange(n) / n + rng.uniform(0, 2 * np.pi))
    else:  # a leakage current that grows in a straight line
        out += np.linspace(0, rng.uniform(0.5, 2) * top, n)
    return out


class NewKindTwin(ArtifactTwin):
    """ArtifactTwin with the five new kinds, again with the same chance for every measurement."""

    def measure(self, row, col):
        curve = self.twin.measure(row, col)
        kind = NEW_KINDS[self.rng.integers(len(NEW_KINDS))] if self.rng.random() < self.rate else None
        self.log.append((int(row), int(col), kind))
        return curve if kind is None else corrupt_new(curve, kind, self.rng)


TWINS = {"four kinds": ArtifactTwin, "weak readings": WeakReadingTwin, "new kinds": NewKindTwin}
CASES = [(question, method) for question in TWINS
         for method in ("no checks", "Student-t", *(RULE if question == "new kinds" else ()), "four checks", *TOGETHER)]


def errors(prediction, truth, inside):
    """Map error (RMSE) everywhere, inside and outside the regions, all divided by the spread of the whole true map."""
    wrong = (prediction - truth) ** 2 / truth.var()
    return {"map_error": float(np.sqrt(wrong.mean())), "error_inside": float(np.sqrt(wrong[inside].mean())),
            "error_outside": float(np.sqrt(wrong[~inside].mean()))}


def robust_fit(x, y, confirmed):
    """The Student-t model of simpler_methods.py, with full weight for the `confirmed` readings."""
    model = RobustGP("Student-t")
    weigh = model.weigh
    model.weigh = lambda z: np.where(confirmed, 1.0, weigh(z))
    model.fit(x, y)
    return model


def trial(job):
    strategy, seed = job
    image, curves, voltage, masks = threshold_sweep.sample()
    band = (voltage >= 1.0) & (voltage <= 1.25)
    prop = lambda curve: float(np.log10(max(curve[band].mean(), 1e-13)))
    settings = dict(n_seed=10, budget=40, seed=seed)
    features, coords = default_features(image, 11)
    index_of = {(int(r), int(c)): i for i, (r, c) in enumerate(coords)}
    region = np.logical_or.reduce(list(masks.values()))
    inside = region[coords[:, 0], coords[:, 1]]
    rows = []

    def add(question, method, log, out, prediction, truth, confirmed=0):
        """`out`: the readings thrown away, or with less than half of the full weight as in simpler_methods.py."""
        added = np.array([kind is not None for *_, kind in log])
        real = np.array([region[r, c] for r, c, _ in log]) & ~added
        row = {"question": question, "method": method, "strategy": strategy, "seed": seed, "injected": int(added.sum()),
               "caught": int(out[added].sum()), "false_alarms": int(out[~added].sum()), "region_readings": int(real.sum()),
               "lost_in_regions": int(out[real].sum()), "confirmed": confirmed}
        row.update({key: round(value, 7) for key, value in errors(prediction, truth, inside).items()})
        for kind in NEW_KINDS:
            hit = np.array([k == kind for *_, k in log])
            row[f"{kind}: added"], row[f"{kind}: caught"] = int(hit.sum()), int(out[hit].sum())
        rows.append(row)

    for question, make in TWINS.items():
        def fresh():
            return make(ArrayTwin(image, curves, voltage), rate=0.05, seed=seed)

        for method in ("no checks", "Student-t"):
            twin, models = fresh(), []
            robust = dict(make_model=lambda: models.append(RobustGP(method)) or models[-1]) if method == "Student-t" else {}
            run = run_experiment(twin, prop, strategy, **settings, **robust)
            add(question, method, twin.log, models[-1].weights < 0.5 if models else np.zeros(len(twin.log), bool), run.prediction, run.truth)
        for method in (*(RULE if question == "new kinds" else ()), "four checks"):
            twin = fresh()
            run = surprise_rule(twin, prop, strategy, **settings, z=RULE[method]) if method in RULE else run_checked(twin, prop, strategy, **settings)
            counted = threshold_sweep.score(run, [kind for *_, kind in twin.log], masks)
            confirmed = sum(counted[f"confirmed_{name}"] for name in masks)
            thrown = np.array([decision == "artifact" for decision in run.decisions])
            add(question, method, twin.log, thrown, run.prediction, run.truth, confirmed)
        # `run` is now our checked scan: the same measurements and decisions, with another final map.
        at = np.array([index_of[int(r), int(c)] for r, c in run.measured])
        kept, sure = np.flatnonzero(run.used), np.array([decision in ("novelty", "one pixel") for decision in run.decisions])
        for method, keep_confirmed in TOGETHER.items():
            model = robust_fit(features[at[kept]], run.values[kept], sure[kept] & keep_confirmed)
            out = thrown.copy()
            out[kept] |= model.weights < 0.5
            add(question, method, twin.log, out, model.predict(features)[0], run.truth, confirmed)
    return rows


# ---------------------------------------------------------------------------------------------------- the report

def load():
    with FILE.open(newline="") as handle:
        return list(csv.DictReader(handle))


def table(rows, question):
    """One line per method. The map errors are paired by seed with our four checks."""
    total = lambda group, key: sum(int(row[key]) for row in group)
    groups = {method: [row for row in rows if (row["question"], row["method"]) == (question, method)] for asked, method in CASES if asked == question}
    by_seed = lambda method, key: report_threshold.by_seed(groups[method], lambda row: float(row[key]))
    lines = ["| Method | Artifacts caught | Real readings thrown away | of them in the regions | Region confirmations | Error in the regions | "
             "Against the four checks (± SE) | Error outside | Error of the whole map | Against the four checks (± SE) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for method, group in groups.items():
        against = {key: "-" if method == "four checks" else "{:+.3f} ± {:.3f}".format(
            *report_threshold.mean_se(by_seed(method, key) - by_seed("four checks", key))) for key in ("error_inside", "map_error")}
        caught, injected = total(group, "caught"), total(group, "injected")
        lines.append(f"| {method} | {caught:,} of {injected:,} ({caught / injected:.0%}) | {total(group, 'false_alarms'):,} | "
                     f"{total(group, 'lost_in_regions'):,} of {total(group, 'region_readings'):,} | {total(group, 'confirmed')} | "
                     f"{by_seed(method, 'error_inside').mean():.3f} | {against['error_inside']} | {by_seed(method, 'error_outside').mean():.3f} | "
                     f"{by_seed(method, 'map_error').mean():.3f} | {against['map_error']} |")
    return "\n".join(lines)


def kinds_table(rows):
    """How many of each new kind every method caught."""
    lines = ["| Method | " + " | ".join(kind.capitalize() for kind in NEW_KINDS) + " |", "|---|" + "---|" * len(NEW_KINDS)]
    for method in [method for question, method in CASES if question == "new kinds" and method != "no checks"]:
        group = [row for row in rows if (row["question"], row["method"]) == ("new kinds", method)]
        share = [[sum(int(row[f"{kind}: {what}"]) for row in group) for what in ("caught", "added")] for kind in NEW_KINDS]
        lines.append(f"| {method} | " + " | ".join("{} of {}".format(*counts) for counts in share) + " |")
    return "\n".join(lines)


def strategy_table(rows):
    """The error inside the regions, per strategy, with the four kinds of artifact."""
    methods = ("no checks", "Student-t", "four checks")
    lines = ["| Strategy | " + " | ".join(methods) + " |", "|---|---|---|---|"]
    for strategy in STRATEGIES:
        pick = lambda method: [float(r["error_inside"]) for r in rows if (r["question"], r["method"], r["strategy"]) == ("four kinds", method, strategy)]
        lines.append(f"| {strategy} | " + " | ".join(f"{np.mean(pick(method)):.3f}" for method in methods) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", action="store_true"); parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.report:
        for title, seeds in (("The scans of the README (seeds 100-199)", SAME_SEEDS), ("Unused seeds (200-299)", UNUSED_SEEDS)):
            chosen = [row for row in load() if int(row["seed"]) in seeds]
            print(f"\n# {title}: {len(chosen) // len(CASES)} scans per line")
            for question in TWINS:
                print(f"\n{question}\n\n{table(chosen, question)}")
            print(f"\nnew kinds, one by one\n\n{kinds_table(chosen)}\n\nerror in the regions, per strategy\n\n{strategy_table(chosen)}")
    else:
        jobs = [(strategy, seed) for strategy in STRATEGIES for seed in (*SAME_SEEDS, *UNUSED_SEEDS)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = [row for rows in pool.map(trial, jobs) for row in rows]
        with FILE.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=results[0], lineterminator="\n")
            writer.writeheader(); writer.writerows(results)
        print(len(results), "rows written to", FILE.name)
