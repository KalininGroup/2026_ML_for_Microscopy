"""Allocate a fixed number of purchases or reports among four initially observed fields."""

from __future__ import annotations

import argparse
import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Any

import numpy as np
from common import DATA, FOLDS, PAPER, SAMPLES, dump, read_csv, read_json, require, sha, table
from controller import HIGH, LOW, TOLERANCE, Report, dwell
from field_replay import (
    CFG,
    PREDICTIONS,
    Dataset,
    Log,
    Replay,
    calibration,
    check_receipt,
    fold_id,
    train_gate,
)
from integrity import references
from measure import Cached, Estimate, Predictor, expand, key
from observe import check_starter
from random_control import random_summary
from risk import CUES
from scipy.ndimage import gaussian_filter
from score import flatten, iou, masks, summarize
from subset import SourceModels

if TYPE_CHECKING:
    from decision import Policy

ARM = "aloe_pair"
Row = dict[str, Any]


@dataclass(frozen=True)
class Settings:
    """Reranking uses no data from another specimen's test split."""

    cue: str
    task: str
    count: int

    def __post_init__(self) -> None:
        """Reject undeclared priorities and empty reporting rounds."""
        require(self.cue in CUES and self.task in ("purchase", "keep"), "Unknown batch priority")
        require(
            0 <= self.count <= 4 and (self.task == "purchase" or self.count > 0),
            "Invalid field count",
        )

    @property
    def code(self) -> str:
        """Unique score label for the whole three-fold replay."""
        return f"{self.task}_{self.count}_{self.cue}"


@dataclass
class Source:
    """Memoise paid first-view features only. A long BSE never enters this table."""

    estimator: Predictor
    inner: tuple[Predictor, Predictor]
    policy: Policy
    cache: dict[str, tuple[Estimate, dict[str, float]]]

    def initial(
        self, entry: Row, stream: Replay, image: np.ndarray
    ) -> tuple[Estimate, dict[str, float]]:
        """Build the eight fixed cues from the first short image of a fresh replay."""
        roi = f"{entry['roi']}-{key(image)}"
        if roi not in self.cache:
            estimator = SourceModels(self.estimator, *self.inner)
            result = estimator(image)
            feat = result.features
            risk = self.policy.decide({LOW: feat}, dwell(stream), 0.0)
            ratio = stream.available[HIGH] / stream.available[LOW]
            sigma = math.sqrt(ratio) / (2 * math.sqrt(math.pi))
            smooth = self.estimator(
                gaussian_filter(image.astype(np.float32), sigma, mode="reflect")
            )
            require(stream.requested == [LOW], "Smoothing spent a view")
            self.cache[roi] = (
                result,
                {
                    "risk": float(risk["risk_pp"]),
                    "subset": feat["radius_pp"],
                    "sd_pp": feat["sd_pp"],
                    "entropy": feat["entropy"],
                    "sensitivity_pp": feat["sensitivity_pp"],
                    "soft_gap": 100 * abs(feat["soft"] - feat["fraction"]),
                    "weak_contrast": 1 - feat["contrast"],
                    "smoothing": 100 * abs(feat["fraction"] - float(smooth.mask.mean())),
                },
            )
        return self.cache[roi]


def rank(values: dict[str, float], config: Settings) -> tuple[set[str], bool]:
    """Break ties by the fixed field identifier and expose any tie crossing the cut."""
    require(len(values) == 4 and all(math.isfinite(x) for x in values.values()), "Invalid fields")
    sign = -1 if config.task == "purchase" else 1
    order = sorted(values, key=lambda k: (sign * values[k], k))
    k = config.count
    return set(order[:k]), 0 < k < 4 and values[order[k - 1]] == values[order[k]]


def acquire(data: Dataset, entries: list[Row], source: Source, config: Settings, log: Log) -> None:
    """Pay for all low BSE views, decide where to spend, then fetch just those long images."""
    require(
        len(entries) == 4
        and len({e["specimen"] for e in entries}) == 1
        and len({e["roi"] for e in entries}) == 4,
        "Mismatched batch",
    )
    streams = {e["roi"]: Replay(e, data.image) for e in entries}
    require(all(dwell(r)[HIGH] == 10.0 for r in streams.values()), "Unequal high prices")
    first = {}
    for entry in entries:
        stream = streams[entry["roi"]]
        first[entry["roi"]] = source.initial(entry, stream, stream.request(LOW).image)
    priorities = {roi: vals[config.cue] for roi, (_, vals) in first.items()}
    chosen, tie = rank(priorities, config)
    for entry in entries:
        roi = entry["roi"]
        stream = streams[roi]
        low, values = first[roi]
        upgrade = config.task == "purchase" and roi in chosen
        issued = config.task == "purchase" or roi in chosen
        terminal = "accept" if issued else "abstain"
        steps = [
            {
                "view": LOW,
                "cost_proxy": stream.cost,
                "action": HIGH if upgrade else terminal,
                "fraction": float(low.mask.mean()),
            }
        ]
        result = low
        if upgrade:
            result = source.estimator(stream.request(HIGH).image)
            steps.append(
                {
                    "view": HIGH,
                    "cost_proxy": stream.cost,
                    "action": terminal,
                    "fraction": float(result.mask.mean()),
                }
            )
        report = Report(
            result.mask,
            HIGH if upgrade else LOW,
            issued,
            None,
            tuple(stream.requested),
            stream.cost,
            steps,
        )
        rec = log.append(entry, config.code, report)
        rec.update(
            cue=config.cue,
            task=config.task,
            count=config.count,
            priority=priorities[roi],
            initial_risk_pp=values["risk"],
            cutoff_tie=tie,
        )


def replay(out: Path, pool: str, cache: Path, settings: list[Settings]) -> None:
    """Freeze all observations and reporting decisions before any test scoring."""
    check_starter()
    data = Dataset(DATA / "starter")
    require(pool in CFG["pools"] and len(settings) == len(set(settings)) > 0, "Invalid sweep")
    out.mkdir(parents=True, exist_ok=False)
    signed = {g: check_receipt(cache, ARM, pool, g)["index_sha256"] for g in FOLDS}
    for _, train, test in data.folds():
        group = fold_id({e["specimen"] for e in train})
        estimators = {k: Cached(cache, ARM, pool, k) for k in group}
        rows = calibration(data, train, estimators.__getitem__)
        src = Source(
            Cached(cache, ARM, pool, group),
            (estimators[group[0]], estimators[group[1]]),
            train_gate(rows, group),
            {},
        )
        log = Log()
        for config in settings:
            acquire(data, test, src, config, log)
        sub = out / group
        sub.mkdir()
        log.write(sub)
        dump(sub / "calibration.json", rows)
    dump(
        out / "manifest.json",
        {
            "arm": ARM,
            "pool": pool,
            "indexes": signed,
            "policies": [item.code for item in settings],
            "decisions": {f.relative_to(out).as_posix(): sha(f) for f in out.glob("*/*")},
        },
    )


def comparisons(records: list[Row], metrics: list[Row]) -> list[Row]:
    """Use the zero- and four-upgrade controls to enumerate matched costs or coverage."""
    groups = {(r["roi"], r["policy"]): r for r in records}
    result = []
    for item in metrics:
        if item["specimen"] != "macro":
            continue
        task, count, cue = item["policy"].split("_", 2)
        n = int(count)
        by_fold = []
        wrong_by_fold = []
        for specimen in SAMPLES:
            ids = sorted({v["roi"] for v in records if v["specimen"] == specimen})
            scores = []
            failures = []
            for chosen in itertools.combinations(ids, n):
                errors = [
                    groups[r, f"purchase_{4 if task == 'purchase' and r in chosen else 0}_risk"][
                        "error_pp"
                    ]
                    for r in ids
                    if task == "purchase" or r in chosen
                ]
                scores.append(fmean(errors))
                failures.append(sum(e > TOLERANCE for e in errors) / 4)
            by_fold.append(scores)
            wrong_by_fold.append(failures)
        random = random_summary(by_fold, item["mae_pp"])
        bad = random_summary(wrong_by_fold, item["wrong_stop_fraction_of_all"])
        require(
            random["n_assignments"] == bad["n_assignments"] == math.comb(4, n) ** 3,
            "Unexpected allocation count",
        )
        result.append(
            {
                "policy": item["policy"],
                "task": task,
                "count": n,
                "cue": cue,
                "mae_pp": item["mae_pp"],
                "uniform_mae_pp": random["mean"],
                "gain_pp": float(random["mean"] or 0.0) - item["mae_pp"],
                "wrong": item["wrong"],
                "uniform_wrong": float(bad["mean"] or 0.0) * 12,
                "placements": random["n_assignments"],
                "at_least_as_good": random["n_at_least_as_good"],
                "as_good_failures": bad["n_at_least_as_good"],
                "tied_folds": len(
                    {
                        v["specimen"]
                        for v in records
                        if v["policy"] == item["policy"] and v["cutoff_tie"]
                    }
                ),
            }
        )
    return result


def evaluate(root: Path, cache: Path) -> None:
    """Check invoices against public prices. Only this stage reads evaluation references."""
    folder = root / "ledger"
    src = read_json(folder / "manifest.json")
    pool = src["pool"]
    require(
        src["arm"] == ARM
        and pool in CFG["pools"]
        and (len(src["decisions"]) == 9)
        and (
            src["indexes"]
            == {g: check_receipt(cache, ARM, pool, g)["index_sha256"] for g in FOLDS}
        ),
        "Changed decisions",
    )

    ds = Dataset(DATA / "starter")
    refs = references(DATA, ds)
    overlaps: dict[tuple[str, str], float] = {}
    records, trace = [], []
    for name, train, test in ds.folds():
        group = fold_id({e["specimen"] for e in train})
        entries = {e["roi"]: e for e in test}
        qs = read_json(folder / group / "decisions.json")
        storage = masks(folder / group / "masks.npz")
        require(
            len(qs) == len(src["policies"]) * 4
            and {(r["roi"], r["policy"]) for r in qs}
            == set(itertools.product(entries, src["policies"])),
            "Incorrect assignment",
        )
        for r in qs:
            roi = r["roi"]
            im = storage[r["mask"]]
            views = r["requested"]
            require(
                r["specimen"] == name
                and im.mean() == r["prediction_fraction"]
                and views in ([LOW], [LOW, HIGH])
                and views[-1] == r["selected"],
                "Bad mask or fold",
            )
            bill = 0.0
            for i, step in enumerate(r["steps"]):
                bill += entries[roi]["views"][views[i]]["dwell_s"] * 1e6 * 1024**2
                require(step["cost_proxy"] == bill and step["view"] == views[i], "Bad bill")
                trace.append(
                    {"specimen": name, "roi": roi, "policy": r["policy"], "step": i + 1, **step}
                )
            truth = refs[roi]
            if (roi, r["mask"]) not in overlaps:
                overlaps[roi, r["mask"]] = iou(expand(im), truth)
            require(bill == r["cost_proxy"], "Unknown payment")
            reference = float(truth.mean())
            records.append(
                {
                    **{
                        k: r[k]
                        for k in (
                            "specimen",
                            "roi",
                            "policy",
                            "task",
                            "cue",
                            "count",
                            "cutoff_tie",
                            "priority",
                            "initial_risk_pp",
                            "prediction_fraction",
                            "accepted",
                            "selected",
                            "cost_proxy",
                            "mask",
                        )
                    },
                    "requested": ";".join(views),
                    "reference_fraction": reference,
                    "issued_fraction": r["prediction_fraction"] if r["accepted"] else None,
                    "error_pp": abs(reference - r["prediction_fraction"]) * 100,
                    "iou": overlaps[roi, r["mask"]],
                    "simultaneous_us": bill / 1024**2,
                }
            )
    summary = summarize(records, TOLERANCE)
    metrics = flatten(records, summary)
    for r in metrics:
        if r["specimen"] != "macro":
            continue
        task, count, _ = r["policy"].split("_", 2)
        n = int(count)
        price = 0.4 + (n * 2.5 if task == "purchase" else 0)
        require(
            abs(r["mean_us"] - price) < 1e-10
            and r["accepted"] == (12 if task == "purchase" else n * 3),
            "Batch size or price mismatch",
        )
    out = root / "results"
    out.mkdir(exist_ok=False)
    table(out / "metrics.csv", metrics)
    table(out / "roi_results.csv", records)
    table(out / "decision_trace.csv", trace)
    dump(out / "summary.json", {"policies": summary, "tolerance_pp": TOLERANCE})
    if len(summary) > 1:
        matched = comparisons(records, metrics)
        if cache.resolve() == PREDICTIONS.resolve():
            verify_original(pool, matched, metrics)
        table(out / "matched.csv", matched)
    dump(
        out / "manifest.json",
        {
            "ledger": sha(folder / "manifest.json"),
            "pool": pool,
            "outputs": {f.name: sha(f) for f in out.iterdir()},
        },
    )
    for r in metrics:
        if r["specimen"] == "macro" and (
            len(summary) == 1 or r["policy"] in ("purchase_2_risk", "keep_3_risk")
        ):
            print(
                pool,
                r["policy"],
                r["mae_pp"],
                "pp",
                r["accepted"],
                "accepted",
                r["wrong"],
                "wrong",
            )


def verify_original(pool: str, matched: list[Row], metrics: list[Row]) -> None:
    """Require the original calculator's estimates on each named priority and budget."""
    p = PAPER / "study/analysis-v1"
    keep = {
        (r["cue"], int(r["keep"]), r["specimen"]): r
        for r in read_csv(p / "coverage.csv")
        if r["arm"] == ARM and r["pool"] == pool
    }
    high = {
        (r["cue"], int(r["upgrades"])): r
        for r in read_csv(p / "high_budget.csv")
        if r["arm"] == ARM and r["pool"] == pool
    }
    for r in metrics:
        task, k, cue = r["policy"].split("_", 2)
        if r["specimen"] == "macro":
            continue
        if task == "keep":
            original = keep[cue, int(k), r["specimen"]]
            require(int(original["wrong"]) == r["wrong"], "Failures differ")
            target = original["mae_pp"]
        else:
            target = high[cue, int(k)][r["specimen"]]
        require(abs(float(target) - r["mae_pp"]) < 1e-11, "Original batch score changed")
    for item in matched:
        if item["task"] == "purchase":
            c = high[item["cue"], item["count"]]
            require(
                abs(item["uniform_mae_pp"] - float(c["mean"])) < 1e-11, "Random comparator changed"
            )


def sweep() -> list[Settings]:
    """Cross the original eight priorities with every authorised field count."""
    return [
        Settings(c, t, n)
        for c in CUES
        for t in ("purchase", "keep")
        for n in range(0 if t == "purchase" else 1, 5)
    ]


def run(out: Path, pool: str, cache: Path, settings: list[Settings]) -> None:
    """Complete an experiment under the batch information constraint."""
    out.mkdir(parents=True, exist_ok=False)
    replay(out / "ledger", pool, cache, settings)
    evaluate(out, cache)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--pool", choices=CFG["pools"], default="compact")
    cli.add_argument("--cue", choices=CUES, default="risk")
    cli.add_argument("--task", choices=["purchase", "keep"], default="purchase")
    cli.add_argument("--count", type=int, default=2)
    cli.add_argument("--sweep", action="store_true")
    cli.add_argument("--cache", type=Path, default=PREDICTIONS)
    opts = cli.parse_args()
    run(
        opts.out,
        opts.pool,
        opts.cache,
        sweep() if opts.sweep else [Settings(opts.cue, opts.task, opts.count)],
    )
