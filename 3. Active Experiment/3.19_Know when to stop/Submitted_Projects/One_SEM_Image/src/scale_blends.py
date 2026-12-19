"""Audit what any convex average of the available scalar reports could achieve in hindsight."""

from __future__ import annotations

import argparse
import itertools
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Any

from common import DATA, PAPER, dump, read_json, require, sha, table
from field_replay import Dataset
from integrity import references
from scale_limits import FINE, HARD, PIXELS, RANKED, TICKS, observations
from scale_score import load_mask

if TYPE_CHECKING:
    from collections.abc import Sequence

Row = dict[str, Any]

MENUS = ("initial", "add_se", "add_long", "both_additions")
CHARGE = {"low": "initial", "locate": "initial", "both": "add_se", "long": "add_long"}


@dataclass(frozen=True)
class Span:
    """Interval of scalar reports for one condition, in foreground pixels."""

    lo: int
    hi: int
    nearest: int

    def residual(self, reference: int) -> int:
        """Return signed discrepancy of the nearest attainable scalar count."""
        return min(max(reference, self.lo), self.hi) - reference


def group(values: Sequence[int], reference: int, pixels: int) -> Span:
    """Require integer counts and retain the best individual absolute error."""
    require(
        bool(values) and pixels > 0 and all(0 <= x <= pixels for x in [reference, *values]),
        "Invalid count interval",
    )
    return Span(min(values), max(values), min(abs(x - reference) for x in values))


def incompatible(spans: Sequence[Span], pixels: int, delta: int = 0) -> int:
    """Fewest misses possible for the most favourable common area, trace unseen.

    Each reported span expands by the five-point tolerance and an extra possible shift
    of delta percentage points in each condition's true area. Count closed intervals by
    their extreme endpoints. The check is independent of each span's nearest value.
    """
    require(
        bool(spans)
        and pixels > 0
        and delta >= 0
        and all(0 <= r.lo <= r.hi <= pixels for r in spans),
        "Empty or invalid range",
    )
    radius = pixels * (5 + delta)
    bands = [(max(0, 100 * r.lo - radius), min(100 * pixels, 100 * r.hi + radius)) for r in spans]
    max_left, max_right = (
        max(sum(lo <= z[k] <= hi for lo, hi in bands) for z in bands) for k in (0, 1)
    )
    require(max_left == max_right, "Endpoint sweeps disagree")
    return len(spans) - max_left


def evaluate(rows: list[Row], reference: int, pixels: int = PIXELS) -> tuple[Row, dict[str, Span]]:
    """Price a pass separately from minimising error and check the one-addition bound."""
    seen: dict[str, list[int]] = defaultdict(list)
    costs: dict[str, int] = {}
    for r in rows:
        k = CHARGE[r["name"].split("_")[0]]
        seen[k].append(r["count"])
        require(costs.setdefault(k, r["extra_ticks"]) == r["extra_ticks"], "Inconsistent charges")
    require(
        set(seen) == set(MENUS[:3])
        and costs["initial"] == 0
        and min(costs["add_se"], costs["add_long"]) > 0,
        "Incomplete invoice",
    )
    options = {
        "initial": seen["initial"],
        "add_se": seen["initial"] + seen["add_se"],
        "add_long": seen["initial"] + seen["add_long"],
        "both_additions": list(itertools.chain.from_iterable(seen.values())),
    }
    costs["both_additions"] = costs["add_se"] + costs["add_long"]
    spans = {k: group(v, reference, pixels) for k, v in options.items()}
    distance = {k: abs(v.residual(reference)) for k, v in spans.items()}
    floor = distance["both_additions"]
    require(floor == min(distance[k] for k in MENUS[:3]), "Both additions required")
    capable = [k for k in MENUS[:3] if distance[k] * 20 <= pixels]
    cheapest = min(capable, key=lambda k: costs[k]) if capable else "impossible"
    optimal = min(MENUS[:3], key=lambda k: (distance[k], costs[k]))
    output: Row = {
        "truth_count": reference,
        "cheapest_pass": cheapest,
        "extra_us_to_pass": costs[cheapest] / TICKS if capable else None,
        "cheapest_min_error": optimal,
        "extra_us_to_min_error": costs[optimal] / TICKS,
    }
    for key, span in spans.items():
        d = span.residual(reference)
        output.update(
            {
                f"{key}_low": span.lo,
                f"{key}_high": span.hi,
                f"{key}_extra_us": costs[key] / TICKS,
                f"{key}_signed_pp": 100 * d / pixels,
                f"{key}_best_single_pp": 100 * span.nearest / pixels,
                f"{key}_wrong": 20 * abs(d) > pixels,
                f"{key}_wrong_single": 20 * span.nearest > pixels,
            }
        )
    return output, spans


def starter() -> tuple[list[Row], dict[str, str]]:
    """Recover the matched conditions of the three starter specimen folds."""
    path = PAPER / "runs/scale-v1/ledger-starter"
    stamp, results = path / "sealed.json", path / "reports.json"

    active = {e["identifier"]: e for e in read_json(DATA / "episodes.json") if e["standard"]}
    selected = []
    for r in read_json(results):
        name = r["policy"]
        if name not in HARD + RANKED + FINE or r["seed"] != 0:
            continue
        e = active[r["case"]]
        mask = load_mask(path, r["mask"])
        initial = "bse_low"
        extra = {"add_se": ["se_low"], "add_long": ["bse_high"], "initial": []}[
            CHARGE[name.split("_")[0]]
        ]
        views = [initial, *extra]
        prices = [Fraction(str(e["views"][v]["dwell_s"])) * 10**6 * TICKS for v in views]
        require(
            all(a.denominator == 1 for a in prices)
            and r["accepted"]
            and r["requested"] == views
            and r["image_ids"] == [e["views"][v]["file_id"] for v in views]
            and abs(r["cost_proxy"] - sum(prices) * PIXELS / TICKS) < 1e-6
            and r["prediction_fraction"] == mask.mean(),
            "Inconsistent cost or area",
        )
        selected.append(
            {
                "run": "matched",
                "case": r["case"],
                "specimen": e["specimen"],
                "roi": e["roi"],
                "voltage": e["voltage"],
                "name": name,
                "count": int(mask.sum()),
                "initial_ticks": int(prices[0]),
                "extra_ticks": int(sum(prices[1:])),
            }
        )
    require(
        len(selected) == 84
        and {(r["case"], r["name"]) for r in selected}
        == set(itertools.product(active, HARD + RANKED + FINE)),
        "Missing starter decisions",
    )
    return selected, {x.relative_to(PAPER).as_posix(): sha(x) for x in (stamp, results)}


def field_mean(rows: list[Row], key: str) -> float:
    """Average absolute values over settings within each tracing before pooling."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["roi"]].append(abs(r[key]))
    require(len(groups) == 12, "Incomplete fields")
    return fmean(fmean(v) for v in groups.values())


def analyse(selected: list[Row], truth: dict[str, int], *, standard: bool) -> dict[str, list[Row]]:
    """Compare fixed reference and no-reference intervals without changing an issued result."""
    outputs: dict[str, list[Row]] = {
        k: [] for k in ("conditions", "tracings", "bounds", "summary")
    }
    for run in sorted({r["run"] for r in selected}):
        for cohort in ["starter"] if standard else ["all", "above5"]:
            condition: dict[str, list[Row]] = defaultdict(list)
            for x in selected:
                if x["run"] == run and (cohort != "above5" or x["voltage"] > 5000):
                    condition[x["case"]].append(x)
            require(
                len(condition) == {"starter": 12, "all": 121, "above5": 78}[cohort], "Wrong cohort"
            )
            spans: dict[str, dict[str, list[Span]]] = defaultdict(lambda: defaultdict(list))
            counts: dict[str, list[int]] = defaultdict(list)
            base = {"run": run, "cohort": cohort}
            records = []
            for key, options in sorted(condition.items()):
                roi = options[0]["roi"]
                data, by_menu = evaluate(options, truth[roi])
                one = next(z["count"] for z in options if z["name"] == "locate_256")
                counts[roi].append(one)
                for menu, span in by_menu.items():
                    spans[menu][roi].append(span)
                records.append(
                    {
                        **base,
                        "specimen": options[0]["specimen"],
                        "roi": roi,
                        "case": key,
                        "initial_us": options[0]["initial_ticks"] / TICKS,
                        **data,
                    }
                )
            outputs["conditions"].extend(records)
            for field, values in sorted(counts.items()):
                span = group(values, truth[field], PIXELS)
                offset = span.residual(truth[field])
                outputs["tracings"].append(
                    {
                        **base,
                        "roi": field,
                        "conditions": len(values),
                        "min_pct": 100 * span.lo / PIXELS,
                        "max_pct": 100 * span.hi / PIXELS,
                        "reference_pct": 100 * truth[field] / PIXELS,
                        "nearest_blend_signed_pp": 100 * offset / PIXELS,
                        "outside": abs(offset) * 20 > PIXELS,
                    }
                )
            category = Counter(r["cheapest_pass"] for r in records)
            for menu in MENUS:
                bound = {
                    delta: sum(incompatible(seq, PIXELS, delta) for seq in spans[menu].values())
                    for delta in (0, 5)
                }
                for field, seq in sorted(spans[menu].items()):
                    outputs["bounds"].append(
                        {
                            **base,
                            "menu": menu,
                            "roi": field,
                            "n": len(seq),
                            "forced": incompatible(seq, PIXELS),
                            "forced_delta5": incompatible(seq, PIXELS, 5),
                        }
                    )
                missed = sum(r[menu + "_wrong"] for r in records)
                discrete = sum(r[menu + "_wrong_single"] for r in records)
                require(
                    bound[5] <= bound[0] <= missed <= discrete, "Inconsistent oracle lower bounds"
                )
                outputs["summary"].append(
                    {
                        **base,
                        "menu": menu,
                        "n": len(records),
                        "forced": bound[0],
                        "forced_delta5": bound[5],
                        "wrong": missed,
                        "best_single_wrong": discrete,
                        "under": sum(r[menu + "_signed_pp"] < -5 for r in records),
                        "over": sum(r[menu + "_signed_pp"] > 5 for r in records),
                        "area_floor_pp": field_mean(records, menu + "_signed_pp"),
                        "best_single_area_pp": field_mean(records, menu + "_best_single_pp"),
                        "fixed_dwell_us": field_mean(records, "initial_us")
                        + field_mean(records, menu + "_extra_us"),
                        **{"cheapest_pass_" + k: category[k] for k in (*MENUS[:3], "impossible")},
                    }
                )
    return outputs


def run(out: Path, *, matched: bool) -> None:
    """Rebuild the diagnostic from immutable charged reports, masks and the tracing library."""
    require(not out.exists(), "Existing folder or changed analysis")
    cases, inputs = observations(matched=matched)
    trial: list[Row] = []
    if matched:
        trial, extra = starter()
        inputs.update(extra)
    truth = {k: int(r.sum()) for k, r in references(DATA, Dataset(DATA / "starter")).items()}
    output = analyse(cases, truth, standard=False)
    if matched:
        additional = analyse(trial, truth, standard=True)
        for k, values in additional.items():
            output[k].extend(values)
    out.mkdir(parents=True)
    for k, data in output.items():
        table(out / (k + ".csv"), data)
    dump(
        out / "manifest.json",
        {
            "inputs": inputs,
            "pixels": PIXELS,
            "outputs": {f.name: sha(f) for f in out.glob("*.csv")},
        },
    )
    for r in output["summary"]:
        if r["cohort"] != "above5":
            print(
                r["run"],
                r["cohort"],
                r["menu"],
                r["forced"],
                r["wrong"],
                r["best_single_wrong"],
                round(r["area_floor_pp"], 3),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--matched", action="store_true")
    args = cli.parse_args()
    run(args.out, matched=args.matched)
