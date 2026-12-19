"""Price the best possible joint agreement of repeated reports, then check against tracings."""

from __future__ import annotations

import argparse
import hashlib
import itertools
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import fmean
from typing import Any

from common import DATA, PAPER, dump, read_csv, read_json, require, sha, table
from field_replay import Dataset
from integrity import references
from prediction_data import mask_bytes
from scale_intervals import UNIT, Bound, Option, pooled, profile, window

STUDY = PAPER / "study/scale-v1"

PIXELS = 1024**2
TICKS = 10**15
HARD = ("low_256", "both_256", "long_256")
FINE = ("low_512", "both_512", "long_512")
RANKED = ("locate_256",)
DELTA = (0, 10, 25, 50)
Row = dict[str, Any]


def menus(*, matched: bool) -> dict[str, tuple[str, ...]]:
    """Specify estimators available for every field before any comparison of errors."""
    exact = HARD + RANKED + (FINE if matched else ())
    result: dict[str, tuple[str, ...]] = {name: (name,) for name in exact}
    result.update(choose_256=HARD, choose_256_rank=HARD + RANKED)
    if matched:
        result.update(choose_512=FINE, choose_either=HARD + FINE, choose_all=HARD + FINE + RANKED)
    return result


def _price(exposure: Row) -> int:
    """Preserve the exact decimal string of each differently priced acquisition."""
    price = Fraction(str(exposure["dwell_s"])) * 10**6 * TICKS
    require(price.denominator == 1 and price > 0, "Unrepresentable acquisition price")
    return int(price)


def observations(*, matched: bool) -> tuple[list[Row], dict[str, str]]:
    """Build episode options solely from the charged ledgers, binary reports and prices."""
    path = DATA / "episodes.json"

    active = {e["identifier"]: e for e in read_json(path) if not e["standard"]}
    require(
        len(active) == 121 and len({e["roi"] for e in active.values()}) == 12, "Repeated panel"
    )
    folders = (
        {"matched": PAPER / "runs/scale-v1/ledger-stress"}
        if matched
        else {k: STUDY / f"count/{k}-aloe_pair-stress" for k in ("compact", "expanded")}
    )
    sources = {str(path.relative_to(PAPER).as_posix()): sha(path)}
    labels = set(HARD + RANKED + (FINE if matched else ()))
    selected = []
    for run, folder in folders.items():
        reports = folder / "reports.json"
        marker = folder / ("sealed.json" if matched else "proof.json")

        for f in (reports, marker):
            sources[f.relative_to(PAPER).as_posix()] = sha(f)
        found = set()
        for row in read_json(reports):
            name = row["policy"]
            if name not in labels or row["seed"] != 0:
                continue
            case = row["case"]
            e = active[case]
            views = ["bse_low"]
            if name.startswith("both"):
                views.append("se_low")
            if name.startswith("long"):
                views.append("bse_high")
            prices = [_price(e["views"][v]) for v in views]
            require(
                row["accepted"]
                and row["requested"] == views
                and all(row[k] == e[k] for k in ("specimen", "roi", "sem", "voltage"))
                and row["image_ids"] == [e["views"][v]["file_id"] for v in views]
                and abs(row["cost_proxy"] - sum(prices) * PIXELS / TICKS) < 1e-6,
                "Invalid identity, reporting or price",
            )
            digest = row["mask"]
            require(
                len(digest) == 64 and set(digest) <= set("0123456789abcdef"), "Invalid mask ID"
            )
            raw = mask_bytes(folder, digest)
            count = int.from_bytes(raw, "little").bit_count()
            require(
                len(raw) == PIXELS // 8
                and hashlib.sha256(raw).hexdigest() == digest
                and count == row["prediction_fraction"] * PIXELS
                and (case, name) not in found,
                "Mask content, area or identity changed",
            )
            found.add((case, name))
            selected.append(
                {
                    "run": run,
                    "case": case,
                    "specimen": e["specimen"],
                    "roi": e["roi"],
                    "voltage": e["voltage"],
                    "name": name,
                    "count": count,
                    "initial_ticks": prices[0],
                    "extra_ticks": sum(prices[1:]),
                }
            )
        require(found == set(itertools.product(active, labels)), "Unavailable reporting schedule")
    return selected, sources


def _detail(
    rows: list[Row], choices: tuple[str, ...], delta: int, truth: int | None
) -> tuple[Row, Bound, list[Row]]:
    """Find one joint maximum and a cheapest realization per field at every pass count."""
    reports: dict[str, list[Option]] = defaultdict(list)
    costs = {}
    for r in rows:
        if r["name"] in choices:
            key = r["case"]
            costs[key] = r["initial_ticks"]
            reports[key].append(Option(r["count"], r["extra_ticks"], r["name"]))
    keys = sorted(reports)
    cases = [reports[k] for k in keys]
    require(
        all({x.label for x in group} == set(choices) for group in cases), "Unmatched alternatives"
    )
    result = profile(cases, PIXELS, delta, fixed=truth)
    summary = {
        "n": len(keys),
        "passes": result.passes,
        "misses": len(keys) - result.passes,
        "miss_rate": 1 - result.passes / len(keys),
        "centre_pct": 100 * result.centre / (UNIT * PIXELS),
        "initial_us": sum(costs.values()) / TICKS,
        "extra_us": result.spend[-1] / TICKS,
        "extra_ticks": result.spend[-1],
        "max_passes_without_extra": _free(result.spend),
        "lower_pct": None,
        "upper_pct": None,
        "next_span_pp": None,
        "critical_delta_pp": None,
    }
    if len(choices) == 1 and truth is None:
        passes, lo, hi, span, critical = window([x[0].count for x in cases], PIXELS, delta)
        require(passes == result.passes, "Failure of independent sorted-window check")
        summary.update(
            lower_pct=100 * lo / PIXELS,
            upper_pct=100 * hi / PIXELS,
            next_span_pp=100 * span / PIXELS if span is not None else None,
            critical_delta_pp=critical,
        )
    witness: list[Row] = []
    for key, options, method, ok in zip(keys, cases, result.labels, result.passing, strict=True):
        option = next(o for o in options if o.label == method)
        residual = abs(option.count * UNIT - result.centre)
        require((residual <= (50 + delta) * PIXELS) == ok, "Incorrect witness")
        witness.append(
            {
                "case": key,
                "chosen": method,
                "count": option.count,
                "pass": ok,
                "centre_units": result.centre,
                "extra_ticks": option.extra,
            }
        )
    require(
        sum(r["extra_ticks"] for r in witness) == result.spend[-1], "Inconsistent witness price"
    )
    return summary, result, witness


def _free(curve: list[int] | tuple[int, ...]) -> int | None:
    """Return no count if a mandatory fixed purchase makes the zero-extra option infeasible."""
    return max((k for k, v in enumerate(curve) if v == 0), default=None)


def bundle(
    rows: list[Row], *, matched: bool, truth: dict[str, int] | None = None
) -> dict[str, list[Row]]:
    """Produce field-level, pooled and cost-by-required-success reports in a fixed order."""
    options = menus(matched=matched)
    out: dict[str, list[Row]] = {key: [] for key in ("fields", "summary", "curves", "witness")}
    for run in sorted({r["run"] for r in rows}):
        for cohort in ("all", "above5"):
            data = defaultdict(list)
            for x in rows:
                if x["run"] == run and (cohort == "all" or x["voltage"] > 5000):
                    data[x["roi"]].append(x)
            require(len(data) == 12, "Missing traced field")
            for delta in DELTA if truth is None else (0,):
                group = {"run": run, "cohort": cohort, "delta_pp": delta / 10}
                costs: dict[str, list[int]] = {}
                for menu, choices in options.items():
                    head = {**group, "menu": menu}
                    crop = []
                    front = []
                    for roi in sorted(data):
                        field = {**head, "specimen": data[roi][0]["specimen"], "roi": roi}
                        line, curve, examples = _detail(
                            data[roi], choices, delta, None if truth is None else truth[roi]
                        )
                        out["fields"].append({**field, **line})
                        out["witness"].extend({**field, **r} for r in examples)
                        crop.append(line)
                        front.append(curve.spend)
                    joint = pooled(front)
                    costs[menu] = joint
                    n = sum(r["n"] for r in crop)
                    require(
                        n == (121 if cohort == "all" else 78)
                        and len(joint) - 1 == sum(r["passes"] for r in crop),
                        "Incorrect sample count",
                    )
                    base = sum(float(r["initial_us"]) for r in crop)
                    price = joint[-1]
                    out["summary"].append(
                        {
                            **head,
                            "n": n,
                            "passes": len(joint) - 1,
                            "misses": n - len(joint) + 1,
                            "fields_with_misses": sum(r["misses"] > 0 for r in crop),
                            "specimens_with_misses": len(
                                {
                                    k[0]["specimen"]
                                    for k, r in zip(
                                        (data[v] for v in sorted(data)), crop, strict=True
                                    )
                                    if r["misses"] > 0
                                }
                            ),
                            "field_mean_miss_rate": fmean(r["miss_rate"] for r in crop),
                            "max_passes_without_extra": _free(joint),
                            "initial_us": base,
                            "extra_us_at_max": price / TICKS,
                            "mean_us_at_max": (base + price / TICKS) / n,
                        }
                    )
                    out["curves"].extend(
                        {
                            **head,
                            "passes_required": q,
                            "extra_ticks": v,
                            "extra_us": v / TICKS,
                            "mean_us": (base + v / TICKS) / n,
                        }
                        for q, v in enumerate(joint)
                    )
                for a, b in itertools.permutations(options, 2):
                    if set(options[a]) < set(options[b]):
                        require(
                            _dominates(costs[b], costs[a]), "Extra choices raised best-case cost"
                        )
    _check_delta(out["curves"])
    return out


def _dominates(better: list[int], other: list[int]) -> bool:
    """Check that the larger set can always meet the smaller set's price or improve it."""
    return len(better) >= len(other) and all(better[i] <= v for i, v in enumerate(other))


def _check_delta(rows: list[Row]) -> None:
    """Increasing the allowed departures cannot invalidate a previously feasible choice."""
    histories: dict[tuple[str, ...], dict[float, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        histories[row["run"], row["cohort"], row["menu"]][row["delta_pp"]].append(
            row["extra_ticks"]
        )
    for steps in histories.values():
        for earlier, later in itertools.pairwise(sorted(steps)):
            require(_dominates(steps[later], steps[earlier]), "Larger drift worsens cost")


def _reference_checks(floor: Path, out: dict[str, list[Row]]) -> None:
    """Require the reference-constrained optimum to respect every lower bound."""
    for name in ("fields", "curves"):
        keys = ["run", "cohort", "menu", "roi" if name == "fields" else "passes_required"]
        column = "misses" if name == "fields" else "extra_ticks"
        before = {
            tuple(r[k] for k in keys): int(r[column])
            for r in read_csv(floor / (name + ".csv"))
            if float(r["delta_pp"]) == 0
        }
        for row in out[name]:
            value = before[tuple(str(row[k]) for k in keys)]
            require(row[column] >= value, "A known reference beat the lower bound")


def run(destination: Path, *, matched: bool, floor: Path | None) -> None:
    """Seal the unknown-reference bounds before any optional label-dependent analysis."""
    require(not destination.exists(), "Choose new output")
    rows, inputs = observations(matched=matched)
    fixed = None
    if floor is not None:
        proof = read_json(floor / "manifest.json")
        require(
            proof["inputs"] == inputs
            and not proof["labels"]
            and all(sha(floor / k) == h for k, h in proof["outputs"].items()),
            "Altered blind analysis",
        )
        fixed = {
            name: int(x.sum()) for name, x in references(DATA, Dataset(DATA / "starter")).items()
        }
    output = bundle(rows, matched=matched, truth=fixed)
    if floor is not None:
        _reference_checks(floor, output)
        inputs["floor"] = sha(floor / "manifest.json")
    destination.mkdir(parents=True)
    for name, data in output.items():
        table(destination / (name + ".csv"), data)
    dump(
        destination / "manifest.json",
        {
            "inputs": inputs,
            "labels": floor is not None,
            "price_ticks_per_microsecond": TICKS,
            "pixels": PIXELS,
            "unit": UNIT,
            "source": sha(Path(__file__)),
            "outputs": {f.name: sha(f) for f in destination.glob("*.csv")},
        },
    )
    print(len(output["fields"]), "field checks,", len(output["curves"]), "cost rows", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--fixed-after", type=Path)
    cli.add_argument("--matched", action="store_true")
    args = cli.parse_args()
    run(args.out, matched=args.matched, floor=args.fixed_after)
