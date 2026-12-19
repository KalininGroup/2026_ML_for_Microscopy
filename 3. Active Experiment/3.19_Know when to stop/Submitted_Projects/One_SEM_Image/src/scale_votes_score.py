"""Score fixed BSE votes and tied location competitors against the original tracings."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import scale_votes as v
from common import DATA, PAPER, dump, read_csv, read_json, require, sha, table
from field_replay import Dataset
from integrity import references
from scale_centre import decode
from scale_map import CELLS
from scale_slot_data import fold

STUDY = PAPER / "study/scale-v1"
DEFAULT = STUDY / "votes"
ENSEMBLE = ("low256", "low512")
Row = dict[str, Any]


def envelope(voters: list[np.ndarray], trace: int, paid: np.ndarray) -> Row:
    """Find attainable whole-pixel area ranges and sharp unanimity violations.

    Args:
        voters: Boolean whole-pixel masks of the first frame.
        trace: Foreground count of the reference tracing.
        paid: Binary placement after paying for both images.

    Returns:
        Intersection, union, scalar range, passage and paid-area bounds in pixels.
    """
    total = paid.size
    require(
        paid.dtype == bool
        and bool(voters)
        and 0 <= trace <= total
        and all(a.dtype == bool and a.shape == paid.shape for a in voters),
        "Mismatched voter masks",
    )
    lo, hi = np.logical_and.reduce(voters), np.logical_or.reduce(voters)
    counts = [int(a.sum()) for a in voters]
    small, big = min(counts), max(counts)
    minimum, maximum, amount = int(lo.sum()), int(hi.sum()), int(paid.sum())
    lower, upper = max(0, trace - total // 20), min(total, trace + total // 20)
    required = max(0, lower - maximum, minimum - upper)
    exact = max(0, amount - maximum, minimum - amount)
    additions = int((~hi & paid).sum())
    removals = int((lo & ~paid).sum())
    require(
        minimum <= small <= big <= maximum
        and additions + removals >= exact
        and (not lower <= amount <= upper or exact >= required),
        "Infeasible agreement change",
    )
    return {
        "lo": minimum,
        "hi": maximum,
        "scalar_lo": small,
        "scalar_hi": big,
        "scalar_beyond": int(small > upper or big < lower),
        "at_least_one": int(any(lower <= k <= upper for k in counts)),
        "pass_changes": required,
        "beyond": int(required > 0),
        "same_amount_changes": exact,
        "add": additions,
        "remove": removals,
    }


def tie_bounds(codes: np.ndarray, right: np.ndarray, k: int) -> Row:
    """Score a fixed quota with exact lower, random and favourable cutoff ties."""
    require(
        codes.shape == right.shape
        and right.dtype == bool
        and codes.ndim == 1
        and codes.dtype == np.uint8
        and np.all(codes <= 2),
        "Invalid ranked choices",
    )
    fixed = codes == 1
    tied = codes == 2
    n = int(tied.sum())
    t = int(np.count_nonzero(tied & right))
    need = k - int(fixed.sum())
    strict = int(np.count_nonzero(fixed & right))
    require(0 <= need <= n, "Invalid cutoff quota")
    return {
        "ties": n,
        "needed": need,
        "strict_correct": strict,
        "tied_correct": t,
        "worst": strict + max(0, need + t - n),
        "expected": strict + (need * t / n if n else 0.0),
        "best": strict + min(need, t),
    }


def place(
    region: np.ndarray, flips: np.ndarray, correct: np.ndarray, coded: np.ndarray
) -> tuple[Row, list[Row]]:
    """Compare the same number of location changes inside one unanimous set."""
    right = correct[region]
    actual = flips[region]
    n = len(right)
    k, m = int(actual.sum()), int(right.sum())
    observed = int(np.count_nonzero(actual & right))
    bound = min(k, m)
    ranks = [
        {"ranking": name, **tie_bounds(c[region], right, k)}
        for name, c in zip(v.SCORES, coded, strict=True)
    ]
    best = max(r["best"] for r in ranks)
    pick = next(r for r in ranks if r["ranking"] == "mean")
    require(
        bound >= max(best, observed)
        and all(0 <= r["worst"] <= r["expected"] <= r["best"] for r in ranks),
        "Inconsistent ranks",
    )
    return {
        "size": n,
        "quota": k,
        "right": m,
        "movable": int(0 < k < n),
        "correct": observed,
        "uniform": (k * m / n if n else 0.0),
        "mean_rank": pick["expected"],
        "mean_tie": pick["best"],
        "best_expected": max(r["expected"] for r in ranks),
        "best": best,
        "ceiling": bound,
        "winners": ";".join(r["ranking"] for r in ranks if r["best"] == best),
    }, ranks


def score_one(
    e: Row,
    terminal: str,
    hard: dict[str, np.ndarray],
    bits: np.ndarray,
    truth: np.ndarray,
    order: Row,
) -> tuple[Row, list[Row], list[Row]]:
    """Audit the original user-facing decisions without choosing a policy per case."""
    votes = [hard[k] for k in v.NAMES]
    pair = [hard[k] for k in ENSEMBLE]
    paid = hard[terminal]
    common = np.logical_and.reduce(votes)
    union = np.logical_or.reduce(votes)
    require(
        all(not (common & ~a).any() and not (a & ~union).any() for a in pair),
        "Ensemble violates unanimity",
    )
    traced = int(truth.sum())
    amount = int(paid.sum())
    first = sum(int(a.sum()) for a in pair) // 2
    ask = bool(int(order["purchased"]))
    accepted = bool(int(order["issued"]))
    require(
        2 * first == sum(int(order[f"initial{n}"]) for n in v.SIDES)
        and 2 * (amount if ask else first) == sum(int(order[f"final{n}"]) for n in v.SIDES),
        "Different reported amount",
    )
    one = abs(first - traced) > CELLS // 20
    two = abs(amount - traced) > CELLS // 20
    key = {"case": e["identifier"], "terminal": terminal}
    result = {
        **key,
        "roi": e["roi"],
        "specimen": e["specimen"],
        "starter": e["standard"],
        "sem": e["sem"],
        "voltage": e["voltage"],
        "fold": fold(e),
        "asked": int(ask),
        "issued": int(accepted),
        "reason": order["reason"],
        "first": first,
        "paid": amount,
        "trace": traced,
        "first_miss": int(one),
        "paid_miss": int(two),
        "fixed": int(one and not two),
        "new": int(two and not one),
        "low256_miss": int(abs(traced - int(pair[0].sum())) > CELLS // 20),
        "low512_miss": int(abs(traced - int(pair[1].sum())) > CELLS // 20),
    }
    for prefix, masks in (("six", votes), ("two", pair)):
        result.update(
            {prefix + "_" + name: value for name, value in envelope(masks, traced, paid).items()}
        )
    require(
        result["six_pass_changes"] <= result["two_pass_changes"],
        "Wider voter range cannot require more changes",
    )
    pools = []
    scores: list[Row] = []
    for direction, region, flips, correct in (
        ("addition", ~union, paid, truth),
        ("removal", common, ~paid, ~truth),
    ):
        change, rank = place(region, flips, correct, bits)
        pools.append({**key, "direction": direction, **change})
        scores.extend({**key, "direction": direction, **r} for r in rank)
    require(
        pools[0]["quota"] == result["six_add"] and pools[1]["quota"] == result["six_remove"],
        "Moved quota",
    )
    tp = int((paid & truth).sum())
    result["tp"] = tp
    result["iou"] = tp / (amount + traced - tp)
    for name in (
        "movable",
        "correct",
        "uniform",
        "mean_rank",
        "mean_tie",
        "best_expected",
        "best",
        "ceiling",
    ):
        result[name] = sum(r[name] for r in pools)
    for name in ("uniform", "mean_rank", "best", "ceiling"):
        gain = result["correct"] - result[name]
        alt_tp = tp - gain
        require(
            0 <= alt_tp <= min(amount, traced), "Counterfactual placement exceeds attainable TP"
        )
        result["gain_" + name] = gain
        if name in ("best", "ceiling"):
            result[name + "_iou"] = alt_tp / (amount + traced - alt_tp)
    return result, pools, scores


def collect(source: Path) -> tuple[list[Row], list[Row], list[Row]]:
    """Bind the no-tracing packet to both pre-existing deposits and the reference areas."""
    seal = read_json(source / "sealed.json")
    require(seal["rankings"] == list(v.SCORES), "Unverified votes")

    cases = {e["identifier"]: e for e in read_json(DATA / "episodes.json")}
    records = read_csv(source / "index.csv")
    require(
        len(records) == len(cases) == seal["count"] == 133
        and {r["case"] for r in records} == cases.keys(),
        "Invalid case coverage",
    )
    refs = references(DATA, Dataset(DATA / "starter"))

    orders = {
        (r["case"], r["terminal"]): r
        for r in read_csv(v.CONTROL / "actions.csv")
        if (r["terminal"], r["rule"]) in {("both", "conflict"), ("se", "extended")}
    }
    original = {r["case"]: r for r in read_csv(v.CENTRES / "index.csv") if r["path"] == "both"}
    results = []
    changes = []
    rankings = []
    for j, item in enumerate(records):
        key = item["case"]
        e = cases[key]
        path = source / "votes" / item["file"]
        require(path.name == item["file"] and item["fold"] == fold(e), "Bad input")

        hard, code = v.decode(path.read_bytes())
        require(all(int(a.sum()) == int(item[k]) for k, a in hard.items()), "Count drift")
        target = v.CENTRES / "masks" / original[key]["file"]
        require(
            np.array_equal(hard["both"], decode(target.read_bytes())["pooled"]),
            "Changed paid pooled mask",
        )

        for terminal, bits in zip(v.PAID, code, strict=True):
            raw, parts, detail = score_one(
                e, terminal, hard, bits, refs[e["roi"]], orders[key, terminal]
            )
            results.append(raw)
            changes.extend(parts)
            rankings.extend(detail)
        if (j + 1) % 25 == 0:
            print("Checked", j + 1, "trials", flush=True)
    return results, changes, rankings


def summarise(panel: list[Row]) -> Row:
    """Keep the original pixel sums, the field-balanced changes and the worst omission."""
    fields: dict[str, list[Row]] = defaultdict(list)
    for r in panel:
        fields[r["roi"]].append(r)
    result: Row = {"cases": len(panel), "fields": len(fields)}
    for name in (
        "first_miss",
        "paid_miss",
        "fixed",
        "new",
        "low256_miss",
        "low512_miss",
        "two_at_least_one",
        "six_at_least_one",
        "two_scalar_beyond",
        "six_scalar_beyond",
        "six_beyond",
        "two_beyond",
        "six_pass_changes",
        "six_same_amount_changes",
        "six_add",
        "six_remove",
        "movable",
        "correct",
        "uniform",
        "mean_rank",
        "best",
        "ceiling",
        "gain_best",
        "gain_mean_rank",
        "gain_uniform",
    ):
        result[name] = sum(r[name] for r in panel)
    for name in ("best", "mean_rank", "uniform"):
        gains = [r["gain_" + name] for r in panel]
        result[name + "_wins"] = sum(x > 0 for x in gains)
        result[name + "_losses"] = sum(x < 0 for x in gains)
        result[name + "_drop_largest"] = sum(gains) - max(gains) if len(gains) > 1 else None
        result[name + "_field_gain"] = (
            fmean(fmean(r["gain_" + name] for r in rows) for rows in fields.values())
            if fields
            else None
        )
    return result


def summaries(rows: list[Row]) -> list[Row]:
    """Report each decision set separately, including zero-sized sets."""
    results = []
    for starter, cohort in ((True, "starter"), (False, "stress")):
        for terminal in v.PAID:
            data = [r for r in rows if r["starter"] == starter and r["terminal"] == terminal]
            for specimen in ("all", *sorted({r["specimen"] for r in data})):
                panel = [r for r in data if specimen == "all" or r["specimen"] == specimen]
                groups = {
                    "all": panel,
                    "requested": [r for r in panel if r["asked"]],
                    "issued": [r for r in panel if r["asked"] and r["issued"]],
                    "rescued": [r for r in panel if r["asked"] and r["fixed"]],
                    "issued_rescue": [
                        r for r in panel if r["asked"] and r["fixed"] and r["issued"]
                    ],
                    "declined": [r for r in panel if not r["asked"]],
                    "additional_repairs": [r for r in panel if not r["asked"] and r["fixed"]],
                }
                for name, group in groups.items():
                    results.append(
                        {
                            "cohort": cohort,
                            "terminal": terminal,
                            "specimen": specimen,
                            "group": name,
                            **summarise(group),
                        }
                    )
    return results


def run(source: Path, out: Path) -> None:
    """Score only the sealed envelopes and rank memberships. No new mask is selected."""
    require(not out.exists(), "Expected new vote scoring folder")
    rows, pools, ranks = collect(source)
    require((len(rows), len(pools), len(ranks)) == (266, 532, 5852), "Missing choices")
    out.mkdir(parents=True)
    table(out / "cases.csv", rows)
    table(out / "pools.csv", pools)
    table(out / "rankings.csv", ranks)
    table(out / "summary.csv", summaries(rows))
    dump(
        out / "manifest.json",
        {
            "inputs": sha(source / "sealed.json"),
            "traces": sha(DATA / "masks.npy"),
            "outputs": {
                f: sha(out / f) for f in ("cases.csv", "pools.csv", "rankings.csv", "summary.csv")
            },
        },
    )
    print("Verified", len(rows), "payments and", len(ranks), "quota-preserving rankings")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=v.OUTPUT)
    cli.add_argument("--out", type=Path, default=DEFAULT)
    args = cli.parse_args()
    run(args.source, args.out)
