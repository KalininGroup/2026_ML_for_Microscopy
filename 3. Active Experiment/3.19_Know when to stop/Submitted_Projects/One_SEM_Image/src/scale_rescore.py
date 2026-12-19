"""Rescore the fixed schedules under two explicit, independent tracing perturbations."""

from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, PAPER, dump, read_csv, require, sha, table
from field_replay import Dataset
from integrity import references
from scale_score import load_mask
from scale_stability import (
    Field,
    Objective,
    boundary,
    close_label,
    crossing,
    field,
    first_tie,
    hostile,
    pick,
)

N = 1024**2
STUDY = PAPER / "study"
SCALE = STUDY / "scale-v1"
PAIRS = STUDY / "scale-tail/pair-effects.csv"


Row = dict[str, Any]
Series = dict[str, dict[str, int]]
SINGLE = "low_512"
FUSION = "both_256"


def pp(f: Fraction | int) -> float:
    """Convert a count in delivered pixels to percentage points."""
    return float(100 * f / N)


def mask_witness(
    t: np.ndarray, a: np.ndarray, b: np.ndarray, pos: np.ndarray, neg: np.ndarray
) -> Fraction:
    """Recount the actual perturbed trace and check the promised area and location."""
    edge = boundary(t)
    ids = np.concatenate([pos, neg])
    require(
        len(pos) == len(neg) and len(ids) == len(np.unique(ids)) and edge.flat[ids].all(),
        "Invalid exchange",
    )
    require(t.flat[neg].all() and not t.flat[pos].any(), "Incorrect foreground membership")
    z = t.copy()
    z.flat[pos] = True
    z.flat[neg] = False
    require(z.sum() == t.sum(), "Changed area")

    def iou(m: np.ndarray) -> Fraction:
        """Compute exact overlap with the candidate tracing."""
        return Fraction(int((m & z).sum()), int((m | z).sum()))

    return iou(a) - iou(b)


def mask_sensitivity(
    out: Path, refs: dict[str, np.ndarray], masks: dict[str, dict[str, np.ndarray]]
) -> Row:
    """Export the exact first overlap reversal and an actual set of changed positions."""
    groups = {key: field(t, masks[key][SINGLE], masks[key][FUSION]) for key, t in refs.items()}
    cap, winners, gaps = first_tie(groups, 1024)
    require(cap is not None and cap > 0 and gaps[-2] < 0 <= gaps[-1], "No reversal inside search")
    assert cap is not None

    def ideal(t: Field, k: int) -> Fraction:
        """Evaluate the overlap difference for a proposed allocation of tracing edits."""
        a = min(t.ta + k, t.qa // 2)
        b = max(0, t.tb - k)
        return Fraction(a, t.qa - a) - Fraction(b, t.qb - b)

    curve: list[Row] = []
    for k, g in enumerate(gaps):
        bound = sum((ideal(t, k) for t in groups.values()), Fraction(0)) / len(groups)
        require(bound >= g, "Inconsistent bound")
        curve.append(
            {
                "cap": k,
                "ideal_upper_pp": float(bound * 100),
                "sharp_pp": float(g * 100),
                "sharp_fraction": str(g),
            }
        )
    table(out / "envelope.csv", curve)
    swaps = []
    fields = []
    for key, w in winners.items():
        f = groups[key]
        add = pick(f.add, w.exchanges, w.common_add)
        remove = pick(f.remove, w.exchanges, w.common_remove)
        gap = mask_witness(refs[key], masks[key][SINGLE], masks[key][FUSION], add, remove)
        require(gap == w.gap, "Gap disagrees with witness")
        fields.append(
            {
                "roi": key,
                "add_capacity": len(f.add.favoured),
                "remove_capacity": len(f.remove.favoured),
                "exchanges": w.exchanges,
                "observed_pp": float(f.best(0).gap * 100),
                "changed_pp": float(gap * 100),
            }
        )
        for i, j in zip(add, remove, strict=True):
            swaps.append(
                {
                    "roi": key,
                    "add_y": int(i) // 1024,
                    "add_x": int(i) % 1024,
                    "remove_y": int(j) // 1024,
                    "remove_x": int(j) % 1024,
                }
            )
    table(out / "boundary.csv", fields)
    table(out / "coordinates.csv", swaps)
    return {
        "observed_pp": float(100 * gaps[0]),
        "first_ideal": next(x["cap"] for x in curve if x["ideal_upper_pp"] >= 0),
        "first_sharp": cap,
        "predecessor_pp": float(100 * gaps[-2]),
        "changed_pp": float(100 * gaps[-1]),
        "total_swaps": len(swaps),
        "changed_per_field_max": cap * 2,
    }


def collect(
    cohort: str, refs: dict[str, np.ndarray], masks: dict[str, dict[str, np.ndarray]]
) -> tuple[Series, dict[str, str]]:
    """Bind the issued areas and scores to the actual starter or repeat ledger."""
    rows = read_csv(SCALE / cohort / "fields.csv")
    cells: Series = defaultdict(dict)
    names: dict[str, str] = {}
    for r in rows:
        key, pol, roi = r["case"], r["policy"], r["roi"]
        if pol not in {SINGLE, FUSION, "low_256"} or r["seed"] != "0":
            continue
        require(names.setdefault(key, roi) == roi and pol not in cells[key], "Duplicate report")
        a = load_mask(PAPER / "runs/scale-v1" / ("ledger-" + cohort), r["mask"])
        t = refs[roi]
        n = int(a.sum())
        require(
            float(r["prediction_fraction"]) == n / N
            and float(r["reference_fraction"]) == int(t.sum()) / N,
            "Area drift",
        )
        require(
            abs(float(r["iou"]) - int((a & t).sum()) / int((a | t).sum())) < 1e-12, "IoU drift"
        )
        if cohort == "starter":
            masks[roi][pol] = a
        cells[key][pol] = n
    require(
        len(cells) == (12 if cohort == "starter" else 121)
        and all(len(v) == 3 for v in cells.values()),
        "Missing report",
    )
    return cells, names


def gaps(cells: Series, names: dict[str, str], *, starter: bool) -> Objective:
    """Keep the original positive direction for each measurement advantage."""
    obj: Objective = defaultdict(list)
    for key, v in cells.items():
        pair = (v[FUSION], v[SINGLE]) if starter else (v[SINGLE], v[FUSION])
        obj[names[key]].append((pair,))
    return obj


def voltage_objectives(cells: Series, names: dict[str, str]) -> dict[str, Objective]:
    """Pair the same field and microscope at both voltages and share the same tracing."""
    keys = {
        (r["roi"], r["sem"], int(r["voltage"])): r["case"]
        for r in read_csv(SCALE / "stress" / "fields.csv")
        if r["policy"] == SINGLE and r["seed"] == "0"
    }
    pairs = read_csv(PAIRS)
    require(
        len(keys) == 121 and len({(r["roi"], r["sem"]) for r in pairs}) == len(pairs) == 41,
        "Unpaired settings",
    )
    results: dict[str, Objective] = {s: defaultdict(list) for s in ["5kV", "20kV", "swing"]}
    for r in pairs:
        roi, sem = r["roi"], r["sem"]
        a, b = [keys[roi, sem, v] for v in (5000, 20000)]
        require(roi == names[a] == names[b], "Tracing mismatch")
        e = (cells[a][SINGLE], cells[a][FUSION])
        high = (cells[b][FUSION], cells[b][SINGLE])
        results["5kV"][roi].append((e,))
        results["20kV"][roi].append((high,))
        results["swing"][roi].append((e, high))
    return results


def contrast_report(
    out: Path, counts: dict[str, int], objectives: dict[str, Objective]
) -> list[Row]:
    """Save exact jointly minimised margins and one choice of counts for each claim."""
    summaries = []
    choices: list[Row] = []
    for name, obj in objectives.items():
        initial = hostile(counts, obj, N, 0)[0]
        require(initial > 0, "Wrong direction")
        limit = crossing(counts, obj, N)
        cap = limit if limit is not None else N
        before = hostile(counts, obj, N, cap - 1)[0]
        after, w = hostile(counts, obj, N, cap)
        require(before > 0 and (after <= 0) == (limit is not None), "Unverified threshold")
        summaries.append(
            {
                "effect": name,
                "observed_pp": pp(initial),
                "first_pixels": limit,
                "first_pp": None if limit is None else pp(limit),
                "preceding_pp": pp(before),
                "minimum_pp": pp(after),
                "preceding_exact": str(before),
                "minimum_exact": str(after),
            }
        )
        choices.extend(
            {
                "effect": name,
                "roi": k,
                "recorded": counts[k],
                "adverse": u,
                "change": u - counts[k],
            }
            for k, u in w.items()
        )
    table(out / "area.csv", summaries)
    table(out / "area-witnesses.csv", choices)
    return summaries


def proximity(
    out: Path,
    counts: dict[str, int],
    starter: Series,
    names: dict[str, str],
    stress: Series,
    ids: dict[str, str],
) -> dict[str, Row]:
    """Find the smallest change that affects each of four all-or-none statements."""
    rows: list[Row] = []

    def record(label: str, key: str, roi: str, twice: int, *, to_pass: bool = False) -> None:
        """Record the nearest feasible reference area that changes the tolerance outcome.

        Args:
            label: Comparison rule.
            key: Acquisition identifier.
            roi: Field sharing the tracing.
            twice: Twice the foreground count, to represent half-pixel estimates exactly.
            to_pass: Search for a passing tracing instead of a failing one.

        Raises:
            ValueError: The original result already has the requested status.
        """
        q = counts[roi]
        n = close_label(q, twice, N, to_pass=to_pass)
        require(n is not None and n != q, "Wrong original tolerance status")
        assert n is not None
        rows.append(
            {
                "rule": label,
                "case": key,
                "roi": roi,
                "traced": q,
                "twice_estimate": twice,
                "initial_pp": pp(Fraction(abs(2 * q - twice), 2)),
                "adverse": n,
                "radius": abs(n - q),
                "radius_pp": pp(abs(n - q)),
            }
        )

    for key, v in starter.items():
        for pol in (SINGLE, FUSION):
            record(pol, key, names[key], 2 * v[pol])
        record("midpoint", key, names[key], v[SINGLE] + v["low_256"])
    warnings = set()
    for r in read_csv(SCALE / "stop-stress" / "fields.csv"):
        if r["policy"] != "conflict_selective":
            continue
        key = r["case"]
        v = stress[key]
        warn = 10 * abs(v[SINGLE] - v["low_256"]) > N
        require(warn == (r["purchase"] == "True"), "Conflict mismatch")
        if warn:
            require(key not in warnings, "Duplicate alarm")
            warnings.add(key)
            record("early_warning", key, ids[key], v[SINGLE] + v["low_256"], to_pass=True)
    require(len(warnings) == 15 and len(rows) == 51, "Bad counts")
    table(out / "tolerance.csv", rows)
    return {
        k: min((r for r in rows if r["rule"] == k), key=lambda r: r["radius"])
        for k in sorted({r["rule"] for r in rows})
    }


def run(out: Path) -> Row:
    """Run the two rescoring tests with immutable inputs and separate witnesses."""
    refs = references(DATA, Dataset(DATA / "starter"))
    counts = {k: int(t.sum()) for k, t in refs.items()}
    masks: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    cases, names = collect("starter", refs, masks)
    stress, ids = collect("stress", refs, masks)
    objectives = {
        "starter": gaps(cases, names, starter=True),
        "stress": gaps(stress, ids, starter=False),
        **voltage_objectives(stress, ids),
    }
    out.mkdir(parents=True, exist_ok=False)
    sources = [
        Path(__file__),
        PAPER / "src/scale_stability.py",
        PAIRS,
        DATA / "masks.npy",
        *(SCALE / c / "fields.csv" for c in ("starter", "stress", "stop-stress")),
    ]
    result = {
        "boundary": mask_sensitivity(out, refs, masks),
        "area": contrast_report(out, counts, objectives),
        "tolerance": proximity(out, counts, cases, names, stress, ids),
        "inputs": {f.resolve().relative_to(PAPER).as_posix(): sha(f) for f in sources},
        "outputs": {f.name: sha(f) for f in out.glob("*.csv")},
    }
    dump(out / "manifest.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    print(run(parser.parse_args().out)["boundary"])
