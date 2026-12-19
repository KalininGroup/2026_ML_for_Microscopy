"""Test the fixed hypotheses for training-slot substitutions and expose negative cases."""

from __future__ import annotations

import argparse
import itertools
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

import scale_slot_data as sd
import scale_slots as sl
from common import SAMPLES, dump, read_csv, read_json, require, sha, table
from scale_slot_score import DEFAULT

Row = dict[str, Any]
Triple = dict[tuple[int, int, str], Row]


def contrasts(arms: Triple) -> Row:
    """Compare training at 5 versus 10 and 20, and compare the two exposures at each grid.

    The first index denotes training voltage in the long BSE position, the second
    the test voltage. Each input must have the same cohort and area units.
    """

    def mean(a: int, v: int, option: str = "low") -> float:
        """Read the mean for one training library and acquisition option."""
        return float(arms[a, v, option]["mae"])

    def wrong(a: int, v: int, option: str = "low") -> int:
        """Read the number of incorrect reports for one library and acquisition option."""
        return int(arms[a, v, option]["wrong"])

    first = mean(5, 5)
    vs10 = mean(10, 5) - first
    vs20 = mean(20, 5) - first
    high = mean(20, 20) - mean(5, 20)
    grant10 = mean(10, 5) - mean(10, 5, "both")
    grant5 = first - mean(5, 5, "both")
    under = wrong(5, 5) <= min(wrong(10, 5), wrong(20, 5))
    return {
        "gain5_vs10": vs10,
        "gain5_vs20": vs20,
        "gain20_vs20": high,
        "interaction": vs20 - high,
        "saves_vs10": wrong(10, 5) - wrong(5, 5),
        "saves_vs20": wrong(20, 5) - wrong(5, 5),
        "mae_directions": min(vs10, vs20, vs20 - high) > 0,
        "passes": min(vs10, vs20, vs20 - high) > 0 and under,
        "own_voltage": vs20 > 0 > high,
        "gain_se_before": grant10,
        "gain_se_after": grant5,
        "gain_se_20": mean(20, 5) - mean(20, 5, "both"),
        "reduction_in_se_gain": grant10 - grant5,
        "saves_se_before": wrong(10, 5) - wrong(10, 5, "both"),
        "saves_se_after": wrong(5, 5) - wrong(5, 5, "both"),
        "better_than_original_both": mean(10, 5, "both") - first,
        "saves_vs_original_both": wrong(10, 5, "both") - wrong(5, 5),
        "replaces_original_both": first <= mean(10, 5, "both")
        and wrong(5, 5) <= wrong(10, 5, "both"),
    }


def diagnostics(index: dict[tuple[str, int, str, int], Triple]) -> list[Row]:
    """Record all specimen, instrument, deletion and seed estimates including exceptions."""
    return [
        {"group": g, "side": s, "specimen": name, "seed": k, **contrasts(t)}
        for (g, s, name, k), t in sorted(index.items())
    ]


def build_index(summary: list[Row]) -> dict[tuple[str, int, str, int], Triple]:
    """Recognise only matched cohort pairs in the supplied summaries."""
    out: dict[tuple[str, int, str, int], Triple] = defaultdict(dict)
    for r in summary:
        name = r["group"]
        prefix = name.rstrip("520")
        if not prefix.startswith(("pair", "longmatch", "source", "minus", "common", "only")):
            continue
        voltage = int(name[len(prefix) :])
        key = (prefix.rstrip("_"), int(r["side"]), r["specimen"], int(r["seed"]))
        arm = (int(r["train_kv"]), voltage, r["action"])
        require(arm not in out[key] and int(r["n"]) > 0, "Duplicate or empty summary")
        out[key][arm] = r
    expected = set(itertools.product((5, 10, 20), (5, 20), sd.ROUTES))
    require(out and all(set(t) == expected for t in out.values()), "Incomplete pair summaries")
    return out


def pair_effects(rows: list[Row], pairs: list[tuple[Row, Row]]) -> list[Row]:
    """Compute contrast signs separately within each physical field and microscope."""
    cases = {e["identifier"] for match in pairs for e in match}
    selected: dict[tuple[str, str, int, int], Triple] = defaultdict(dict)
    for r in rows:
        if r["case"] not in cases:
            continue
        key = (r["roi"], r["sem"], int(r["side"]), int(r["seed"]))
        arm = (int(r["train_kv"]), int(r["test_kv"]), r["action"])
        require(arm not in selected[key], "Duplicate individual observation")
        selected[key][arm] = {"mae": r["error_pp"], "wrong": r["wrong"]}
    require(len(selected) == len(pairs) * 8, "Unpaired predictions")
    return [
        {"roi": roi, "sem": sem, "side": side, "seed": seed, **contrasts(v)}
        for (roi, sem, side, seed), v in sorted(selected.items())
    ]


def check_effects(means: list[Row], effects: list[Row]) -> None:
    """The averages of differences and differences of averages must agree exactly here."""
    for r in means:
        if r["group"] != "pair" or r["specimen"] != "macro":
            continue
        sub = [d for d in effects if d["side"] == r["side"] and d["seed"] == r["seed"]]
        rois = {d["roi"] for d in sub}
        require(len(rois) == 12 and len(sub) == 29, "Lost field or setting pair")
        for key in (
            "gain5_vs10",
            "gain5_vs20",
            "interaction",
            "gain_se_before",
            "gain_se_after",
            "reduction_in_se_gain",
            "better_than_original_both",
        ):
            reconstructed = fmean(fmean(x[key] for x in sub if x["roi"] == f) for f in rois)
            require(
                math.isclose(r[key], reconstructed, rel_tol=0, abs_tol=1e-12),
                "Wrong field weights",
            )
        for key in ("saves_vs10", "saves_vs20", "saves_vs_original_both"):
            require(r[key] == sum(d[key] for d in sub), "Miss count mismatch")


def grid_changes(summary: list[Row]) -> list[Row]:
    """Hold the training library and exposure fixed, then compare the two model grids."""
    look: dict[tuple[str, str, str, str, str], dict[int, Row]] = defaultdict(dict)
    for r in summary:
        key = (r["group"], r["specimen"], r["pool"], r["action"], r["seed"])
        side = int(r["side"])
        require(side not in look[key], "Duplicate grid")
        look[key][side] = r
    result = []
    for (group, name, pool, option, seed), arms in sorted(look.items()):
        low, high = arms[256], arms[512]
        base = look[group, name, "compact", option, seed]
        gain = float(low["mae"]) - float(high["mae"])
        original = float(base[256]["mae"]) - float(base[512]["mae"])
        require(low["n"] == high["n"] == base[256]["n"] == base[512]["n"], "Case mismatch")
        result.append(
            {
                "group": group,
                "specimen": name,
                "pool": pool,
                "action": option,
                "seed": seed,
                "gain_fine": gain,
                "saves": int(low["wrong"]) - int(high["wrong"]),
                "gain_compact": original,
                "interaction": gain - original,
                "grid_reversed": gain * original < 0,
            }
        )
    return result


def verdict(means: list[Row]) -> Row:
    """Separate the primary joint test from cross-specimen consistency and replacement."""
    chosen = [r for r in means if r["group"] == "pair" and r["seed"] == 0]
    primary = [r for r in chosen if r["specimen"] == "macro"]
    require(
        {(r["specimen"], r["side"]) for r in chosen}
        == set(itertools.product((*SAMPLES, "macro"), sl.SIDES))
        and len(chosen) == 8,
        "Missing designated contrast",
    )
    success = all(r["passes"] for r in primary)
    return {
        "both_grids": success,
        "consistent": success and all(r["mae_directions"] for r in chosen),
        "own_voltage_both_grids": all(r["own_voltage"] for r in primary),
        "less_gain_from_se": all(r["reduction_in_se_gain"] > 0 for r in primary),
        "matches_original_both": all(r["replaces_original_both"] for r in primary),
    }


def run(folder: Path, out: Path) -> None:
    """Compute the matched comparisons without selecting a preferred subgroup."""
    record = read_json(folder / "result.json")
    require(record["entries"] == sd.MASKS, f"Expected {sd.MASKS} mask measurements")

    summary = read_csv(folder / "summary.csv")
    effects = pair_effects(read_csv(folder / "observations.csv"), sd.pairs(sd.population()))
    means = diagnostics(build_index(summary))
    check_effects(means, effects)
    outcome = verdict(means)
    out.mkdir(parents=True)
    table(out / "contrasts.csv", means)
    table(out / "paired.csv", effects)
    table(out / "grids.csv", grid_changes(summary))
    dump(
        out / "result.json",
        {
            "input": sha(folder / "result.json"),
            "verdict": outcome,
            "outputs": {f: sha(out / f) for f in ("contrasts.csv", "paired.csv", "grids.csv")},
        },
    )
    print(outcome)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=DEFAULT)
    cli.add_argument("--out", type=Path, default=DEFAULT.parent / "slots-paired")
    args = cli.parse_args()
    run(args.source, args.out)
