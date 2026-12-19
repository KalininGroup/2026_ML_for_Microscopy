"""Run the challenge-scale comparison offline from images revealed by the starter replay."""

from __future__ import annotations

import argparse
from pathlib import Path

import scale_account
import scale_replay
import scale_score
import scale_stop
import scale_stop_score
from common import PAPER, dump, read_csv, require

Row = dict[str, str]
ARCHIVE = PAPER / "study/scale-v1"


def _equal(left: str, right: str) -> bool:
    """Preserve categorical values exactly and allow numerical library rounding only."""
    if left == right:
        return True
    try:
        return abs(float(left) - float(right)) < 1e-9
    except ValueError:
        return False


def compare(actual: Path, expected: Path, keys: tuple[str, ...], *, subset: bool = False) -> int:
    """Check all columns of an export against the corresponding full scored run."""

    def by_key(path: Path) -> dict[tuple[str, ...], Row]:
        """Index comparison rows by their identifying columns and reject duplicates."""
        rows = read_csv(path)
        indexed = {tuple(r[k] for k in keys): r for r in rows}
        require(bool(indexed) and len(rows) == len(indexed), "Empty or repeated table keys")
        return indexed

    rows = by_key(actual)
    source = by_key(expected)
    if subset:
        spec = scale_score.labels(standard=True, crossed=False)
        source = {k: r for k, r in source.items() if (r["policy"], int(r["seed"])) in spec}
    require(rows.keys() == source.keys(), "Different cases in " + actual.name)
    for k, row in rows.items():
        target = source[k]
        require(
            row.keys() == target.keys() and all(_equal(row[c], v) for c, v in target.items()),
            f"Different reading {actual.name} {k}",
        )
    return len(rows)


def check_run(result: Path, reference: Path, *, subset: bool, standard: bool) -> dict[str, int]:
    """Distinguish a matched replay from a rescore of the wider deployment diagnostics."""
    measured = "starter" if standard else "stress"
    tables = {
        f"{measured}/metrics.csv": ("policy", "specimen", "seed")
        if standard
        else ("policy", "specimen", "seed", "roi"),
        f"{measured}/fields.csv": ("case", "policy", "seed"),
        f"{measured}/changes.csv": ("case", "from", "to"),
        f"{measured}/allocations.csv": ("specimen", "sem", "voltage", "cue", "k", "rule"),
        f"{measured}/ranking.csv": ("cue", "k", "rule"),
        f"stop-{measured}/metrics.csv": ("policy", "specimen")
        if standard
        else ("policy", "specimen", "roi"),
        f"stop-{measured}/fields.csv": ("case", "policy"),
        f"stop-{measured}/controls.csv": ("mode",),
        f"stop-{measured}/panels.csv": ("specimen", "sem", "voltage", "mode"),
    }
    if standard:
        tables["stop-starter/distribution.csv"] = ("mode", "id")
    counts = {}
    for file, cols in tables.items():
        src = reference / file
        smaller = subset and file in {"starter/metrics.csv", "starter/fields.csv"}
        counts[file] = compare(result / file, src, cols, subset=smaller)
    return counts


def stage(maps: Path, root: Path, *, full: bool) -> None:
    """Complete every exposure choice before scoring any held-out field."""
    for cohort in ["starter", "stress"] if full else ["starter"]:
        standard = cohort == "starter"
        scale_replay.execute(maps, root / ("ledger-" + cohort), standard=standard, crossed=full)
        scale_stop.run(maps, root / ("actions-" + cohort), standard=standard)


def score(root: Path, out: Path, *, full: bool) -> None:
    """Apply the registered references and price-matched comparators to sealed actions."""
    for cohort in ["starter", "stress"] if full else ["starter"]:
        ledger = root / ("ledger-" + cohort)
        scale_score.score(ledger, out / cohort)
        scale_stop_score.run(root / ("actions-" + cohort), ledger, out / ("stop-" + cohort))


def run(out: Path, *, from_ledger: bool = False, reference: Path = ARCHIVE) -> None:
    """Replay the twelve official fields or independently rescore all sealed outcomes.

    Args:
        out: A fresh output directory.
        from_ledger: Use archived decisions for all grids plus the stress conditions.
            No held-out image is reacquired in this mode.
        reference: Directory of the measured results for comparison.
    """
    out.mkdir(exist_ok=False, parents=True)
    jobs = scale_replay.MAPS.parent if from_ledger else out
    if not from_ledger:
        stage(scale_replay.MAPS, out, full=False)
    score(jobs, out, full=from_ledger)
    comparisons = check_run(out, reference, subset=not from_ledger, standard=True)
    if from_ledger:
        comparisons.update(check_run(out, reference, subset=False, standard=False))
    scale_account.run(PAPER / "study/scale-archive", out / "account")
    for filename, columns in (
        ("grids.csv", ("cohort", "region", "seed", "side")),
        ("changes.csv", ("cohort", "region", "seed")),
    ):
        comparisons["account/" + filename] = compare(
            out / "account" / filename, reference / "account" / filename, columns
        )
    dump(
        out / "verified.json",
        {
            "mode": "rescore" if from_ledger else "replay",
            "rows_verified": comparisons,
        },
    )
    for r in read_csv(out / "starter/metrics.csv"):
        if (
            r["seed"] == "0"
            and r["specimen"] == "macro"
            and r["policy"]
            in (
                "low_128",
                "low_256",
                "low_512",
                "both_256",
                "both_512",
                "long_256",
                "locate_256",
                "locate_512",
            )
        ):
            print(
                f"{r['policy']:<15s} {float(r['mae_pp']):.3f} pp     IoU {float(r['iou']):.3f}"
                f"     wrong {r['wrong']}/{r['accepted']}     {float(r['mean_us']):.2f} us/pixel"
            )
    print("OK", sum(comparisons.values()), "verified rows", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument(
        "--from-ledger",
        action="store_true",
        help="Re-score all sealed actions without applying the policy again.",
    )
    options = cli.parse_args()
    run(options.out, from_ledger=options.from_ledger)
