"""Retrospective deployment sensitivity with either two or six initial model passes."""

from __future__ import annotations

import argparse
import itertools
from decimal import Decimal
from pathlib import Path
from typing import Any

import scale_coupling as cp
import scale_guard as guard
import scale_guard_score as score
import scale_readers as fit
from common import DATA, PAPER, dump, read_csv, read_json, require, sha, table
from field_replay import Dataset
from integrity import references
from scale_guard_score import _score

Row = dict[str, Any]
STUDY = PAPER / "study/scale-v1"
DEFAULT = STUDY / "readers"


def verify(root: Path, events: list[Row]) -> list[Row]:
    """Recover every decision from packed fields and match the original starter masks."""
    seal = read_json(root / "sealed.json")
    require(
        not seal["starter_only"]
        and set(seal["outputs"]) == {"masks.npz", "readings.csv", "actions.csv"},
        "Tampered paired readouts",
    )

    obs, orders = fit.replay(events, root)
    for name, rows in (("readings.csv", obs), ("actions.csv", orders)):
        require(
            [{k: str(v) for k, v in r.items()} for r in rows] == read_csv(root / name),
            "Reconstructed decisions drifted",
        )
    known = STUDY / "starter"

    bank = {
        (r["case"], r["seed"], r["policy"]): r["mask"]
        for r in read_csv(known / "fields.csv")
        if r["seed"] != "0" and r["policy"] in {"low_256", "low_512", "both_256", "both_512"}
    }
    check = 0
    for r in obs:
        k = (
            r["case"],
            str(r["seed"]),
            ("low" if r["report"] == "bse" else r["report"]) + "_" + str(r["side"]),
        )
        if k in bank:
            require(bank.pop(k) == r["mask"], "Different measurement")
            check += 1
    require(check == 144 and not bank, "Incomplete starter audit")
    return read_csv(root / "actions.csv")


def grade(events: list[Row], orders: list[Row]) -> list[Row]:
    """Score each pair of training seeds with the same rule across all acquisitions."""
    lookup = {e["identifier"]: e for e in events}
    refs = references(DATA, Dataset(DATA / "starter"))
    out = []
    for r in orders:
        e = lookup[r["case"]]
        values = _score(e, r, int(refs[e["roi"]].sum()))
        out.append(
            {
                **values,
                "seed256": int(r["seed256"]),
                "seed512": int(r["seed512"]),
                "matched": int(r["seed256"] == r["seed512"]),
            }
        )
    return out


def _effect(rows: list[Row], base: dict[str, Row], endpoints: set[str]) -> Row:
    """Separate changes caused by endpoint warnings from existing conflict purchases.

    Args:
        rows: Results including the endpoint warning.
        base: Conflict-only decisions indexed by acquisition.
        endpoints: Cases excluded in the sensitivity comparison.

    Returns:
        Numbers of extra requests, repairs, new failures and withheld readings.

    Raises:
        ValueError: A change cannot be attributed to the extra requests.
    """
    extra = [r for r in rows if r["reason"] in ("empty", "full")]
    shared = [r for r in rows if r["reason"] == "conflict"]
    require(
        all(r["purchased"] and not base[r["case"]]["purchased"] for r in extra)
        and all(
            r["purchased"]
            and base[r["case"]]["purchased"]
            and r["error"] == base[r["case"]]["error"]
            for r in shared
        ),
        "Wrong counterfactual",
    )
    gain = sum(base[r["case"]]["miss"] - r["miss"] for r in rows)
    require(
        gain == sum(r["fixed"] - r["induced"] for r in extra), "Unaccounted change in forced loss"
    )
    omit = [r for r in extra if r["case"] != score.WITNESS]
    other = [r for r in extra if r["case"] not in endpoints]
    result: Row = {
        "n": len(rows),
        "shared_requests": len(shared),
        "recheck_lost": sum(base[r["case"]]["issued"] - r["issued"] for r in shared),
        "net": gain,
    }
    for tag, group in (("added", extra), ("without_witness", omit), ("outside_four", other)):
        result[tag + "_n"] = len(group)
        result[tag + "_us"] = sum((Decimal(str(r["extra"])) for r in group), Decimal(0))
        result[tag + "_initial_pass"] = sum(1 - r["first_miss"] for r in group)
        result[tag + "_rescues"] = sum(r["fixed"] for r in group)
        result[tag + "_induced"] = sum(r["induced"] for r in group)
        result[tag + "_withheld"] = sum(1 - r["issued"] for r in group)
        result[tag + "_issued_rescue"] = sum(r["issued"] * r["fixed"] for r in group)
    return result


def summarize(rows: list[Row], witnesses: set[str]) -> tuple[list[Row], list[Row]]:
    """Pair the two warning rules at equal reporting options and retain every missed case."""
    summaries: list[Row] = []
    effects = []
    for (a, b), reader in itertools.product(fit.PAIRS, ("se", "both")):
        pair = [
            r for r in rows if r["seed256"] == a and r["seed512"] == b and r["terminal"] == reader
        ]
        for group, standard in (("starter", True), ("stress", False)):
            label = {
                "panel": group,
                "seed256": a,
                "seed512": b,
                "matched": int(a == b),
                "terminal": reader,
            }
            cases = {
                q: [r for r in pair if r["rule"] == q and r["starter"] == standard]
                for q in guard.POLICIES
            }
            require(
                all(len(t) == (12 if standard else 121) for t in cases.values()), "Incomplete pair"
            )
            summaries.extend({**label, "rule": q, **score.metrics(t)} for q, t in cases.items())
            ctrl = {r["case"]: r for r in cases["conflict"]}
            effects.append({**label, **_effect(cases["extended"], ctrl, witnesses)})
    return summaries, effects


def item(rows: list[Row], kind: str) -> Row:
    """Compare equal-seed choices separately from all nine combinations."""
    values = {}
    for t in rows:
        use = {
            "conflict": t["reason"] == "conflict",
            "endpoint": t["reason"] in ("empty", "full"),
            "union": t["reason"] != "interior",
        }[kind]
        key = (t["seed256"], t["seed512"])
        require(
            key not in values and t["rule"] == "always", "Expected a single paired alternative"
        )
        values[key] = cp.Observation(int(use), t["first_error"], t["error"])
    return cp.contrast(values)


def crossed(rows: list[Row]) -> tuple[list[Row], list[Row]]:
    """Preserve warning and error frequencies for every field and both detector readouts."""
    groups: dict[tuple[str, str], list[Row]] = {}
    for r in rows:
        if r["rule"] == "always":
            groups.setdefault((r["case"], r["terminal"]), []).append(r)
    detail = []
    for (case, source), items in groups.items():
        first = items[0]
        for scope, kind in itertools.product(
            ("all", "matched"), ("conflict", "endpoint", "union")
        ):
            chosen = [r for r in items if scope == "all" or r["matched"]]
            detail.append(
                {
                    "panel": "starter" if first["starter"] else "stress",
                    "case": case,
                    "roi": first["roi"],
                    "specimen": first["specimen"],
                    "price": float(first["extra"]),
                    "terminal": source,
                    "assignment": scope,
                    "warning": kind,
                    **item(chosen, kind),
                }
            )
    require(len(detail) == 133 * 12, "Missing crossed diagnostics")
    summary = []
    for panel, source, scope, kind in itertools.product(
        ("starter", "stress"),
        ("se", "both"),
        ("all", "matched"),
        ("conflict", "endpoint", "union"),
    ):
        label = {"panel": panel, "terminal": source, "assignment": scope, "warning": kind}
        subset = [r for r in detail if all(r[k] == v for k, v in label.items())]
        summary.append({**label, **cp.summarize(subset)})
    return detail, summary


def run(root: Path, out: Path) -> None:
    """Repeat each compact decision, then test whether the warning transfers to other fits."""
    require(not out.exists(), "Choose a new score directory")
    events = fit.trials()
    orders = verify(root, events)
    rows = grade(events, orders)
    original = score.load(guard.CONTROL)
    witnesses = {r["case"] for r in original if r["reason"] in ("empty", "full")}
    require(len(witnesses) == 4 and score.WITNESS in witnesses, "Different reference alerts")
    all_fits, effects = summarize(rows, witnesses)
    cases, comparisons = crossed(rows)
    four = [r for r in rows if r["case"] in witnesses and r["rule"] == "extended"]
    require(len(four) == 72, "Missing witness decision")
    outputs = {
        "summary": all_fits,
        "effects": effects,
        "cases": rows,
        "four": four,
        "pairings": cases,
        "contrast": comparisons,
    }
    out.mkdir(parents=True)
    for name, entries in outputs.items():
        table(out / (name + ".csv"), entries)
    dump(
        out / "result.json",
        {
            "inputs": sha(root / "sealed.json"),
            "outputs": {f.name: sha(f) for f in out.glob("*.csv")},
        },
    )
    print(
        "Verified",
        len(orders),
        "orders,",
        len(cases),
        "case comparisons and",
        len(four),
        "witness actions",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=fit.OUTPUT)
    cli.add_argument("--out", type=Path, default=DEFAULT)
    args = cli.parse_args()
    run(args.source, args.out)
