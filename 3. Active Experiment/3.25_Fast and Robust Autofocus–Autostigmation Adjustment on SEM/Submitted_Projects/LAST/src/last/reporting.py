"""Compute paired outcomes from the actual path recorded for each arm."""

import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from .evidence import BASELINE, Record, read_records
from .protocol import ASSETS


def rate(numerator: int, denominator: int) -> Fraction:
    return Fraction(100 * numerator, denominator)


def summarize(path: Path = BASELINE) -> dict:
    records = read_records(path)
    groups = defaultdict(list)
    for record in records.values():
        groups[record.cap, record.arm].append(record)
    summary = {"caps": {}}
    for (cap, arm), rows in sorted(groups.items()):
        per_volume = defaultdict(list)
        for row in rows:
            per_volume[row.volume].append(row)
        counts = Counter(r.outcome for r in rows)
        macro = sum(
            rate(sum(r.outcome == "success" for r in volume), len(volume))
            for volume in per_volume.values()
        ) / len(per_volume)
        summary["caps"].setdefault(str(cap), {})[arm] = {
            "starts": len(rows),
            "outcomes": dict(sorted(counts.items())),
            "exact_volume_percent": round(float(macro), 2),
            "exact_pooled_percent": round(float(rate(counts["success"], len(rows))), 2),
            "scans_total": sum(r.charges for r in rows),
            "mean_scans": round(sum(r.charges for r in rows) / len(rows), 6),
            "ever": sum(r.first_visit is not None for r in rows),
        }
    pairs = {}
    for cap in (25, 50):
        for treatment, control in (
            ("L+E+F", "L+E"),
            ("L+E+F", "history"),
            ("verified", "history"),
        ):
            joined = [
                (r, records[r.volume, cap, r.start, control])
                for r in groups[cap, treatment]
            ]
            pairs[f"{cap}:{treatment}:{control}"] = paired(joined)
    summary["paired"] = pairs
    return summary


def paired(joined: list[tuple[Record, Record]]) -> dict:
    volume = defaultdict(list)
    for r, s in joined:
        volume[r.volume].append(
            int(r.outcome == "success") - int(s.outcome == "success")
        )
    differences = [rate(sum(values), len(values)) for values in volume.values()]
    return {
        "gains": sum(
            a.outcome == "success" and b.outcome != "success" for a, b in joined
        ),
        "losses": sum(
            a.outcome != "success" and b.outcome == "success" for a, b in joined
        ),
        "exact_delta_points": round(float(sum(differences) / len(differences)), 2),
        "extra_scans": round(
            sum(a.charges - b.charges for a, b in joined) / len(joined), 6
        ),
        "volumes_improved": sum(d > 0 for d in differences),
        "volumes_tied": sum(d == 0 for d in differences),
    }


def check_summary(results: dict) -> None:
    if results != json.loads((ASSETS / "results.json").read_bytes()):
        raise ValueError("Recomputed statistics differ from the shipped results")
