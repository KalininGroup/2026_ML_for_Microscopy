"""Score within-specimen risk, coverage and the value of high BSE under fixed budgets."""

from __future__ import annotations

import itertools
from math import comb
from statistics import fmean
from typing import Any

import numpy as np
from common import SAMPLES, require
from controller import TOLERANCE
from random_control import random_summary

Row = dict[str, Any]
CUES = (
    "risk",
    "subset",
    "sd_pp",
    "entropy",
    "sensitivity_pp",
    "soft_gap",
    "weak_contrast",
    "smoothing",
)


def concordance(scores: list[float], outcomes: list[float]) -> tuple[int, float | None]:
    """Fraction of ordered outcome pairs correctly ranked, ties in scores receive half credit."""
    require(len(scores) == len(outcomes), "Unequal cue and outcome lengths")
    votes = [
        0.5 + 0.5 * float(np.sign((scores[i] - scores[j]) * (outcomes[i] - outcomes[j])))
        for i, j in itertools.combinations(range(len(scores)), 2)
        if outcomes[i] != outcomes[j]
    ]
    return len(votes), fmean(votes) if votes else None


def indicators(rows: list[Row], subset: list[Row], traces: list[Row]) -> list[Row]:
    """Use one acquired image per prediction. Join held-out outcomes only for scoring."""
    output = []
    for sample in SAMPLES:
        for i in sorted({r["roi"] for r in rows if r["specimen"] == sample}):
            region = {r["policy"]: r for r in rows if r["roi"] == i}
            low = region["low"]
            high = region["high"]
            smoothed = region["smooth"]
            radius = next(
                r["risk_pp"] for r in subset if r["roi"] == i and r["policy"] == "select_0"
            )
            trace = next(r for r in traces if r["policy"] == "low" and r["roi"] == i)
            require(low["prediction_fraction"] == trace["fraction"], "Low trace mismatch")
            output.append(
                {
                    "specimen": sample,
                    "roi": i,
                    "risk": region["select_0"]["risk_pp"],
                    "subset": radius,
                    "sd_pp": trace["sd_pp"],
                    "entropy": trace["entropy"],
                    "sensitivity_pp": trace["sensitivity_pp"],
                    "soft_gap": abs(trace["soft"] - trace["fraction"]) * 100,
                    "weak_contrast": 1.0 - trace["contrast"],
                    "smoothing": 100
                    * abs(low["prediction_fraction"] - smoothed["prediction_fraction"]),
                    "error": low["error_pp"],
                    "wrong": int(low["error_pp"] > TOLERANCE),
                    "gain": low["error_pp"] - high["error_pp"],
                    "movement": 100
                    * abs(low["prediction_fraction"] - high["prediction_fraction"]),
                }
            )
    return output


def priorities(cases: list[Row]) -> tuple[list[Row], list[Row]]:
    """Audit the ability of each first-image cue to rank error and the actual value of upgrade."""
    ranking = []
    coverage = []
    for sample, cue in itertools.product(SAMPLES, CUES):
        fields = [r for r in cases if r["specimen"] == sample]
        require(len(fields) == 4, "Region count for ranking")
        for endpoint in ("error", "gain", "movement", "wrong"):
            n, c = concordance([r[cue] for r in fields], [r[endpoint] for r in fields])
            ranking.append(
                {
                    "specimen": sample,
                    "cue": cue,
                    "endpoint": endpoint,
                    "pairs": n,
                    "concordance": c,
                }
            )
        safest = sorted(fields, key=lambda r: (r[cue], r["roi"]))
        for keep in range(1, 5):
            best = safest[:keep]
            coverage.append(
                {
                    "specimen": sample,
                    "cue": cue,
                    "keep": keep,
                    "tied": keep < 4 and safest[keep][cue] == safest[keep - 1][cue],
                    "mae_pp": fmean(r["error"] for r in best),
                    "wrong": sum(r["wrong"] for r in best),
                    "random_mae_pp": fmean(r["error"] for r in fields),
                }
            )
    return ranking, coverage


def upgrade(cases: list[Row]) -> list[Row]:
    """Given exactly k high-BSE purchases, compare priorities with all possible placements."""
    out = []
    for count in range(5):
        sets = []
        for sample in SAMPLES:
            fields = [r for r in cases if r["specimen"] == sample]
            baseline = fmean(r["error"] for r in fields)
            choices = list(itertools.combinations(fields, count))
            sets.append([baseline - sum(r["gain"] for r in members) / 4 for members in choices])
        for cue in [*CUES, "gain"]:
            actual = []
            tied = 0
            for sample in SAMPLES:
                ranked = sorted(
                    (r for r in cases if r["specimen"] == sample),
                    key=lambda r: (-r[cue], r["roi"]),
                )
                tied += int(0 < count < 4 and ranked[count - 1][cue] == ranked[count][cue])
                actual.append(
                    fmean(r["error"] for r in ranked) - sum(r["gain"] for r in ranked[:count]) / 4
                )
            measured = fmean(actual)
            exact = random_summary(sets, measured)
            require(exact["n_assignments"] == comb(4, count) ** 3, "Bad random distribution")
            out.append(
                {
                    "upgrades": count,
                    "cue": "oracle" if cue == "gain" else cue,
                    "cost_us": 0.4 + 10 * count / 4,
                    "mae_pp": measured,
                    "cutoff_tie_folds": tied,
                    "uniform_gain_pp": float(exact["mean"] or 0.0) - measured,
                    **{s: actual[i] for i, s in enumerate(SAMPLES)},
                    **exact,
                }
            )
    return out
