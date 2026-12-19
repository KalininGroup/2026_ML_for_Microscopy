"""Aggregate several fit candidates into one estimate (component-wise median).

Why this exists
---------------
The direct cost is not a usable proxy for the scored accuracy: across 128
prior samples its Spearman correlation with accuracy is -0.140, and across
model-stage runs the two quantities even move in opposite directions
(``docs/INFORME_ANALISIS_Y_HALLAZGOS.md`` sections 6.1 and 6.12).  So a
candidate cannot be *selected* by its cost.  It can, however, be *combined*:
independent runs land in different basins and fail on different parameters,
and the component-wise median keeps, for each parameter, the value that most
runs agree on.  On practice seed 3 the median of four mediocre runs (accuracy
0.29-0.41) scores 0.5302 -- above every member and above the archived 0.5203
artifact -- because the median cancels the per-parameter outliers.

This script performs that combination.  It reads **no hidden truth**, so it is
safe to use on any seed, and it writes a normal fit document that ``submit.py``
consumes unchanged.

Example::

    source activate.sh
    python aggregate_candidates.py \
        outputs/fit_a.json outputs/fit_b.json outputs/fit_c.json \
        --output outputs/fit_median.json

Use an odd number of candidates so that the median is a genuine order
statistic rather than the average of the two central values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_candidate(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text())
    for key in ("theta", "parameters"):
        if key not in document:
            raise SystemExit(f"{path}: missing '{key}'")
    return document


def aggregate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Component-wise median of the candidates, with provenance attached."""
    names = candidates[0]["parameters"]
    for candidate in candidates:
        if list(candidate["parameters"]) != list(names):
            raise SystemExit("candidates disagree on the parameter list")
        if candidate.get("level") != candidates[0].get("level"):
            raise SystemExit("candidates disagree on the level")
        if candidate.get("seed") != candidates[0].get("seed"):
            raise SystemExit("candidates disagree on the seed")

    theta = np.array([c["theta"] for c in candidates], dtype=float)
    median = np.median(theta, axis=0)

    # Spread across the ensemble is a free, truth-free uncertainty estimate:
    # it is the disagreement between independent estimators, which is exactly
    # the part a local curvature cannot see.
    spread = np.median(np.abs(theta - median[None, :]), axis=0)

    out = dict(candidates[0])
    out["theta"] = [float(v) for v in median]
    out["ensemble_spread"] = [float(v) for v in spread]
    out["ensemble_size"] = len(candidates)
    out["ensemble_members"] = [str(c.get("_source", "")) for c in candidates]
    return out


def shrink_to_prior(document: dict[str, Any], target: float,
                    cap: float = 1.0) -> tuple[dict[str, Any], float]:
    """Pull the estimate towards the nominal so it is not over-dispersed.

    The model stage over-shoots: it moves ``log M`` about three and a half
    times too far between the estimate and the truth, so the estimate ends up
    further from the nominal than the hidden column actually is.  On practice
    seed 3 the displacement RMS is 1.053 sigma_p against a truth RMS of 1.096
    (well calibrated); on seed 777 it is 1.670 against 0.960 (over-dispersed
    by 1.7x), and the estimate is *worse* than the nominal there.

    The correction is blind: it uses only the estimate, the public nominal and
    the prior sigma.  ``target`` is the RMS the displacement should have; the
    prior's own RMS for a normal truncated at +-2.5 sigma is 0.9546, so
    ``target = 0.9546`` needs no tuning at all.
    """
    names = document["parameters"]
    nominal = np.asarray(document.get("nominal") or document["prior_sigma"],
                         dtype=float)
    prior = np.asarray(document.get("prior_sigma")
                       or [1.0] * len(names), dtype=float)
    theta = np.asarray(document["theta"], dtype=float)
    deviation = theta - nominal
    rms = float(np.sqrt(np.mean((deviation / prior) ** 2)))
    factor = min(cap, target / rms) if rms > 0 else 1.0
    document = dict(document)
    document["theta"] = [float(v) for v in nominal + factor * deviation]
    document["shrink_factor"] = factor
    document["shrink_rms_before"] = rms
    return document, factor


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidates", type=Path, nargs="+",
                        help="fit documents to combine (use an odd count)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--floor", type=float, default=0.5,
                        help="minimum claimed sigma, in prior sigma.  The "
                             "default 0.5 was tuned on practice seed 3: the "
                             "ensemble spread does not correlate with the "
                             "error (r = -0.08), so a constant floor beats any "
                             "spread-based rule")
    parser.add_argument("--spread-weight", type=float, default=0.0,
                        help="weight of the ensemble spread in the claimed "
                             "sigma.  Zero by default: the screening in "
                             "research/error_predictors.py found that the "
                             "disagreement between members does not predict "
                             "the error (Spearman 0.08-0.12), so the constant "
                             "floor carries the whole rule")
    parser.add_argument("--sigma-rule", choices=("flat", "gap"), default="flat",
                        help="'flat' (default) claims floor*sigma_p for every "
                             "parameter.  'gap' scales the claim with the "
                             "distance of the estimate from the nominal, "
                             "which gained +0.016 on practice seed 3 but must "
                             "be validated out of sample before being used")
    parser.add_argument("--gap-a", type=float, default=1.65)
    parser.add_argument("--gap-b", type=float, default=-0.30)
    parser.add_argument("--gap-lo", type=float, default=0.05)
    parser.add_argument("--gap-hi", type=float, default=0.60)
    parser.add_argument("--shrink-target", type=float, default=0.8,
                        help="shrink the median towards the nominal so that "
                             "the RMS of its displacement, in prior sigma, is "
                             "at most this value.  0 disables it.  The model "
                             "stage over-shoots (it moves log M about three "
                             "and a half times too far), so the estimate is "
                             "over-dispersed relative to the prior: on "
                             "practice seed 3 the displacement RMS is 1.053 "
                             "(truth 1.096) and on seed 777 it is 1.670 "
                             "(truth 0.960).  The prior's own RMS would be "
                             "0.9546; 0.8 is the best point of the flat "
                             "plateau measured on three practice seeds, "
                             "chosen by 'best mean and best worst seed' and "
                             "frozen")
    parser.add_argument("--shrink-cap", type=float, default=1.0,
                        help="never amplify the displacement beyond this "
                             "factor of the original")
    parser.add_argument("--min-steps", type=int, default=0,
                        help="drop the candidates whose solver accepted fewer "
                             "than this many steps.  A candidate that never "
                             "moved is a copy of its starting point, and a copy "
                             "in the pool changes what the median is (with an "
                             "even number of candidates the median is the "
                             "average of the two central values, with an odd "
                             "one it is a genuine order statistic).  The test "
                             "is blind: it only looks at the solver's own "
                             "history")
    args = parser.parse_args(argv)

    if len(args.candidates) < 3:
        raise SystemExit("need at least 3 candidates for a meaningful median")

    documents = []
    dropped = []
    for path in args.candidates:
        document = load_candidate(path)
        document["_source"] = str(path)
        steps = len(document.get("history") or [])
        if steps < args.min_steps:
            dropped.append({"path": str(path), "steps": steps})
            continue
        documents.append(document)
    if dropped:
        print(f"dropped {len(dropped)} candidate(s) with fewer than "
              f"{args.min_steps} accepted steps: "
              + ", ".join(f"{d['path']} ({d['steps']})" for d in dropped),
              file=sys.stderr)
    if len(documents) < 3:
        raise SystemExit("need at least 3 candidates for a meaningful median")

    result = aggregate(documents)

    if args.shrink_target > 0:
        result, factor = shrink_to_prior(result, args.shrink_target,
                                         args.shrink_cap)
        print(f"shrink towards the nominal: factor {factor:.4f} "
              f"(RMS before {result['shrink_rms_before']:.4f} sigma_p, "
              f"target {args.shrink_target:.4f})")

    names = result["parameters"]
    prior_sigma = np.asarray(result.get("prior_sigma")
                             or [1.0] * len(names), dtype=float)
    local = np.asarray(result.get("posterior_sigma")
                       or [0.0] * len(names), dtype=float)
    spread = np.asarray(result["ensemble_spread"], dtype=float)

    # The ensemble spread is the disagreement between independent estimators.
    # The screening in research/error_predictors.py found that it does *not*
    # track the error (Spearman 0.08-0.12), so it is not used as an error
    # bar: the constant floor carries the whole rule (the interval score
    # punishes under-claiming hard, and the optimum is broad).
    claimed = np.maximum(args.floor * prior_sigma,
                          args.spread_weight * spread)

    if args.sigma_rule == "gap":
        # sigma_j = clip(a*|theta_j - nominal_j|/sigma_p + b, lo, hi) * sigma_p
        nominal = np.asarray(result.get("nominal") or prior_sigma, dtype=float)
        gap = np.abs(np.asarray(result["theta"], dtype=float) - nominal) / prior_sigma
        claimed = np.clip(args.gap_a * gap + args.gap_b,
                          args.gap_lo, args.gap_hi) * prior_sigma

    result["posterior_sigma"] = [float(v) for v in claimed]

    result["provenance"] = {
        "code": "aggregate_candidates.py",
        "script_sha256": sha256(Path(__file__)),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "members": {str(p): sha256(p) for p in args.candidates},
        "ensemble_size": len(documents),
        "dropped_members": dropped,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "reads_truth": False,
    }
    result.pop("_source", None)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")

    print(f"ensemble of {len(args.candidates)} candidates -> {args.output}")
    print(f"{'parameter':40s} {'median':>13s} {'spread':>10s} {'claimed 1s':>11s}")
    for name, value, sp, cl in zip(names, result["theta"], spread, claimed):
        print(f"{name:40s} {value:13.6g} {sp:10.4g} {cl:11.4g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
