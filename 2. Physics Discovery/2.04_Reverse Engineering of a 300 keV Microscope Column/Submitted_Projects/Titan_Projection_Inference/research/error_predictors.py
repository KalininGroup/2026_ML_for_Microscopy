"""Which blind indicator predicts the per-parameter error of the median?

The interval score is 40 % of the challenge total and is currently left on
the table.  With the ideal (truth-dependent) sigma the seed-3 submission would
score 0.6470 instead of 0.5692, so there is 0.078 of total score available
*without touching the accuracy*.  To claim any of it we need a per-parameter
error estimate that never reads the truth.

Candidates screened here (all computable without the truth):

``spread``        median absolute deviation of the members around the median
``std``           standard deviation of the members
``max_pairwise``  largest pairwise disagreement of the members
``agreement``     fraction of members within 0.5 sigma_p of the median
``curvature``     the local posterior sigma of the fit (curvature of the model)
``nominal_gap``   distance from the nominal value, in prior sigma
``member_nominal``distance of the median from nominal, in prior sigma

This script reads ``ColumnOracle.truth()`` to score the indicators, so it is
restricted to practice seeds (seed < 1000) and never runs in production.

Example::

    source activate.sh
    python research/error_predictors.py \
        --members outputs/fit_core_historical_doc_L1_seed3.json \
                  outputs/fit_core_histdoc_cont6_L1_seed3.json \
                  outputs/fit_core_noblocked_L1_seed3.json \
                  outputs/fit_full_noblocked_L1_seed3.json \
        --seed 3 --json outputs/error_predictors.json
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

from mlm3.column_oracle import ColumnOracle  # noqa: E402

PREDICTORS = ("spread", "std", "max_pairwise", "agreement",
              "curvature", "nominal_gap", "member_nominal")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation, with the usual tie handling."""
    def ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=float)
        r[order] = np.arange(len(v), dtype=float)
        # average the ranks of tied values
        _, inverse, counts = np.unique(v, return_inverse=True,
                                       return_counts=True)
        sums = np.zeros(len(counts))
        np.add.at(sums, inverse, r)
        return (sums / counts)[inverse]
    rx, ry = ranks(np.asarray(x, float)), ranks(np.asarray(y, float))
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def indicators(documents: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Blind, per-parameter error indicators computed from the members only."""
    names = documents[0]["parameters"]
    theta = np.array([[d["theta"][names.index(n)] for n in names]
                      for d in documents], dtype=float)
    prior = np.array([documents[0]["prior_sigma"][names.index(n)] for n in names],
                     dtype=float)
    nominal = np.array([documents[0].get("nominal", [float("nan")] * len(names))[names.index(n)]
                         for n in names], dtype=float)
    curvature = np.array([
        [float((document.get("posterior_sigma") or [0.0] * len(names))[names.index(n)])
         for n in names]
        for document in documents], dtype=float)

    median = np.median(theta, axis=0)
    deviation = np.abs(theta - median[None, :])
    pairwise = np.abs(theta[:, None, :] - theta[None, :, :]).max(axis=(0, 1))
    within = (deviation <= 0.5 * prior[None, :]).mean(axis=0)

    return {
        "theta": median,
        "prior": prior,
        "nominal": nominal,
        "spread": np.median(deviation, axis=0),
        "std": deviation.std(axis=0, ddof=1) if len(theta) > 1 else deviation[0],
        "max_pairwise": pairwise,
        "agreement": within,
        "curvature": np.median(curvature, axis=0),
        "nominal_gap": np.abs(nominal - median) / prior,
        "member_nominal": np.abs(nominal - median) / prior,
    }


def interval_score(sigma: np.ndarray, error: np.ndarray,
                   sigma_p: np.ndarray) -> float:
    is_ = 4.0 * sigma + 40.0 * np.maximum(0.0, error - 2.0 * sigma)
    return float(np.mean(1.0 / (1.0 + is_ / (4.0 * sigma_p))))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--members", type=Path, nargs="+", required=True)
    parser.add_argument("--seed", type=int, required=True,
                        help="practice seed, must be < 1000")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.seed >= 1000:
        raise SystemExit("this diagnostic reads truth(): seed must be < 1000")

    documents = [json.loads(p.read_text()) for p in args.members]
    for document in documents:
        if document.get("seed") != args.seed:
            raise SystemExit(f"a member belongs to another seed: {document.get('seed')}")

    info = indicators(documents)
    names = documents[0]["parameters"]
    truth = ColumnOracle("L1", args.seed).truth()
    exact = np.array([float(truth[n.rsplit(".", 1)[0]][n.rsplit(".", 1)[1]])
                      for n in names])
    error = np.abs(info["theta"] - exact)
    sigma_p = info["prior"]

    accuracy = float(np.mean(np.maximum(0.0, 1.0 - error / sigma_p)))
    print(f"members={len(documents)}  accuracy of the median={accuracy:.4f}\n")

    print(f"{'indicator':16s} {'spearman(|e|/sp)':>18s}  {'pearson':>9s}")
    normalised = error / sigma_p
    for name in PREDICTORS:
        value = info[name]
        if name == "agreement":
            value = 1.0 - value          # more agreement -> less error
        rho = spearman(value, normalised)
        corr = float(np.corrcoef(value, normalised)[0, 1]) if value.std() else 0.0
        print(f"{name:16s} {rho:18.3f}  {corr:9.3f}")

    # ---- blind sigma rules and the interval score they achieve
    print(f"\n{'regla de sigma (ciega)':46s} {'I':>7s} {'total':>8s}")
    floor = 0.5
    rules: dict[str, np.ndarray] = {
        "0.5*sigma_p (vigente)": floor * sigma_p,
        "sigma = |e|/2 (USA VERDAD: cota)": error / 2.0,
    }
    for name in ("spread", "std", "max_pairwise"):
        value = info[name] / sigma_p
        for weight in (0.25, 0.5, 1.0):
            rules[f"max(0.5*sp, {weight}*{name}/sp)"] = np.maximum(
                floor * sigma_p, weight * value * sigma_p)
    rules["max(0.5*sp, 2*spread/sp) con agreement"] = np.maximum(
        floor * sigma_p,
        2.0 * (info["spread"] / sigma_p)
        * (1.0 - 0.5 * (1.0 - info["agreement"])) * sigma_p)

    best = None
    for label, sigma in rules.items():
        value = interval_score(sigma, error, sigma_p)
        total = 0.6 * accuracy + 0.4 * value
        mark = "  <-- USA LA VERDAD" if "VERDAD" in label else ""
        print(f"{label:46s} {value:7.4f} {total:8.4f}{mark}")
        if "VERDAD" not in label and (best is None or total > best[1]):
            best = (label, total, value)

    print(f"\nmejor regla ciega: {best[0]} -> total {best[1]:.4f} (I={best[2]:.4f})")
    print(f"cota con verdad:    total {0.6 * accuracy + 0.4 * interval_score(error / 2.0, error, sigma_p):.4f}")

    if args.json:
        result = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "seed": args.seed,
            "members": [str(p) for p in args.members],
            "accuracy": accuracy,
            "spearman": {name: spearman(
                (1.0 - info[name]) if name == "agreement" else info[name],
                normalised) for name in PREDICTORS},
            "rules": {label: {"interval": interval_score(sigma, error, sigma_p),
                              "total": 0.6 * accuracy
                              + 0.4 * interval_score(sigma, error, sigma_p)}
                      for label, sigma in rules.items()},
            "per_parameter": [
                {"name": n,
                 "error_sigma": float(e / s),
                 "accuracy": float(max(0.0, 1.0 - e / s)),
                 **{name: float(info[name][i]) for name in PREDICTORS}}
                for i, (n, e, s) in enumerate(zip(names, error, sigma_p))
            ],
            "provenance": {
                "code": "research/error_predictors.py",
                "script_sha256": sha256(Path(__file__)),
                "member_sha256": {str(p): sha256(p) for p in args.members},
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "platform": platform.platform(),
                "reads_truth": True,
                "practice_seed_only": True,
            },
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")
        print(f"\nSaved: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
