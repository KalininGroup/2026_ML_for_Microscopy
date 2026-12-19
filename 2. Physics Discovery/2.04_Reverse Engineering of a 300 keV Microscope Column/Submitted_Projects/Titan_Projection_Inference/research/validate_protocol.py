"""Validate the median-ensemble protocol across practice seeds.

This is the gate for the whole strategy: the median of independent
candidates has to beat its best member on more than one seed, otherwise the
0.569 of seed 3 is noise of a single seed.

For every seed it reports

* the accuracy of each member and of their component-wise median;
* the interval score and the total under the flat sigma rule (0.5 sigma_p);
* the total under the candidate gap-based rule, fitted on the *first* seed
  and then applied unchanged to the others (no re-fitting), so the number is
  a genuine out-of-sample estimate.

The script reads ``ColumnOracle.truth()`` to score, so it is restricted to
practice seeds (seed < 1000) and never runs in production.

Example::

    source activate.sh
    python research/validate_protocol.py \
        --group 3=outputs/fit_core_historical_doc_L1_seed3.json,\
outputs/fit_core_histdoc_cont6_L1_seed3.json,\
outputs/fit_core_noblocked_L1_seed3.json,\
outputs/fit_full_noblocked_L1_seed3.json \
        --group 777=outputs/ensemble_seed777/fit_ensemble_core_s3_calfast.json,\
outputs/ensemble_seed777/fit_fast_core_s3.json \
        --json outputs/validate_protocol.json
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

sys.path.insert(0, str(ROOT / "research"))
import error_predictors as ep  # noqa: E402
import score_theta as st  # noqa: E402

sys.path.insert(0, str(ROOT))
import aggregate_candidates as ac  # noqa: E402

# The candidate rule found on seed 3 by research/error_predictors.py.  It is
# applied unchanged to every other seed: the point is to measure it out of
# sample, not to re-fit it.
GAP_RULE = {"a": 1.65, "b": -0.30, "lo": 0.05, "hi": 0.60}
FLAT_FLOOR = 0.5
# The RMS a displacement from the nominal should have, for a normal truncated
# at +-2.5 sigma: sqrt(1 - 2*2.5*phi(2.5)/(2*Phi(2.5)-1)) = 0.9546.  It comes
# from the prior's own sampling, not from the truth, so it needs no tuning.
PRIOR_RMS = 0.9546


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(documents: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    info = ep.indicators(documents)
    names = documents[0]["parameters"]
    truth = ColumnOracle("L1", seed).truth()
    exact = np.array([float(truth[n.rsplit(".", 1)[0]][n.rsplit(".", 1)[1]])
                      for n in names])
    error = np.abs(info["theta"] - exact)
    sigma_p = info["prior"]

    # The scoring goes through research/score_theta.py, which is validated
    # against the official scorer (it reproduces "score 0.569 (accuracy 0.530,
    # interval 0.628)" exactly).  Re-implementing the formula here is how two
    # diagnostics ended up disagreeing.
    median_doc = dict(documents[0])
    median_doc["theta"] = [float(v) for v in info["theta"]]
    median_doc["prior_sigma"] = [float(v) for v in sigma_p]
    median_doc["nominal"] = [float(v) for v in info["nominal"]]
    flat = st.score(median_doc, truth, sigma=FLAT_FLOOR)

    accuracy = flat["accuracy"]
    gap_doc = dict(median_doc)
    gap_sigma = np.clip(GAP_RULE["a"] * info["nominal_gap"] + GAP_RULE["b"],
                        GAP_RULE["lo"], GAP_RULE["hi"]) * sigma_p
    gap_doc["posterior_sigma"] = [float(v) for v in gap_sigma]
    gap = st.score(gap_doc, truth)

    # The same estimate, pulled back towards the nominal so that its
    # displacement RMS matches the prior's.  Blind: it only uses the estimate,
    # the public nominal and the prior sigma.
    shrunk = st.score(median_doc, truth, sigma=FLAT_FLOOR, shrink=PRIOR_RMS)
    shrunk_doc, factor = ac.shrink_to_prior(median_doc, PRIOR_RMS)
    factor = shrunk_doc["shrink_factor"]

    members = []
    for document in documents:
        theta = np.array([document["theta"][names.index(n)] for n in names])
        member_error = np.abs(theta - exact)
        member_accuracy = float(np.mean(np.maximum(0.0, 1.0 - member_error / sigma_p)))
        members.append({"accuracy": member_accuracy,
                        "error_sigma": [float(e / s)
                                        for e, s in zip(member_error, sigma_p)]})

    return {
        "seed": seed,
        "n_members": len(documents),
        "member_accuracies": [m["accuracy"] for m in members],
        "best_member": max(m["accuracy"] for m in members),
        "median_accuracy": accuracy,
        "median_beats_best_member": accuracy > max(m["accuracy"] for m in members),
        "interval_flat": flat["interval"],
        "total_flat": flat["total"],
        "interval_gap": gap["interval"],
        "total_gap": gap["total"],
        "gap_rule_helps": gap["total"] > flat["total"],
        "gap_rule_delta": gap["total"] - flat["total"],
        "shrink_factor": factor,
        "shrink_rms_before": float(np.sqrt(np.mean(
            ((info["theta"] - info["nominal"]) / sigma_p) ** 2))),
        "shrunk_accuracy": shrunk["accuracy"],
        "shrunk_interval": shrunk["interval"],
        "shrunk_total": shrunk["total"],
        "shrink_helps": shrunk["total"] > flat["total"],
        "shrink_delta": shrunk["total"] - flat["total"],
        "claimed_sigma_flat": [float(v) for v in flat["sigma"]],
        "claimed_sigma_gap": [float(v) for v in gap_sigma],
        "error_sigma": [float(e / s) for e, s in zip(error, sigma_p)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", action="append", required=True,
                        metavar="SEED=PATH[,PATH...]",
                        help="one group of members per practice seed; repeat "
                             "the option for each seed")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    groups: dict[int, list[Path]] = {}
    for group in args.group:
        seed_text, _, paths_text = group.partition("=")
        seed = int(seed_text)
        if seed >= 1000:
            raise SystemExit("this diagnostic reads truth(): seed must be < 1000")
        paths = [Path(p) for p in paths_text.split(",") if p]
        if not paths:
            raise SystemExit(f"group {group!r} has no members")
        groups.setdefault(seed, []).extend(paths)

    results = []
    for seed, paths in groups.items():
        documents = [json.loads(p.read_text()) for p in paths]
        for document, path in zip(documents, paths):
            if document.get("seed") != seed:
                raise SystemExit(f"{path} belongs to another seed")
        result = evaluate(documents, seed)
        result["members"] = [str(p) for p in paths]
        results.append(result)
        print(f"semilla {seed}: miembros "
              f"{[f'{a:.4f}' for a in result['member_accuracies']]} | "
              f"mejor {result['best_member']:.4f} -> mediana "
              f"{result['median_accuracy']:.4f} "
              f"({'GANA' if result['median_beats_best_member'] else 'no gana'}) | "
              f"plano {result['total_flat']:.4f} / gap {result['total_gap']:.4f} "
              f"({result['gap_rule_delta']:+.4f}) | "
              f"contraido x{result['shrink_factor']:.3f} -> "
              f"{result['shrunk_total']:.4f} ({result['shrink_delta']:+.4f})")

    wins = sum(1 for r in results if r["median_beats_best_member"])
    gap_wins = sum(1 for r in results if r["gap_rule_helps"])
    shrink_wins = sum(1 for r in results if r["shrink_helps"])
    print(f"\nGATE: la mediana gana en {wins} de {len(results)} semillas "
          f"(se exige 2 de 3)")
    print(f"       la regla de gap mejora el total en {gap_wins} de {len(results)}")
    print(f"       la contraccion al prior mejora en {shrink_wins} de {len(results)}")
    print(f"       media del total: plano "
          f"{np.mean([r['total_flat'] for r in results]):.4f} / gap "
          f"{np.mean([r['total_gap'] for r in results]):.4f} / contraido "
          f"{np.mean([r['shrunk_total'] for r in results]):.4f}")

    if args.json:
        result = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "seeds": list(groups),
            "results": results,
            "gate": {"median_wins": wins, "of": len(results),
                     "required": 2,
                     "passed": wins >= 2 and len(results) >= 2,
                     "gap_rule_wins": gap_wins,
                     "shrink_wins": shrink_wins},
            "rules": {"flat_floor": FLAT_FLOOR, "gap": GAP_RULE,
                      "shrink_target": PRIOR_RMS},
            "provenance": {
                "code": "research/validate_protocol.py",
                "script_sha256": sha256(Path(__file__)),
                "member_sha256": {str(p): sha256(p)
                                  for paths in groups.values() for p in paths},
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
