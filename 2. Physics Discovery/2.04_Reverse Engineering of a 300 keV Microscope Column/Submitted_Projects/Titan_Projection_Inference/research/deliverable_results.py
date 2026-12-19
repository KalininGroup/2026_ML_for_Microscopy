"""Tabla de resultados de la entrega: protocolo de producción en 3 semillas.

Reproduce, para cada semilla de práctica, lo que hace ``run_pipeline.sh``
(cuatro miembros -> mediana -> contracción 0,8 -> sigma = 0,5 sigma_p) y lo
compara con responder el diseño nominal. Lee ``truth()``: solo semillas < 1000.

Uso:
    python research/deliverable_results.py --json submissions/titan-l1/results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))

import aggregate_candidates as ac  # noqa: E402
import score_theta as st  # noqa: E402
from mlm3.column_oracle import ColumnOracle  # noqa: E402

FLOOR = 0.5
SHRINK = 0.8

MEMBERS = {
    3: ["submissions/titan-l1/members/seed3/fit_ensemble_core_s3_calfast.json",
        "submissions/titan-l1/members/seed3/fit_ensemble_core_s3_cont2.json",
        "submissions/titan-l1/members/seed3/fit_fast_core_s3_calfast.json",
        "submissions/titan-l1/members/seed3/fit_fast_full_s3_calfast.json"],
    777: ["submissions/titan-l1/members/seed777/fit_ensemble_core_s3_calfast.json",
          "submissions/titan-l1/members/seed777/fit_ensemble_core_s3_cont2.json",
          "submissions/titan-l1/members/seed777/fit_fast_core_s3.json",
          "submissions/titan-l1/members/seed777/fit_fast_full_s3.json"],
    5: ["submissions/titan-l1/members/seed5/fit_ensemble_core_s3_calfast.json",
        "submissions/titan-l1/members/seed5/fit_ensemble_core_s3_cont2.json",
        "submissions/titan-l1/members/seed5/fit_fast_core_s3_calfast.json",
        "submissions/titan-l1/members/seed5/fit_fast_full_s3_calfast.json"],
}


def accuracy_of(document: dict, truth: dict) -> float:
    return st.score(document, truth, sigma=FLOOR)["accuracy"]


def evaluate(seed: int, paths: list[str]) -> dict:
    truth = ColumnOracle("L1", seed).truth()
    members = [ac.load_candidate(ROOT / p) for p in paths]
    median = ac.aggregate(members)

    nominal = dict(median)
    nominal["theta"] = list(median["nominal"])

    raw = st.score(median, truth, sigma=FLOOR)
    shrunk = st.score(median, truth, sigma=FLOOR, shrink=SHRINK)
    nom = st.score(nominal, truth, sigma=FLOOR)
    names = shrunk["names"]
    err = (shrunk["error"] / shrunk["prior"]).tolist()
    return {
        "seed": seed,
        "members": paths,
        "member_accuracy": [accuracy_of(m, truth) for m in members],
        "nominal": {k: nom[k] for k in ("accuracy", "interval", "total")},
        "median": {k: raw[k] for k in ("accuracy", "interval", "total")},
        "median_shrunk": {k: shrunk[k] for k in ("accuracy", "interval", "total")},
        "error_over_prior_sigma": dict(zip(names, err)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = [evaluate(seed, paths) for seed, paths in MEMBERS.items()]
    summary = {
        key: float(np.mean([r[key]["total"] for r in rows]))
        for key in ("nominal", "median", "median_shrunk")
    }
    out = {"floor_sigma_p": FLOOR, "shrink_target": SHRINK,
           "seeds": rows, "mean_total": summary}
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(out, indent=2) + "\n")
    for r in rows:
        print(f"seed {r['seed']:>4}: nominal {r['nominal']['total']:.4f}  "
              f"median {r['median']['total']:.4f}  "
              f"shrunk {r['median_shrunk']['total']:.4f} "
              f"(A {r['median_shrunk']['accuracy']:.4f})  "
              f"members {[round(a, 4) for a in r['member_accuracy']]}")
    print("mean:", {k: round(v, 4) for k, v in summary.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
