"""Calcula accuracy / interval / total de una theta con un sigma dado.

Función de referencia, validada contra el scorer oficial del reto:
para outputs/fit_median4_L1_seed3.json reproduce
    score 0.569  (accuracy 0.530, interval 0.628)
exactamente.  Se usa en vez de reimplementar la fórmula en cada script de
diagnóstico, que es como se colaron las discrepancias.

Uso (práctica, lee truth):
    python research/score_theta.py <fit.json> [--sigma 0.5] [--shrink 0.9546]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlm3.column_oracle import ColumnOracle  # noqa: E402

sys.path.insert(0, str(ROOT))
import aggregate_candidates as ac  # noqa: E402


def score(document: dict, truth: dict, *, sigma: float | None = None,
          shrink: float = 0.0) -> dict:
    """Accuracy, interval y total de un documento de fit.

    ``sigma`` es el suelo del sigma declarado, en unidades del prior sigma
    (0.5 = el suelo que usamos).  ``shrink`` > 0 contrae la estimación hacia
    el nominal con ese objetivo de RMS.
    """
    names = list(document["parameters"])
    theta = np.asarray(document["theta"], dtype=float)
    prior = np.asarray(document["prior_sigma"], dtype=float)
    exact = np.array([float(truth[n.rsplit(".", 1)[0]][n.rsplit(".", 1)[1]])
                      for n in names])

    if shrink > 0:
        document, factor = ac.shrink_to_prior(document, shrink)
        theta = np.asarray(document["theta"], dtype=float)

    if sigma is None:
        claimed = np.asarray(document.get("posterior_sigma")
                             or 0.5 * prior, dtype=float)
    else:
        claimed = sigma * prior

    error = np.abs(theta - exact)
    accuracy = float(np.mean(np.maximum(0.0, 1.0 - error / prior)))
    is_ = 4.0 * claimed + 40.0 * np.maximum(0.0, error - 2.0 * claimed)
    interval = float(np.mean(1.0 / (1.0 + is_ / (4.0 * prior))))
    return {
        "accuracy": accuracy,
        "interval": interval,
        "total": 0.6 * accuracy + 0.4 * interval,
        "sigma": claimed,
        "prior": prior,
        "error": error,
        "names": names,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--sigma", type=float, default=None,
                        help="suelo del sigma declarado, en prior sigma")
    parser.add_argument("--shrink", type=float, default=0.0,
                        help="objetivo de RMS de la contracción al prior (0 = off)")
    args = parser.parse_args(argv)
    if args.seed >= 1000:
        raise SystemExit("reads truth(): seed must be < 1000")

    document = json.loads(args.fit.read_text())
    truth = ColumnOracle("L1", args.seed).truth()
    result = score(document, truth, sigma=args.sigma, shrink=args.shrink)
    print(f"{args.fit.name}: accuracy={result['accuracy']:.6f} "
          f"interval={result['interval']:.6f} total={result['total']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
