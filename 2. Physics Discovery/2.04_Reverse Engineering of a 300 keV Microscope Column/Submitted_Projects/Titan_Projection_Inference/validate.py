"""Score a fit document against the hidden truth of a **practice** seed.

Validation only.  This is the one file of the production tree that reads
``ColumnOracle.truth()``, and it is deliberately kept out of the production
pipeline: ``measure.py``, ``calibrate.py``, ``fit.py`` and ``submit.py`` never
import it, so nothing that runs on the evaluation server can see the hidden
parameters.  The research prototypes under ``research/`` may also consult the
truth, but only for practice seeds and never as part of a submission.
Use it to compare candidates on the practice seeds (``seed < 1000``)
and to tune the interval floor; never on the evaluation seed.

Example:

    source activate.sh
    python validate.py outputs/fit_L1_seed3_5obs.json --run outputs/run_L1_seed3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from mlm3.column_oracle import ColumnOracle


def score(document: dict, truth: dict) -> dict:
    """Per-parameter error in prior sigma and the challenge's accuracy term."""
    names = document["parameters"]
    theta = np.array(document["theta"], dtype=float)
    prior = np.array(document["prior_sigma"], dtype=float)
    exact = np.array([float(truth[n.rsplit(".", 1)[0]][n.rsplit(".", 1)[1]])
                      for n in names])
    rel = (theta - exact) / prior
    accuracy = np.maximum(0.0, 1.0 - np.abs(rel))
    return {"names": names, "error_sigma": rel, "accuracy": accuracy,
            "mean_accuracy": float(accuracy.mean()),
            "exact": exact, "theta": theta, "prior": prior}


def report(document: dict, truth: dict) -> str:
    s = score(document, truth)
    order = np.argsort(-np.abs(s["error_sigma"]))
    lines = [f"{'parameter':44} {'estimate':>13} {'truth':>13} "
             f"{'error/sigma':>12} {'accuracy':>9}"]
    for i in order:
        lines.append(f"{s['names'][i]:44} {s['theta'][i]:13.6g} "
                     f"{s['exact'][i]:13.6g} {s['error_sigma'][i]:12.3f} "
                     f"{s['accuracy'][i]:9.3f}")
    lines.append("")
    lines.append(f"mean accuracy = {s['mean_accuracy']:.4f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path, help="fit JSON to score")
    parser.add_argument("--level", default=None)
    parser.add_argument("--seed", type=int, default=None,
                        help="practice seed (must be < 1000)")
    args = parser.parse_args(argv)

    document = json.loads(args.document.read_text())
    level = args.level or document.get("level") or "L1"
    seed = args.seed if args.seed is not None else document.get("seed")
    if seed is None or int(seed) >= 1000:
        raise SystemExit("validate.py is for practice seeds only (seed < 1000)")
    truth = ColumnOracle(level, int(seed)).truth()
    print(report(document, truth))


if __name__ == "__main__":
    main()
