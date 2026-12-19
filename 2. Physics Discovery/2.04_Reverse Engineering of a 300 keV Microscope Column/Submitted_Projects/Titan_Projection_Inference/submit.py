"""Build the challenge's submission JSON from a fit document.

The scorer (``mlm3.column_oracle.score``) wants one ``[value, 1-sigma]``
per hidden parameter, an identifiability verdict per parameter and the number
of acquisitions:

    source activate.sh
    python submit.py outputs/fit_L1_seed3.json --out submission.json --floor 0.15
    python -m mlm3.column_oracle.score submission.json      # practice seed

The claimed sigma is ``max(posterior sigma, floor * prior sigma)``.  The
posterior sigma is the local curvature of the fit (data + prior), i.e. how
much the images pin the parameter down; ``floor`` covers the systematic part
the curvature cannot see (calibration and extractor bias).  The interval score
of the challenge is minimised near ``sigma = |error| / 2``, so claiming the
pure statistical sigma would be overconfident as soon as the estimator has any
bias left.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import fit


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path, help="document written by fit.py")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--floor", type=float, default=0.0,
                        help="minimum claimed sigma, in prior sigma")
    parser.add_argument("--team", default="automatic_alignment")
    parser.add_argument("--identifiability", type=Path, default=None,
                        help="JSON {parameter: well|coarse|not}; defaults to "
                             "the Fisher verdicts of the design")
    args = parser.parse_args(argv)

    document = json.loads(args.fit.read_text())
    out = args.out or args.fit.with_name(
        f"submission_{document['level']}_seed{document['seed']}.json")
    verdicts = None
    if args.identifiability is not None:
        verdicts = json.loads(args.identifiability.read_text())
        unknown = set(verdicts) ^ set(document["parameters"])
        bad = {v for v in verdicts.values()} - {"well", "coarse", "not"}
        if unknown or bad:
            raise SystemExit(f"bad identifiability map: {sorted(unknown)} {sorted(bad)}")
    fit.submission(document, out, team=args.team, floor=args.floor,
                   identifiability=verdicts)

    names = document["parameters"]
    values = document["theta"]
    local = document.get("posterior_sigma") or [0.0] * len(names)
    sig = document["prior_sigma"]
    print(f"level={document['level']} seed={document['seed']} "
          f"acquisitions={document.get('acquisitions')}")
    print(f"{'parameter':40} {'estimate':>12} {'claimed 1s':>11} {'(prior)':>9}")
    for name, value, s, sp in zip(names, values, local, sig):
        print(f"{name:40} {value:12.5g} {max(s, args.floor * sp):11.4g} {sp:9.4g}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
