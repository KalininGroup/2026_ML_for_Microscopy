"""Score a version's example predictions with the organisers' score.py and log the result.

    scripts/py scripts/score_examples.py --version v0 --what "baseline: windowed D on the ladder" \
        --in-sample partly

Reads ``results/examples/<version>/`` (written by scripts/make_submission.py), runs score.py
(unmodified, as a subprocess) on examples_bonds and examples_kinetics, prints its output and
appends one row to ``results/tables/scores_log.md``.
"""

from __future__ import annotations

import argparse
import sys

from bondkin.scoring import EXAMPLES_DIR, log_scores, score_examples


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", required=True, help="prediction version, e.g. v0")
    ap.add_argument("--what", required=True, help="one-line description for the log")
    ap.add_argument("--in-sample", required=True, choices=["yes", "no", "partly"],
                    help="were constants or choices of the method tuned on these example movies?")
    ap.add_argument("--no-log", action="store_true", help="print only, do not append to the log")
    args = ap.parse_args(argv)

    if not (EXAMPLES_DIR / args.version).is_dir():
        print(f"no predictions under {EXAMPLES_DIR / args.version}", file=sys.stderr)
        return 1
    res = score_examples(args.version)
    print(res.raw)
    if not args.no_log:
        raw = log_scores(res, args.what, args.in_sample)
        print(f"logged to results/tables/scores_log.md (raw output: {raw.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
