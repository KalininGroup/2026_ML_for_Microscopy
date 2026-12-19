"""Blind-test predictions: stream the organizers' blinded scans and write predictions.csv.

    .\\py.cmd scripts\\make_submission.py --manifest <blind folder>\\manifest.json --scans <blind folder>

This only wraps the organizers' own code/evaluation/blind_submit.py: it puts our detector
on the import path and passes the threshold tau. tau is the official one, calibrated on
all 40 public clean scans and fixed below; override it
with --tau. Scans run one after the other, about 3 s each.

Smoke test on practice scans (no blind package needed):
    .\\py.cmd scripts\\make_submission.py --practice val --limit 5 --out results\\predictions_val_smoke.csv
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from evaluation import blind_submit  # organizers' code

DETECTOR = "tipdet.detectors:CombinedDetector"
# Official tau, calibrated on all 40 public clean scans (results/metrics.json, combined,
# val_official_tau). Fixed here so that re-running evaluate.py cannot change the submission.
TAU = 0.5000168718397554


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", help="blinded scan manifest (JSON)")
    parser.add_argument("--scans", help="folder with the blinded .afmr scans")
    parser.add_argument("--practice", choices=("train", "val"), help="use the public gated scans of this split instead")
    parser.add_argument("--out", default=str(paths.REPO / "predictions.csv"))
    parser.add_argument("--tau", type=float, help="threshold; default: the official tau fixed above")
    parser.add_argument("--limit", type=int, default=0, help="only the first N scans (smoke test)")
    args = parser.parse_args()
    if args.practice:
        folder = paths.CHALLENGE / "data" / "gated" / args.practice
        args.manifest, args.scans = str(folder / "manifest.json"), str(folder)
    if not (args.manifest and args.scans):
        parser.error("give --manifest and --scans, or --practice")
    tau = TAU if args.tau is None else args.tau
    print(f"detector {DETECTOR}, tau {tau:.6f}")
    blind_submit.main(["--detector", DETECTOR, "--manifest", args.manifest, "--scans", args.scans,
                       "--out", args.out, "--tau", repr(float(tau)), "--limit", str(args.limit)])


if __name__ == "__main__":
    main()
