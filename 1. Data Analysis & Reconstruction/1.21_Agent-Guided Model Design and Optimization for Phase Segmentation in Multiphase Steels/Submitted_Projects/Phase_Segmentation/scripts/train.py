"""Subprocess entry point used by mh3.runner. Not meant to be run by hand.

    python scripts/train.py --run-dir results/runs/<run_id>
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from mh3.train import train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    meta = train(args.run_dir)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
