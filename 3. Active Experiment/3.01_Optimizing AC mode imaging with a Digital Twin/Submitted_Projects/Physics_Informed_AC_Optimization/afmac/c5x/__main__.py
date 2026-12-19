"""Estimate the tip radius of whatever probe and sample are mounted on the twin.

  py -3.14 -m afmac.c5x [--model results/c5x/model/final.pkl] [--no-geometry]

Refuses to start while another simulation of the account is queued or running. Never changes
the sample or the tip and never requests ground-truth channels. Saves the result to
results/c5x/runs/.
"""
import argparse
import json
import time
from pathlib import Path

from ..client import SmartAFM
from . import estimate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-geometry", action="store_true")
    a = ap.parse_args()
    t = SmartAFM()
    busy = [r for r in t.runs() if r.get("status") in ("queued", "running")]
    if busy:
        print(f"another simulation is {busy[0].get('status')} on this account; not starting")
        return
    res = estimate.estimate_tip(t, model_path=a.model, geometry=not a.no_geometry)
    out = Path(__file__).resolve().parents[2] / "results" / "c5x" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"tip_{time.strftime('%Y%m%d-%H%M%S')}.json"
    p.write_text(json.dumps(res, indent=1, default=float))
    print(f"saved {p}")


if __name__ == "__main__":
    main()
