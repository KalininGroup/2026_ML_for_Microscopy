"""Challenge 1 on an unknown sample: the sample and scan already set on the twin are used as
they are; only scan, tune and force settings are changed.

  py -3.14 -m afmac.c1x --fmax-nN 2 --algo B      (A = original, B = improved, C = Bayesian)

Requests instrument channels only (no Truth). Saves results/c1x/runs/<time>_<algo>.json.
"""
import argparse
import json
import time
from pathlib import Path

from afmac import core
from afmac.client import SmartAFM
from afmac.c1x import runner

NM = 1e-9


def main():
    ap = argparse.ArgumentParser(prog="afmac.c1x")
    ap.add_argument("--fmax-nN", type=float, required=True, help="peak force limit (nN)")
    ap.add_argument("--algo", choices=["A", "B", "C"], default="B")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    log = (lambda *x: None) if a.quiet else print
    r = runner.run(SmartAFM(), a.fmax_nN * NM, algo=a.algo, log=log)
    out = Path(__file__).resolve().parents[2] / "results" / "c1x" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{time.strftime('%Y%m%d-%H%M%S')}_{a.algo}.json"
    core.save(r, path)
    ch = {k: v for k, v in r["choice"].items() if k in ("A0", "r", "gain", "rate", "feasible", "lines")}
    print(json.dumps(core.jsonable(dict(final_run=r["run"], choice=ch, ledger=r["ledger"])), indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
