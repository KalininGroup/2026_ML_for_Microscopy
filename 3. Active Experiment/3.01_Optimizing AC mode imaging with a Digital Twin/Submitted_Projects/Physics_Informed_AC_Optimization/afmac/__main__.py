"""Command line: run one challenge on the account's present sample and scan settings.

  py -3.14 -m afmac c1 --fmax-nN 2      best image under a peak-force limit
  py -3.14 -m afmac c2                  stable repulsive mode at the lowest force
  py -3.14 -m afmac c3                  fastest attractive-mode scan
  py -3.14 -m afmac c4                  self-tuning feedback
  py -3.14 -m afmac c5                  sample-independent tip estimation

Prints a JSON summary and saves the full result in results/<challenge>_<time>.json.
"""
import argparse
import json
import time
from pathlib import Path

from . import challenges as ch, core, tipest
from .client import SmartAFM

NM = 1e-9


def main():
    ap = argparse.ArgumentParser(prog="afmac")
    ap.add_argument("challenge", choices=["c1", "c2", "c3", "c4", "c5"])
    ap.add_argument("--fmax-nN", type=float, default=2.0, help="c1: peak force limit (nN)")
    ap.add_argument("--budget-nN", type=float, default=5.0, help="c4: force budget (nN)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    log = (lambda *x: None) if a.quiet else print
    twin = SmartAFM()
    out_dir = Path.cwd() / "results"
    out_dir.mkdir(exist_ok=True)
    if a.challenge == "c5":
        r = tipest.estimate_tip(twin, log=log)
        r.pop("result", None)
        summary = {"radius_nm": r["radius"] / NM, "range_nm": [v / NM for v in r["radius_range"]],
                   "minforce_nN": r["minforce"] / NM, "geometry": r.get("geometry")}
    else:
        f = {"c1": lambda: ch.best_image_under_force(twin, a.fmax_nN * NM, log=log),
             "c2": lambda: ch.lowest_force_repulsive(twin, log=log),
             "c3": lambda: ch.fastest_attractive(twin, log=log),
             "c4": lambda: ch.self_tuning_feedback(twin, f_budget=a.budget_nN * NM, log=log)}[a.challenge]
        r = f()
        r["score"] = core.image_score(r, force_limit=a.fmax_nN * NM if a.challenge == "c1" else None)
        summary = {"final_run": r["run"], "choice": {k: v for k, v in r.get("choice", {}).items() if k != "candidates"},
                   "score": r["score"], "total_seconds": r.get("total_seconds")}
    path = out_dir / f"{a.challenge}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    core.save(r, path)
    print(json.dumps(core.jsonable(summary), indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
