"""Score the peak-template controller on images with the kit's own evaluator.

Uses the settings chosen by scripts/peak_search_select.py for the same fold and budget.
Run from the repo root:
  python scripts/evaluate_peak_controller.py --select outputs/peak_select_kit0.json --budget 25
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sem_fastgym import evaluate_controller

from semafas.offline import KIT, template_of
from semafas.peak_controller import PeakController


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--max-starts", type=int, default=None, help="starts per volume (default: all)")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/peak_eval"))
    args = parser.parse_args()
    chosen = json.loads(args.select.read_text())
    settings = chosen["budgets"][str(args.budget)]["chosen"]
    controller = PeakController(template_of(chosen["train"], tensors=chosen.get("direction", False)), **settings)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{chosen['fold']}_budget{args.budget}" + ("_direction" if chosen.get("direction") else "")
    started = time.time()
    s = evaluate_controller(controller, KIT / "data/sem_fastgym_v1", volumes=chosen["test"], max_steps=args.budget,
                            max_starts_per_volume=args.max_starts, save_csv=args.out_dir / f"{stem}.csv")
    out = {"fold": chosen["fold"], "budget": args.budget, "settings": settings,
           **{k: v for k, v in s.items() if not isinstance(v, (dict, list))},
           "per_volume_success": {v: round(d["exact_success"], 4) for v, d in s.get("per_volume", {}).items()},
           "offline_success": chosen["budgets"][str(args.budget)]["test"]["success"],
           "seconds": round(time.time() - started, 1)}
    (args.out_dir / f"{stem}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
