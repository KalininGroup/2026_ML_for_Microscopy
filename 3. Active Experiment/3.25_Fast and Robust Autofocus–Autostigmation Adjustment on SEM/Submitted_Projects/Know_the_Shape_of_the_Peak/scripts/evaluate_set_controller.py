"""Score a trained set regressor with the kit's own evaluation helper.

Run (from the repo root):  python scripts/evaluate_set_controller.py --run runs/kit0 [--max-steps 50 25 10 5]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sem_fastgym import evaluate_controller

from semafas.controller import SetController


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("external/SEM-FASTGym/data/sem_fastgym_v1"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-steps", type=int, nargs="+", default=[50, 25, 10, 5])
    parser.add_argument("--volumes", nargs="*", default=None, help="default: the run's test volumes")
    parser.add_argument("--tag", default="test")
    args = parser.parse_args()
    meta = json.loads((args.run / "meta.json").read_text())
    vols = args.volumes or meta["fold"]["test"]
    controller = SetController(args.run / "model.pt", device=args.device)
    out = {}
    for budget in args.max_steps:
        started = time.time()
        s = evaluate_controller(controller, args.data, volumes=vols, max_steps=budget,
                                save_csv=args.run / f"episodes_{args.tag}_budget{budget}.csv")
        out[f"budget_{budget}"] = {k: v for k, v in s.items() if not isinstance(v, (dict, list))} | {
            "per_volume_success": {v: round(d["exact_success"], 4) for v, d in s.get("per_volume", {}).items()},
            "seconds": round(time.time() - started, 1)}
        print(budget, json.dumps(out[f"budget_{budget}"]), flush=True)
    (args.run / f"eval_{args.tag}.json").write_text(json.dumps({"volumes": vols, **out}, indent=1))


if __name__ == "__main__":
    main()
