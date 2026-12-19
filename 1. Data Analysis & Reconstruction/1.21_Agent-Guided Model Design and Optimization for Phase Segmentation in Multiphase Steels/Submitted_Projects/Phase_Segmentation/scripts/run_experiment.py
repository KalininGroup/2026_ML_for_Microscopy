"""Run one try for a track and append it to the logbook (B0, B1; the agents call
run_experiment() directly).

B0, one seed:
    python scripts/run_experiment.py --track B0 --seed 0

B1, one try (write the hypothesis before you run it):
    python scripts/run_experiment.py --track B1 --actor Daniel \\
        --set <setting>=<value> [--set ...] \\
        --hypothesis "<what you expect to change, and why>" \\
        --idea "<short name>" --source "<paper id, or 'own reasoning'>" --human-minutes <n>

Smoke test on the hub (1 epoch, no logbook row):
    python scripts/run_experiment.py --track smoke --max-epochs 1 --no-log

Prints the validation scores and the D4 keep/revert decision against the best
kept row of the same track (before any is kept: the B0 mean over seeds). B0 rows
are logged as "baseline". Run it from the repo root.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from mh3._deps import append_row, read_rows  # noqa: E402
from mh3.config import B0_CONFIG, keep_change, parse_setting, validate_config  # noqa: E402
from mh3.runner import run_experiment  # noqa: E402

SCORE_KEYS = ("iou_martensite", "iou_ferrite", "miou", "precision_martensite",
              "recall_martensite", "frac_err_pp", "frac_mae_pp", "n_images")


def best_kept(rows):
    kept = [r for r in rows if r.get("decision") == "keep" and r.get("val")]
    return max(kept, key=lambda r: r["val"]["iou_martensite"]) if kept else None


def b0_mean():
    """Mean validation scores of the successful B0 rows, the starting point of every track."""
    ok = [r["val"] for r in read_rows("B0") if r.get("status") == "ok" and r.get("val")]
    if not ok:
        return None
    return {k: sum(v[k] for v in ok) / len(ok) for k in ("iou_martensite", "frac_mae_pp")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", required=True, help="B0, B1, B2, B3, or e.g. smoke")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="change one menu setting from B0 (repeatable)")
    ap.add_argument("--from-best", action="store_true",
                    help="start from the best kept config of this track instead of B0")
    ap.add_argument("--actor", default=os.environ.get("USER", "human"))
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--idea", default="")
    ap.add_argument("--source", action="append", default=[], help="paper id or 'own reasoning'")
    ap.add_argument("--human-minutes", type=float, default=None, help="B1: thinking/reading/analysis time")
    ap.add_argument("--max-epochs", type=int, default=None, help="smoke tests only")
    ap.add_argument("--budget-s", type=float, default=None, help="smoke tests only (default 480)")
    ap.add_argument("--no-log", action="store_true", help="don't write a logbook row")
    ap.add_argument("--no-pretrained", action="store_true", help="offline tests only")
    args = ap.parse_args()

    rows = read_rows(args.track)
    start = dict(B0_CONFIG)
    if args.from_best and best_kept(rows):
        start = dict(best_kept(rows)["config"])
    change = dict(parse_setting(s) for s in args.set)
    config = validate_config({**start, **change})

    print(f"track {args.track}, try {len(rows) + 1}, seed {args.seed}")
    print("change:", change or "none (B0 config)")
    result = run_experiment(config, args.track, seed=args.seed, idea=args.idea,
                            sources=args.source, actor=args.actor,
                            max_epochs=args.max_epochs, budget_s=args.budget_s,
                            pretrained=not args.no_pretrained)
    print(f"status {result.status}, run {result.run_id}, "
          f"GPU {result.gpu_seconds:.0f} s, wall {result.wall_seconds:.0f} s")

    # Log every score the scoring module returns (T2 adds ferrite, boundary and region
    # scores); per-image values stay in the run's scores_val.json.
    val = {k: v for k, v in result.val.items() if k != "per_image"} if result.val else None
    if result.status != "ok":
        decision, reason = "failed", (result.error or "")[-600:]
        print(reason)
    else:
        for k in SCORE_KEYS:
            print(f"  {k:<22} {val[k]:.4f}" if isinstance(val[k], float) else f"  {k:<22} {val[k]}")
        if args.track == "B0":
            decision, reason = "baseline", "B0 seed run"
        else:
            ref = best_kept(rows)
            ref_val = ref["val"] if ref else b0_mean()
            keep, reason = keep_change(val, ref_val)
            if ref is None and ref_val is not None:
                reason += " (vs B0 mean over seeds)"
            decision = "keep" if keep else "revert"
        print("  (all scores: scores_val.json in the run folder)")
        print(f"keep rule: {decision} ({reason})")

    if args.no_log:
        return
    append_row(args.track, {
        "run_id": result.run_id,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "track": args.track,
        "try": len(rows) + 1,
        "seed": args.seed,
        "actor": args.actor,
        "hypothesis": args.hypothesis,
        "idea": args.idea,
        "sources": args.source,
        "change": change,
        "config": config,
        "status": result.status,
        "val": val,
        "gpu_seconds": result.gpu_seconds,
        "human_minutes": args.human_minutes,
        "llm": None,
        "decision": decision,
        "decision_reason": reason,
    })
    print("logbook:", os.path.join(os.environ.get("MH3_RESULTS", "results"), "logbook", f"{args.track}.jsonl"))


if __name__ == "__main__":
    main()
