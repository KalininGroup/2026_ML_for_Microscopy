"""Cross-validated benchmark: our jump controller vs. reference controllers.

    python -m pdafas.run_eval --data ~/SEM-FASTGym/data/sem_fastgym_v1 \
        --repo ~/SEM-FASTGym --folds 0 1 2 3 4 --starts 64

Every method sees the same held-out volumes and the same start points (same seed),
under the official protocol: open-world margin 2, budget 50 images, success only
when it stops exactly on the expert optimum.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from sem_fastgym import evaluate_controller

from . import baselines
from .physctrl import JumpThenPhys, PhysHill, select_band
from .model import PROBE_SETS, PDController, build_tables, train_bundle

KEYS = ("exact_success", "macro_success", "mean_steps", "failure_distance", "wrong_stop", "truncated", "left_area")


def pooled(episodes):
    n = len(episodes)
    succ = [e for e in episodes if e["success"]]
    fail = [e["final_distance"] for e in episodes if not e["success"]]
    by_vol = {}
    for e in episodes:
        by_vol.setdefault(e["volume_id"], []).append(e["success"])
    return {
        "n_episodes": n,
        "exact_success": len(succ) / n,
        "macro_success": float(np.mean([np.mean(v) for v in by_vol.values()])),
        "mean_steps": float(np.mean([e["steps"] for e in episodes])),
        "mean_steps_success": float(np.mean([e["steps"] for e in succ])) if succ else float("nan"),
        "failure_distance": float(np.mean(fail)) if fail else 0.0,
        "wrong_stop": sum(e["outcome"] == "wrong_stop" for e in episodes) / n,
        "truncated": sum(e["outcome"] == "truncated" for e in episodes) / n,
        "left_area": sum(e["outcome"] == "left_area" for e in episodes) / n,
        "mean_start_distance": float(np.mean([e["initial_distance"] for e in episodes])),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data/sem_fastgym_v1")
    ap.add_argument("--repo", required=True, help="SEM-FASTGym repo root (for folds and the RL bundle)")
    ap.add_argument("--folds-file", default=None)
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--starts", type=int, default=64, help="start points per volume (0 = every point)")
    ap.add_argument("--methods", nargs="*", default=["stop", "rl", "phys_hill", "pd_phys", "pd_rl"],
                    help="stop, hill (naive high/low ratio), rl, rl_cv, phys_hill, pd, pd_verify, pd_phys, pd_rl, pd_rl_cv")
    ap.add_argument("--out", default="pdafas_results")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-calibrate", action="store_true")
    ap.add_argument("--rl-cv", default=None,
                    help="per-fold ONNX bundles retrained without the test volumes, e.g. "
                         "~/SEM-FASTGym/outputs/deploy/cv5_fold{fold} (enables rl_cv and pd_rl_cv)")
    ap.add_argument("--probe-set", choices=sorted(PROBE_SETS), default="zxy",
                    help="z = focus +/-2 only (3 images per round); zxy = also stigX/stigY +/-1 (7 per round)")
    ap.add_argument("--tables-only", action="store_true",
                    help="build the spectrum tables and exit (do this once before starting folds in parallel)")
    a = ap.parse_args(argv)

    root, repo, out = Path(a.data).expanduser(), Path(a.repo).expanduser(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path(a.folds_file or repo / "configs" / "folds_cv5.json").read_text())
    folds = {int(f["fold"]): f for f in plan["folds"]}
    starts = None if a.starts == 0 else a.starts

    all_vols = sorted({v for f in folds.values() for v in f["train"] + f["val"]})
    print(f"[1/3] spectrum tables for {len(all_vols)} volumes", flush=True)
    tables = out / "tables_v2"           # covers focus +/-2 and stig +/-1 around every recorded setting
    build_tables(root, all_vols, tables, workers=a.workers)
    if a.tables_only:
        return
    probes = PROBE_SETS[a.probe_set]

    rl = baselines.PretrainedRL(repo) if any(m in ("rl", "pd_rl") for m in a.methods) else None
    episodes = {m: [] for m in a.methods}
    for k in a.folds:
        f = folds[k]
        print(f"[2/3] fold {k}: train on {len(f['train'])}, test on {f['val']}", flush=True)
        bundle = None
        if any(m.startswith("pd") for m in a.methods):
            bundle = train_bundle(root, tables, f["train"], out / "models" / f"fold{k}_{a.probe_set}.pkl",
                                  probes=probes, calibrate=not a.no_calibrate, seed=a.seed)
            print(f"    model ready: {bundle['n_train']} training samples, tau={bundle['tau']}", flush=True)
        hill_phys = None
        if any(m in ("phys_hill", "pd_phys") for m in a.methods):
            band, why = select_band(tables, f["train"])
            hill_phys = PhysHill(band)
            (out / "models").mkdir(parents=True, exist_ok=True)
            (out / "models" / f"fold{k}_band.json").write_text(json.dumps({"band": list(band), **why}, indent=2))
            print(f"    mid band chosen on training volumes: {band} "
                  f"(expert == sharpest in {why['hits']}/{why['n']} training volumes)", flush=True)
        rl_cv = None
        if any(m in ("rl_cv", "pd_rl_cv") for m in a.methods):
            if not a.rl_cv:
                raise SystemExit("rl_cv / pd_rl_cv need --rl-cv PATH_WITH_{fold}")
            rl_cv = baselines.PretrainedRL(repo, Path(a.rl_cv.format(fold=k)).expanduser())
        for m in a.methods:
            ctrl = {
                "stop": baselines.stop_at_start,
                "hill": baselines.coordinate_hill_climb,
                "rl": rl,
                "pd_verify": PDController(bundle["models"], probes=probes, tau=None) if bundle else None,
                "pd": PDController(bundle["models"], probes=probes, tau=bundle["tau"]) if bundle else None,
                "pd_rl": baselines.JumpThenRL(PDController(bundle["models"], probes=probes), rl) if bundle else None,
                "rl_cv": rl_cv,
                "phys_hill": hill_phys,
                "pd_phys": JumpThenPhys(PDController(bundle["models"], probes=probes), hill_phys) if bundle else None,
                "pd_rl_cv": baselines.JumpThenRL(PDController(bundle["models"], probes=probes), rl_cv) if bundle else None,
            }[m]
            t0 = time.time()
            s = evaluate_controller(ctrl, root, volumes=f["val"], max_starts_per_volume=starts,
                                    seed=a.seed, mode="simulator", save_csv=out / "episodes" / f"{m}_fold{k}.csv")
            episodes[m] += s["episodes"]
            print(f"    {m:10s} success={s['exact_success']:.3f} steps={s['mean_steps']:.2f} "
                  f"wrong_stop={s['wrong_stop']:.3f} left={s['left_area']:.3f} ({time.time() - t0:.0f}s)",
                  flush=True)

    print("[3/3] pooled over folds", flush=True)
    rows = []
    for m, eps in episodes.items():
        if eps:
            name = f"{m}[{a.probe_set}]" if m.startswith("pd") else m
            rows.append({"method": name, **pooled(eps)})
    with (out / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps({"folds": a.folds, "starts_per_volume": a.starts, "rows": rows}, indent=2))
    hdr = "| method | success | macro success | mean images | images when successful | wrong stop | left area | fail dist |"
    print(hdr)
    print("|---" * 8 + "|")
    for r in rows:
        print(f"| {r['method']} | {r['exact_success']:.3f} | {r['macro_success']:.3f} | {r['mean_steps']:.2f} | "
              f"{r['mean_steps_success']:.2f} | {r['wrong_stop']:.3f} | {r['left_area']:.3f} | {r['failure_distance']:.2f} |")


if __name__ == "__main__":
    main()
