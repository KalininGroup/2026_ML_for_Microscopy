"""Fit the deployable controller on ALL 40 volumes of SEM-FASTGym V1.0.

    python -m pdafas.train_deploy --data ~/SEM-FASTGym/data/sem_fastgym_v1 --repo ~/SEM-FASTGym \
        --tables results_cv5/tables_v2 --out deploy [--evaluate]

This is the counterpart of the authors' deployment PPO bundle: the three jump classifiers are
fitted on every recorded setting of every volume and the refine band is chosen on all 40
volumes. It is the model to take to a microscope.

It has seen every volume, so its score on SEM-FASTGym V1.0 is NOT an estimate of how it
generalises. ``--evaluate`` runs it anyway, from the same start points as the cross-validated
table, only so that it can be set beside the authors' bundle, which has also seen every volume.
Every held-out number in the README comes from the per-fold models, never from this one.

Use it:
    from pdafas.train_deploy import load_controller
    controller = load_controller("deploy/pdafas_all40.pkl.gz")
    controller(sim)          # sim: sem_fastgym.SEMSimulator after reset(), or evaluate_controller(controller, ...)
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import time
from pathlib import Path

import numpy as np

from .model import PROBE_SETS, PDController, fit_models, training_set
from .physctrl import JumpThenPhys, PhysHill, select_band

PROBES = PROBE_SETS["z"]


def load_controller(path):
    with gzip.open(Path(path).expanduser(), "rb") as fh:
        b = pickle.load(fh)
    return JumpThenPhys(PDController(b["models"], probes=b["probes"]), PhysHill(tuple(b["band"])))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--tables", default="results_cv5/tables_v2")
    ap.add_argument("--out", default="deploy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--evaluate", action="store_true", help="in-sample run from the cross-validation start points")
    ap.add_argument("--starts", type=int, default=64)
    a = ap.parse_args(argv)
    root, repo, out = Path(a.data).expanduser(), Path(a.repo).expanduser(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((repo / "configs" / "folds_cv5.json").read_text())
    vols = sorted({v for f in plan["folds"] for v in f["train"] + f["val"]})
    bundle_path = out / "pdafas_all40.pkl.gz"

    if not bundle_path.is_file():
        t0 = time.time()
        X, Y = training_set(a.tables, vols, PROBES)
        models = fit_models(X, Y, a.seed)
        band, why = select_band(a.tables, vols)
        with gzip.open(bundle_path, "wb") as fh:
            pickle.dump({"models": models, "band": list(band), "probes": PROBES}, fh)
        meta = {"model_id": "pdafas_jump_refine_all40", "dataset": "SEM-FASTGym V1.0 (DOI: 10.5281/zenodo.25042491)",
                "trained_on": vols, "n_volumes": len(vols), "n_training_settings": int(len(X)),
                "probes": [list(p) for p in PROBES], "refine_band": list(band),
                "band_matches_expert_optimum": f"{why['hits']}/{why['n']} volumes", "seed": a.seed,
                "fit_seconds": round(time.time() - t0),
                "warning": "Has seen every volume: do not report its SEM-FASTGym V1.0 score as held-out."}
        (out / "pdafas_all40.json").write_text(json.dumps(meta, indent=2))
        print(f"fitted on {len(vols)} volumes, {len(X)} settings, band {band} "
              f"({why['hits']}/{why['n']}), {meta['fit_seconds']}s -> {bundle_path}")

    if a.evaluate:
        from sem_fastgym import evaluate_controller

        ctrl = load_controller(bundle_path)
        eps = []
        for f in sorted(plan["folds"], key=lambda f: int(f["fold"])):       # same start points as run_eval
            s = evaluate_controller(ctrl, root, volumes=f["val"], max_starts_per_volume=a.starts or None, seed=a.seed,
                                    mode="simulator", save_csv=out / "episodes" / f"pd_phys_all40_fold{f['fold']}.csv")
            eps += s["episodes"]
            print(f"  fold {f['fold']} volumes: success={s['exact_success']:.3f} images={s['mean_steps']:.2f}", flush=True)
        ok = np.mean([e["success"] for e in eps])
        st = np.mean([e["steps"] for e in eps])
        line = (f"All-40 controller, in-sample, {len(eps)} runs: exact success {100 * ok:.1f}%, {st:.1f} images per run. "
                "Not a held-out result.")
        (out / "insample.md").write_text(line + "\n")
        print(line)


if __name__ == "__main__":
    main()
