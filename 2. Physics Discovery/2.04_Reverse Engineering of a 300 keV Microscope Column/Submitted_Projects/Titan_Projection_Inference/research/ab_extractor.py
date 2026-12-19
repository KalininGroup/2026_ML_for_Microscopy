"""Which extractor produced the model-stage cost?  A/B of ``calibrate.py``.

The archived model-stage artifact reports ``cost=952014`` on iteration 0 while
the current pipeline reports ``380156`` from the same nominal start, the same
observable set (``core``), the same ``solve()``, the same constants and the
same ``DEFAULT_SEEDS``.  The one remaining difference is the calibration
operator: ``calibrate.image_observables`` is called with ``ensemble=False``
today, while the artifact was produced when the ensemble was the default.

This script evaluates the model-stage objective at the nominal column under
both calibrations against both observables documents, without running the
solver.  It reads no hidden truth, so it is safe on any seed.

Example::

    source activate.sh
    python research/ab_extractor.py --json outputs/ab_extractor.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fit  # noqa: E402

DEFAULT_RUN = ROOT / "outputs" / "run_L1_seed3"
DOCS = {
    "fast_single": ROOT / "outputs" / "observables_L1_seed3.json",
    "ensemble_12": (Path.home() / "proyectos/microscopia/EDMORE/challenges"
                    / "column-reverse-engineering/ult_sol/outputs"
                    / "observables_L1_seed3.json"),
}
CALIBRATIONS = {
    "fast_single": ROOT / "outputs" / "calibration_fast_L1_seed3.json",
    "ensemble_12": ROOT / "outputs" / "calibration_ensemble_L1_seed3.json",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_stage_cost(calibration_path: Path, doc_path: Path,
                     *, obs_set: str, seeds: tuple[int, ...]) -> dict[str, Any]:
    """Coste del objetivo de modelo en el nominal con esa calibracion."""
    fit.set_observables(obs_set)
    calibration = json.loads(calibration_path.read_text())
    shot_ids = [item["shot_id"] for item in calibration["settings"]]
    raw = fit.measured_vector(json.loads(doc_path.read_text()))
    shape = raw.shape
    sim = fit.simulated_vector(calibration, shot_ids, shape)

    usable = np.isfinite(raw) & np.isfinite(sim)
    residual = np.where(usable, (sim - raw) / np.array(fit.SIGMA), 0.0)
    cost = 0.5 * float((residual ** 2).sum())
    return {
        "calibration": str(calibration_path),
        "observables": str(doc_path),
        "obs_set": obs_set,
        "rows_base": int(np.isfinite(raw).sum()),
        "rows_simulated": int(np.isfinite(sim).sum()),
        "rows_used": int(usable.sum()),
        "rows_total": int(raw.size),
        "cost": cost,
        "cost_by_observable": [
            {"name": name,
             "cost": 0.5 * float((residual[:, j] ** 2).sum()),
             "rows": int(usable[:, j].sum())}
            for j, name in enumerate(fit.OBSERVABLES)
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obs-set", choices=("core", "full"), default="core")
    parser.add_argument("--seeds", type=int, default=len(fit.calibrate.DEFAULT_SEEDS))
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    seeds = fit.calibrate.DEFAULT_SEEDS[: max(1, args.seeds)]
    rows = []
    for cal_name, cal_path in CALIBRATIONS.items():
        if not cal_path.exists():
            print(f"  falta {cal_path}")
            continue
        for doc_name, doc_path in DOCS.items():
            if not doc_path.exists():
                print(f"  falta {doc_path}")
                continue
            row = model_stage_cost(cal_path, doc_path,
                                   obs_set=args.obs_set, seeds=seeds)
            row["calibration_kind"] = cal_name
            row["observables_kind"] = doc_name
            rows.append(row)
            print(f"cal={cal_name:12s} doc={doc_name:12s} "
                  f"filas={row['rows_used']:4d}/{row['rows_total']} "
                  f"coste={row['cost']:.6g}")

    print("\nreferencias: historico=952014.557  actual=380156")
    if args.json:
        result = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "obs_set": args.obs_set,
            "seeds": list(seeds),
            "rows": rows,
            "references": {"historical_artifact_cost": 952014.5574433495,
                           "current_pipeline_cost": 380156.0},
            "provenance": {
                "code": "research/ab_extractor.py",
                "script_sha256": sha256(Path(__file__)),
                "source_file_sha256": {
                    name: sha256(ROOT / name)
                    for name in ("fit.py", "calibrate.py", "measure.py")
                },
                "calibration_sha256": {
                    name: sha256(path) for name, path in CALIBRATIONS.items()
                    if path.exists()
                },
                "observables_sha256": {
                    name: sha256(path) for name, path in DOCS.items()
                    if path.exists()
                },
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "platform": platform.platform(),
                "reads_truth": False,
            },
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(f"\nSaved: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
