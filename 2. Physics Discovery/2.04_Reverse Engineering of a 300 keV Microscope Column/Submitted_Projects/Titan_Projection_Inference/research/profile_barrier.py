"""Where does the barrier between the archive and the truth actually live?

The straight profile from the archived theta to the truth climbs about 32x
before falling (section 6.1 of docs/INFORME_ANALISIS_Y_HALLAZGOS.md), so no
local descent can cross it.  Whether that barrier is *crossable at all*
depends on its shape: if a handful of entries with enormous residuals create
it, a robust loss flattens it and the descent has a route; if it is spread
over the whole measurement, no reweighting helps and the barrier is genuine
geometry of the 18-dimensional landscape.

This script evaluates the direct objective along the straight line and
decomposes every point by observable and by the worst individual entries, so
the two cases can be told apart.  It reads ``ColumnOracle.truth()`` and is
therefore restricted to practice seeds (seed < 1000).

Example::

    source activate.sh
    python research/profile_barrier.py --json outputs/profile_barrier.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fit  # noqa: E402
from mlm3.column_oracle import ColumnOracle  # noqa: E402

DEFAULT_RUN = ROOT / "outputs" / "run_L1_seed3"
DEFAULT_OBS = ROOT / "outputs" / "observables_L1_seed3.json"
DEFAULT_START = ROOT / "artifacts" / "fit_L1_seed3_best.json"
ALPHAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
TOP_ENTRIES = 8


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--observables", type=Path, default=DEFAULT_OBS)
    parser.add_argument("--start", type=Path, default=DEFAULT_START)
    parser.add_argument("--seed", type=int, default=3,
                        help="practice seed, must be < 1000")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.seed >= 1000:
        raise SystemExit("this diagnostic reads truth(): seed must be < 1000")

    fit.set_observables("full")
    start_doc = json.loads(args.start.read_text())
    theta0 = np.asarray(start_doc["theta"], dtype=float)
    names = list(start_doc["parameters"])
    truth = ColumnOracle("L1", args.seed).truth()
    exact = np.array([float(truth[n.rsplit(".", 1)[0]][n.rsplit(".", 1)[1]])
                      for n in names])
    keys = [tuple(n.split(".", 1)) for n in names]

    document = json.loads(args.observables.read_text())
    raw = fit.measured_vector(document)
    angle_reference = fit.measured_angle_reference(document)
    sigma = np.broadcast_to(np.array(fit.SIGMA, dtype=float), raw.shape).copy()
    usable = np.isfinite(raw)
    seeds = fit.calibrate.DEFAULT_SEEDS[: max(1, args.seeds)]

    points = [theta0 + a * (exact - theta0) for a in ALPHAS]

    def payload(point: np.ndarray) -> tuple[str, dict, tuple[int, ...], float | None]:
        return (str(args.run.resolve()),
                {p: float(v) for p, v in zip(keys, point)},
                tuple(seeds), angle_reference)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        sims = list(pool.map(fit._simulate_task, [payload(p) for p in points]))

    rows = []
    for alpha, sim in zip(ALPHAS, sims):
        ok = usable & np.isfinite(sim)
        r = np.where(ok, (sim - raw) / sigma, 0.0)
        per_entry = 0.5 * r ** 2
        cost = float(per_entry.sum())
        by_observable = [
            {"name": name, "cost": float(per_entry[:, j].sum()),
             "rows": int(ok[:, j].sum()),
             "max_abs_residual_sigma": float(np.abs(r[ok[:, j], j]).max())
             if ok[:, j].any() else 0.0}
            for j, name in enumerate(fit.OBSERVABLES)
        ]
        flat = [(float(per_entry[i, j]), i, j, float(r[i, j]))
                for i in range(raw.shape[0]) for j in range(raw.shape[1])
                if ok[i, j]]
        flat.sort(reverse=True)
        worst = [{"shot_id": document["shots"][i]["shot_id"],
                  "observable": fit.OBSERVABLES[j],
                  "residual_sigma": res, "cost": c}
                 for c, i, j, res in flat[:TOP_ENTRIES]]
        share_top1 = worst[0]["cost"] / cost if cost > 0 else 0.0
        share_top5 = sum(w["cost"] for w in worst[:5]) / cost if cost > 0 else 0.0
        row = {"alpha": alpha, "cost": cost, "rows_used": int(ok.sum()),
               "by_observable": by_observable, "worst_entries": worst,
               "share_of_cost_in_worst_entry": share_top1,
               "share_of_cost_in_worst_5_entries": share_top5}
        rows.append(row)
        print(f"alpha={alpha:.2f} coste={cost:12.6g} filas={int(ok.sum()):4d} "
              f"peor_1={share_top1:6.1%} peor_5={share_top5:6.1%}")
        for entry in worst[:3]:
            print(f"      {entry['shot_id']:16s} {entry['observable']:20s} "
                  f"{entry['residual_sigma']:+9.2f} sigma  "
                  f"({entry['cost']:.4g})")

    peak = max(rows, key=lambda row: row["cost"])
    print(f"\npico de la barrera: alpha={peak['alpha']:.2f} coste={peak['cost']:.6g} "
          f"peor_5={peak['share_of_cost_in_worst_5_entries']:.1%}")
    verdict = {
        "barrier_is_concentrated":
            peak["share_of_cost_in_worst_5_entries"] > 0.5,
        "peak_over_archive": peak["cost"] / rows[0]["cost"],
        "archive_cost": rows[0]["cost"],
        "truth_cost": rows[-1]["cost"],
    }
    print("veredicto:", json.dumps(verdict))

    if args.json:
        result = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "level": "L1",
            "seed": args.seed,
            "obs_set": "full",
            "seeds": list(seeds),
            "alphas": list(ALPHAS),
            "rows": rows,
            "verdict": verdict,
            "provenance": {
                "code": "research/profile_barrier.py",
                "script_sha256": sha256(Path(__file__)),
                "source_file_sha256": {
                    name: sha256(ROOT / name)
                    for name in ("fit.py", "calibrate.py", "measure.py")
                },
                "start_sha256": sha256(args.start),
                "observables_sha256": sha256(args.observables),
                "manifest_sha256": sha256(args.run / "manifest.json"),
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "platform": platform.platform(),
                "reads_truth": True,
                "practice_seed_only": True,
            },
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(f"\nSaved: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
