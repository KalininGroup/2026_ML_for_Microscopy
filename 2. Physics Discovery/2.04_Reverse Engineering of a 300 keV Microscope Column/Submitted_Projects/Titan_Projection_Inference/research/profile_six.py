"""Is there a barrier in the subspace of the six badly estimated parameters?

The archived submission splits into twelve parameters at 0.7531 mean accuracy
and six at 0.0547 (section 6.6 of docs/INFORME_ANALISIS_Y_HALLAZGOS.md).  The
straight profile from the archive to the truth through all eighteen parameters
climbs about 32x before falling, so a local descent cannot cross it.  But that
profile moves the twelve good parameters too, and they are already right.

This diagnostic evaluates the *direct* objective at four points that isolate
the two groups, so the barrier question can be answered for the six alone:

* ``archive``            -- the archived theta (reference: cost 164.793)
* ``six_at_truth``       -- twelve archived + six moved to their true values
* ``twelve_at_truth``    -- six archived + twelve moved to their true values
* ``truth``              -- the hidden truth (reference: cost 102.655)

If ``six_at_truth`` is close to ``truth`` and below ``archive``, the six are
reachable on their own and a blockwise descent has a route; if it sits above
``archive``, moving the six alone is not the way and the barrier is
genuinely coupled.

It reads ``ColumnOracle.truth()`` and is therefore restricted to practice
seeds (seed < 1000), exactly like ``validate.py``.  Nothing here is part of
a submission.

Example::

    source activate.sh
    python research/profile_six.py --json outputs/profile_six.json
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
BAD_TOLERANCE = 0.5          # accuracy below this marks a "bad" parameter


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_document(path: Path) -> tuple[np.ndarray, list[str], np.ndarray]:
    document = json.loads(path.read_text())
    return (np.asarray(document["theta"], dtype=float),
            list(document["parameters"]),
            np.asarray(document["prior_sigma"], dtype=float))


def as_keys(names: list[str]) -> list[tuple[str, str]]:
    """``fit.parameter_names`` returns (component, key) pairs, not strings."""
    return [tuple(n.split(".", 1)) for n in names]  # type: ignore[misc]


def exact_values(names: list[str], truth: dict) -> np.ndarray:
    return np.array([float(truth[n.rsplit(".", 1)[0]][n.rsplit(".", 1)[1]])
                     for n in names])


def accuracy_of(theta: np.ndarray, exact: np.ndarray, prior: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, 1.0 - np.abs((theta - exact) / prior))


def evaluate(run_dir: Path, obs_path: Path, *, theta: np.ndarray,
             keys: list[tuple[str, str]], seeds: tuple[int, ...],
             workers: int) -> dict[str, Any]:
    """Coste directo de un punto, con la calibracion regenerada en ese punto."""
    fit.set_observables("full")
    document = json.loads(obs_path.read_text())
    raw = fit.measured_vector(document)
    angle_reference = fit.measured_angle_reference(document)
    sigma = np.broadcast_to(np.array(fit.SIGMA, dtype=float), raw.shape).copy()
    usable = np.isfinite(raw)

    def payload(point: np.ndarray) -> tuple[str, dict, tuple[int, ...], float | None]:
        return (str(run_dir), {p: float(v) for p, v in zip(keys, point)},
                tuple(seeds), angle_reference)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        sim = list(pool.map(fit._simulate_task, [payload(theta)]))[0]

    required = usable & np.isfinite(sim)
    data, cost, nvalid = fit.direct_cost(sim, raw, sigma, usable,
                                         np.zeros(len(keys)), required)
    return {"cost": cost, "data_cost": data, "rows_used": int(nvalid),
            "rows_total": int(raw.size)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--observables", type=Path, default=DEFAULT_OBS)
    parser.add_argument("--start", type=Path, default=DEFAULT_START)
    parser.add_argument("--seed", type=int, default=3,
                        help="practice seed, must be < 1000")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.seed >= 1000:
        raise SystemExit("this diagnostic reads truth(): seed must be < 1000")

    fit.set_observables("full")
    theta0, names, prior = load_document(args.start)
    truth = ColumnOracle("L1", args.seed).truth()
    exact = exact_values(names, truth)
    acc0 = accuracy_of(theta0, exact, prior)
    bad = acc0 < BAD_TOLERANCE
    good = ~bad
    seeds = fit.calibrate.DEFAULT_SEEDS[: max(1, args.seeds)]

    print(f"parametros malos ({int(bad.sum())}):")
    for j in np.where(bad)[0]:
        print(f"   {names[j]:38s} acc={acc0[j]:.4f} err={((theta0-exact)/prior)[j]:+.3f} sigma_p")
    print(f"parametros buenos ({int(good.sum())}): media={acc0[good].mean():.4f}")

    points = {
        "archive": theta0,
        "six_at_truth": np.where(bad, exact, theta0),
        "twelve_at_truth": np.where(good, exact, theta0),
        "truth": exact,
    }

    rows = []
    for label, point in points.items():
        result = evaluate(args.run.resolve(), args.observables.resolve(),
                          theta=point, keys=as_keys(names), seeds=seeds,
                          workers=args.workers)
        result["point"] = label
        result["accuracy"] = float(accuracy_of(point, exact, prior).mean())
        rows.append(result)
        print(f"  {label:16s} coste={result['cost']:12.6g} "
              f"filas={result['rows_used']:4d} accuracy={result['accuracy']:.4f}")

    by_label = {row["point"]: row for row in rows}
    verdict = {
        "six_at_truth_below_archive":
            by_label["six_at_truth"]["cost"] < by_label["archive"]["cost"],
        "six_at_truth_near_truth":
            by_label["six_at_truth"]["cost"] <= 1.25 * by_label["truth"]["cost"],
        "barrier_in_six": by_label["six_at_truth"]["cost"] > 1.25 * by_label["truth"]["cost"],
    }
    print("\nveredicto:", json.dumps(verdict))

    if args.json:
        result = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "level": "L1",
            "seed": args.seed,
            "obs_set": "full",
            "seeds": list(seeds),
            "bad_tolerance_accuracy": BAD_TOLERANCE,
            "bad_parameters": [names[j] for j in np.where(bad)[0]],
            "good_parameters": [names[j] for j in np.where(good)[0]],
            "bad_accuracy_mean": float(acc0[bad].mean()),
            "good_accuracy_mean": float(acc0[good].mean()),
            "start_accuracy": float(acc0.mean()),
            "rows": rows,
            "verdict": verdict,
            "provenance": {
                "code": "research/profile_six.py",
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
