"""Local Fisher bound of the *direct* objective at a chosen point.

``diagnose_observables.py`` reports the prior-regularised Cramer--Rao bound at
the **nominal** column, where every parameter comes out ``well`` with a ratio of
0.005--0.09.  The archived solution nevertheless misses six parameters by up to
2.2 prior sigma, so the nominal linearisation clearly does not describe the
landscape where the estimator actually lands.

This diagnostic answers the question the nominal bound cannot: at a point we
already reach, are the badly estimated parameters **locally invisible** (the
measurement cannot see them -> the fix is a new observable) or **locally sharp
but globally folded** (the fit could determine them -> the fix is the search)?

It differentiates the measurement operator itself, exactly as ``fit_direct``
does: one simulation at the point, one per parameter as a forward-difference
probe, all in a single process-pool wave.  No hidden truth is read, so it is
safe to run on any seed; compare against ``validate.py`` offline when the seed
is a practice seed.

Example::

    source activate.sh
    python research/local_fisher.py --start artifacts/fit_L1_seed3_best.json \
        --json outputs/local_fisher_archived.json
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

import fit  # noqa: E402  (needs ROOT on sys.path)
from mlm3.column_oracle.identifiability import NominalModel  # noqa: E402

DEFAULT_RUN = ROOT / "outputs" / "run_L1_seed3"
DEFAULT_OBS = ROOT / "outputs" / "observables_L1_seed3.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_theta(path: Path) -> np.ndarray:
    document = json.loads(path.read_text())
    theta = document.get("theta")
    if theta is None:
        raise ValueError(f"{path} has no 'theta'")
    return np.asarray(theta, dtype=float)


def local_fisher(run_dir: Path, observables_path: Path, *, start: np.ndarray,
                 obs_set: str, seeds: tuple[int, ...], workers: int,
                 fd: float, quiet: bool) -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor

    fit.set_observables(obs_set)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    level = manifest.get("level") or "L1"
    document = json.loads(observables_path.read_text())
    raw = fit.measured_vector(document)
    angle_reference = fit.measured_angle_reference(document)
    sigma = np.broadcast_to(np.array(fit.SIGMA, dtype=float), raw.shape).copy()
    usable = np.isfinite(raw)

    model = NominalModel(level)
    model.set_params({})
    names = fit.parameter_names(model)
    nom, sig, lo, hi = fit.prior_box(model, names)

    theta = np.clip(np.asarray(start, dtype=float), lo, hi)
    u = (theta - nom) / sig

    def payload(point: np.ndarray) -> tuple[str, dict, tuple[int, ...], float | None]:
        values = np.clip(nom + point * sig, lo, hi)
        return (str(run_dir), {p: float(v) for p, v in zip(names, values)},
                tuple(seeds), angle_reference)

    def run(points: list[np.ndarray]) -> list[np.ndarray]:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fit._simulate_task, [payload(p) for p in points]))

    sim = run([u])[0]
    baseline = usable & np.isfinite(sim)

    probes = []
    upper = (hi - nom) / sig
    for j in range(len(names)):
        point = u.copy()
        point[j] = min(point[j] + fd, float(upper[j]))
        probes.append(point)
    jsims = run(probes)

    # Same rule as fit_direct: differentiate only where the baseline and every
    # probe agree, a subset of the baseline mask, so the linearisation never
    # sees a row the objective would reject.
    ok = baseline.copy()
    for jsim in jsims:
        ok &= np.isfinite(jsim)

    jacobian = np.zeros(sim.shape + (len(names),))
    for j in range(len(names)):
        step = probes[j][j] - u[j]
        if step <= 0:
            continue
        jacobian[:, :, j] = np.where(ok, (jsims[j] - sim) / step, 0.0)

    jw = (jacobian / sigma[:, :, None]).reshape(-1, len(names))
    precision = jw.T @ jw + np.eye(len(names))
    covariance = np.linalg.inv(precision)
    posterior = np.sqrt(np.clip(np.diag(covariance), 0.0, None))

    residual = np.where(ok, (sim - raw) / sigma, 0.0)
    data_cost = 0.5 * float((residual ** 2).sum())
    prior_cost = 0.5 * float(u @ u)

    rows = []
    for j, (component, key) in enumerate(names):
        rows.append({
            "parameter": f"{component}.{key}",
            "posterior_sd_prior_sigma": float(posterior[j]),
            "prior_sigma": float(sig[j]),
            "value": float(theta[j]),
            "nominal": float(nom[j]),
            "distance_from_nominal_prior_sigma": float(u[j]),
        })
    rows.sort(key=lambda row: -row["posterior_sd_prior_sigma"])

    condition = float(np.linalg.cond(precision))
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "seed": manifest.get("seed"),
        "plan_digest": manifest.get("plan_digest"),
        "run": str(run_dir.resolve()),
        "observables_path": str(observables_path.resolve()),
        "observables": list(fit.OBSERVABLES),
        "sigma": [float(v) for v in fit.SIGMA],
        "obs_set": obs_set,
        "seeds": list(seeds),
        "fd_prior_sigma": float(fd),
        "start_source": None,
        "parameters": [f"{c}.{k}" for c, k in names],
        "rows": rows,
        "n_rows_baseline": int(baseline.sum()),
        "n_rows_used": int(ok.sum()),
        "n_observables_total": int(baseline.size),
        "data_cost": data_cost,
        "prior_cost": prior_cost,
        "total_cost": data_cost + prior_cost,
        "condition_number": condition,
        "worst_posterior_sd_prior_sigma": float(posterior.max()),
        "median_posterior_sd_prior_sigma": float(np.median(posterior)),
        "n_ill_conditioned_worse_than_0_5_prior_sigma": int((posterior > 0.5).sum()),
        "provenance": {
            "code": "research/local_fisher.py",
            "script_sha256": sha256(Path(__file__)),
            "source_file_sha256": {
                name: sha256(ROOT / name)
                for name in ("fit.py", "calibrate.py", "measure.py")
            },
            "observables_sha256": sha256(observables_path),
            "manifest_sha256": sha256(run_dir / "manifest.json"),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "reads_truth": False,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--observables", type=Path, default=DEFAULT_OBS)
    parser.add_argument("--start", type=Path, required=True,
                        help="document with 'theta', e.g. artifacts/fit_L1_seed3_best.json")
    parser.add_argument("--obs-set", choices=("core", "full"), default="full")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--fd", type=float, default=fit.DIRECT_FD)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    seeds = fit.calibrate.DEFAULT_SEEDS[: max(1, args.seeds)]
    start = load_theta(args.start)
    result = local_fisher(args.run.resolve(), args.observables.resolve(),
                          start=start, obs_set=args.obs_set, seeds=seeds,
                          workers=args.workers, fd=args.fd, quiet=args.quiet)
    result["start_source"] = str(args.start)

    if not args.quiet:
        print(f"filas: base={result['n_rows_baseline']} usadas={result['n_rows_used']}"
              f"/{result['n_observables_total']}")
        print(f"coste: datos={result['data_cost']:.6g} prior={result['prior_cost']:.6g}")
        print(f"condicion(P)={result['condition_number']:.3g}")
        print(f"\n{'parametro':34s} {'post_sd (sigma_p)':>18s} {'dist nominal':>12s}")
        for row in result["rows"]:
            print(f"{row['parameter']:34s} "
                  f"{row['posterior_sd_prior_sigma']:18.4f} "
                  f"{row['distance_from_nominal_prior_sigma']:12.3f}")
        print(f"\npeor={result['worst_posterior_sd_prior_sigma']:.4f}  "
              f"mediana={result['median_posterior_sd_prior_sigma']:.4f}  "
              f">0.5 sigma_p: {result['n_ill_conditioned_worse_than_0_5_prior_sigma']}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(f"\nSaved: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
