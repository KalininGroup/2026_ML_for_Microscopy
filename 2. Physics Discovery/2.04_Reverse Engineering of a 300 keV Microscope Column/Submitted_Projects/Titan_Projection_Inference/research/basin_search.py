"""Búsqueda global de cuencas desde el prior — script de investigación.

SCRIPT DE INVESTIGACIÓN — no forma parte del pipeline de producción ni de la
entrega.  Solo usa semillas de práctica (seed < 1000), para las que el reto
oficial expone ``truth()``.  Este script no llama a ``truth()`` en ningún
momento: solo mide el objetivo directo del pipeline.

Pregunta que responde
--------------------
El solver local está atascado en una cuenca incorrecta: con los mismos datos y
el mismo objetivo, el ``theta`` archivado (accuracy 0,5203) tiene coste de
datos 164,8 frente a 390246 del baseline pre-v2 y a 1,2e7 del nominal.  ¿Contiene
el prior truncado a 2,5 sigma puntos con coste comparable al archivado?

Para N muestras del prior se mide, con la misma adquisición y el mismo
objetivo directo que la etapa directa del pipeline:

* el coste de datos;
* el número de entradas simuladas (una pérdida de observables invalida la
  comparación, igual que la máscara fija del ajuste directo);
* la mediana de |residuo| en unidades de sigma, que es independiente del número
  de entradas y por eso sirve para comparar puntos con máscaras distintas.

Interpretación:

* si la cola de las muestras alcanza el orden del archivado (~1 sigma), la
  cuenca buena tiene volumen apreciable y basta multistart + optimizador local;
* si ninguna muestra se acerca, la cuenca buena es de volumen despreciable y
  hay que construir una inicialización dirigida (o cambiar de objetivo).

Uso
---
    source activate.sh
    python research/basin_search.py --samples 128 --workers 12 \\
        --json outputs/basin_search_seed3.json
    python research/basin_search.py --samples 0        # solo puntos de referencia
"""
from __future__ import annotations

# One BLAS thread per worker: the simulations are already parallel across
# points, and letting each one start a thread pool would oversubscribe the
# machine and slow the whole search down.  Set before numpy is imported so the
# forked workers inherit it.
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import calibrate          # noqa: E402
import fit                # noqa: E402

DEFAULT_RUN = ROOT / "outputs" / "run_L1_seed3"
DEFAULT_OBS = ROOT / "outputs" / "observables_L1_seed3.json"
N_SIGMA_PRIOR = 2.5

# Reference points that already exist in the repository, used to calibrate the
# scale of the prior sample.  Each entry is (label, artifact, use_angle_reference).
REFERENCE_ARTIFACTS = (
    ("archivado_accuracy_0_5203", "artifacts/fit_L1_seed3_best.json", True),
    ("archivado_sin_referencia_angular", "artifacts/fit_L1_seed3_best.json", False),
    ("clean_pre_v2_model", "artifacts/clean_baseline_L1_seed3_model.json", True),
    ("current_v4_model", "artifacts/current_v4_L1_seed3_model.json", True),
)


# --------------------------------------------------------------------- workers

_STATE: dict[str, Any] = {}


def _init_worker(state: dict[str, Any]) -> None:
    _STATE.update(state)


def _evaluate(payload: tuple[str, int, np.ndarray, bool]) -> dict[str, Any]:
    """Direct cost of one point, evaluated in a worker process."""
    label, index, theta, use_reference = payload
    fit.set_observables(_STATE["obs_set"])
    angle_reference = _STATE["angle_reference"] if use_reference else None
    params = {p: float(v) for p, v in zip(_STATE["names"], theta)}
    started = time.perf_counter()
    calib = calibrate.calibrate(Path(_STATE["run_dir"]), seeds=_STATE["seeds"],
                                quiet=True, params=params,
                                angle_reference_deg=angle_reference)
    sim = fit.simulated_vector(calib, _STATE["shot_ids"], _STATE["raw"].shape)
    u = (theta - _STATE["nom"]) / _STATE["sig"]
    data, total, _ = fit.direct_cost(sim, _STATE["raw"], _STATE["sigma"],
                                     _STATE["usable"], u)
    finite = _STATE["usable"] & np.isfinite(sim)
    resid = np.where(finite, (sim - _STATE["raw"]) / _STATE["sigma"], np.nan)
    per_observable: dict[str, float | None] = {}
    for j, name in enumerate(fit.OBSERVABLES):
        column = resid[:, j]
        column = column[np.isfinite(column)]
        per_observable[name] = float(np.median(np.abs(column))) if column.size else None
    pooled = resid[np.isfinite(resid)]
    dev = (theta - _STATE["nom"]) / _STATE["sig"]
    return {
        "label": label,
        "sample_index": index,
        "theta": [float(v) for v in theta],
        "max_deviation_sigma": float(np.max(np.abs(dev))),
        "rms_deviation_sigma": float(np.sqrt(np.mean(dev ** 2))),
        "data_cost": float(data),
        "total_cost": float(total),
        "simulated_entries": int(finite.sum()),
        "usable_entries": int(_STATE["usable"].sum()),
        "mask_complete": bool(finite.sum() == int(_STATE["usable"].sum())),
        "median_abs_residual_sigma": float(np.median(np.abs(pooled))) if pooled.size else None,
        "mean_abs_residual_sigma": float(np.mean(np.abs(pooled))) if pooled.size else None,
        "median_abs_residual_by_observable": per_observable,
        "angle_reference_used": bool(use_reference),
        "seconds": time.perf_counter() - started,
    }


# -------------------------------------------------------------------- sampling


def sample_prior(nom: np.ndarray, sig: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                 n: int, rng_seed: int) -> np.ndarray:
    """N points of the challenge's truncated prior, in parameter units.

    The challenge draws every hidden parameter from a normal truncated at 2.5
    prior sigma, which is exactly the solver's search box.  The draws are
    clipped rather than resampled so that the sampler is reproducible from
    ``rng_seed`` alone.
    """
    if n <= 0:
        return np.empty((0, len(nom)), dtype=float)
    rng = np.random.default_rng(rng_seed)
    z = np.clip(rng.standard_normal((n, len(nom))), -N_SIGMA_PRIOR, N_SIGMA_PRIOR)
    return np.clip(nom + z * sig, lo, hi)


def _ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks, ties included, for Spearman's correlation."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or len(b) < 3 or len(a) != len(b):
        return None
    ra, rb = _ranks(np.asarray(a, dtype=float)), _ranks(np.asarray(b, dtype=float))
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def model_cost(theta: np.ndarray, commands: list[dict], ht: list[float],
               raw: np.ndarray, sigma: np.ndarray, usable: np.ndarray) -> float:
    """Analytic model against the measured observables, no simulation.

    This is the free screen: it costs one forward-model call per setting instead
    of a full image simulation.  It is kept in the output to test whether it
    ranks basins at all; if it does not, basin selection has to pay for the
    simulation.
    """
    model = fit.NominalModel("L1")
    model.set_params({})
    names = fit.parameter_names(model)
    model.set_params({p: float(v) for p, v in zip(names, theta)})
    y = fit.model_vector(model, commands, ht)
    r = np.where(usable, (y - raw) / sigma, 0.0)
    return 0.5 * float((r ** 2).sum())


# ------------------------------------------------------------------------ main


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    """Path relative to the repository root, so the artifact stays portable."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def _load_theta(path: Path) -> np.ndarray:
    return np.array(json.loads(path.read_text())["theta"], dtype=float)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--observables", type=Path, default=DEFAULT_OBS)
    parser.add_argument("--samples", type=int, default=128,
                        help="prior draws to evaluate (0 = reference points only)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seeds", type=int, default=1,
                        help="simulated calibration seeds per point (1 = fast)")
    parser.add_argument("--obs-set", choices=sorted(fit.OBSERVABLE_SETS), default="full")
    parser.add_argument("--rng-seed", type=int, default=20261215)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--emit-top", type=int, default=0,
                        help="also write the K best points to this many decimals")
    parser.add_argument("--emit-top-json", type=Path, default=None)
    args = parser.parse_args(argv)

    fit.set_observables(args.obs_set)
    seeds = calibrate.DEFAULT_SEEDS[: max(1, args.seeds)]

    manifest = json.loads((args.run / "manifest.json").read_text())
    obs_document = json.loads(args.observables.read_text())
    fit.validate_observable_document(obs_document)
    raw = fit.measured_vector(obs_document)
    angle_reference = fit.measured_angle_reference(obs_document)
    sigma = np.broadcast_to(np.array(fit.SIGMA, dtype=float), raw.shape).copy()
    usable = np.isfinite(raw)
    commands = [r.get("commands", {}) for r in manifest["images"]]
    ht = [float(r.get("ht_offset_V") or 0.0) for r in manifest["images"]]
    shot_ids = [r["shot_id"] for r in manifest["images"]]

    model = fit.NominalModel(manifest.get("level") or "L1")
    model.set_params({})
    names = fit.parameter_names(model)
    nom, sig, lo, hi = fit.prior_box(model, names)

    points: list[tuple[str, int, np.ndarray, bool]] = []
    for label, relative, use_reference in REFERENCE_ARTIFACTS:
        path = ROOT / relative
        if path.exists():
            points.append((label, -1, np.clip(_load_theta(path), lo, hi), use_reference))
    points.append(("nominal", -1, nom.copy(), True))

    drawn = sample_prior(nom, sig, lo, hi, args.samples, args.rng_seed)
    for i, theta in enumerate(drawn):
        points.append((f"prior_{i:04d}", i, theta, True))

    state = {"run_dir": str(args.run), "seeds": seeds, "obs_set": args.obs_set,
             "raw": raw, "sigma": sigma, "usable": usable, "names": names,
             "nom": nom, "sig": sig, "shot_ids": shot_ids,
             "angle_reference": angle_reference}

    print(f"evaluando {len(points)} puntos ({args.samples} muestras del prior, "
          f"{len(points) - args.samples} de referencia) con {args.workers} "
          f"procesos, ~{34 * len(points) / max(1, args.workers):.0f} s ...",
          flush=True)
    results: list[dict[str, Any]] = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, args.workers),
                             initializer=_init_worker, initargs=(state,)) as pool:
        futures = {pool.submit(_evaluate, point): point[0] for point in points}
        for n, future in enumerate(as_completed(futures), 1):
            item = future.result()
            results.append(item)
            print(f"  [{n}/{len(points)}] {item['label']:34s} "
                  f"coste={item['data_cost']:.6g} entradas={item['simulated_entries']} "
                  f"mediana|resid|={item['median_abs_residual_sigma']:.4g} sigma "
                  f"({item['seconds']:.0f} s)", flush=True)
    elapsed = time.perf_counter() - started

    results.sort(key=lambda r: (0 if r["sample_index"] < 0 else 1,
                                float("inf") if r["median_abs_residual_sigma"] is None
                                else r["median_abs_residual_sigma"]))
    for rank, item in enumerate(results, 1):
        item["rank_by_residual"] = rank

    samples = [r for r in results if r["sample_index"] >= 0]
    refs = [r for r in results if r["sample_index"] < 0]
    pooled = [r for r in samples if r["median_abs_residual_sigma"] is not None]
    pooled.sort(key=lambda r: r["median_abs_residual_sigma"])

    # The free screen: does the analytic model rank the same way as the
    # simulation?  Measured on the prior draws only, so the answer is about the
    # landscape the search would have to climb without paying for simulations.
    model_costs = [model_cost(np.array(r["theta"]), commands, ht, raw, sigma, usable)
                   for r in pooled]
    residuals = [r["median_abs_residual_sigma"] for r in pooled]
    screen = spearman(np.array(model_costs), np.array(residuals))

    thresholds = {r["label"]: r["data_cost"] for r in refs
                  if r["label"] in {"archivado_accuracy_0_5203",
                                    "clean_pre_v2_model", "nominal"}}
    archived = thresholds.get("archivado_accuracy_0_5203")
    baseline = thresholds.get("clean_pre_v2_model")
    nominal_cost = thresholds.get("nominal")

    summary = {
        "n_points": len(results),
        "n_prior_samples": len(samples),
        "n_reference_points": len(refs),
        "n_full_mask_points": sum(1 for r in results if r["mask_complete"]),
        "n_full_mask_samples": sum(1 for r in samples if r["mask_complete"]),
        "seconds_total": elapsed,
        "seconds_per_point": elapsed / max(1, len(points)),
        "median_abs_residual_sigma": {
            "min": residuals[0] if residuals else None,
            "p10": residuals[max(0, int(0.1 * (len(residuals) - 1)))] if residuals else None,
            "median": residuals[len(residuals) // 2] if residuals else None,
        },
        "data_cost": {
            "min": min((r["data_cost"] for r in samples), default=None),
            "median": (sorted(r["data_cost"] for r in samples)[len(samples) // 2]
                       if samples else None),
            "max": max((r["data_cost"] for r in samples), default=None),
        },
        "samples_beating_threshold": {
            "archived": sum(1 for r in samples if archived is not None
                            and r["data_cost"] < archived),
            "baseline_pre_v2": sum(1 for r in samples if baseline is not None
                                   and r["data_cost"] < baseline),
            "nominal": sum(1 for r in samples if nominal_cost is not None
                           and r["data_cost"] < nominal_cost),
        },
        "spearman_model_cost_vs_residual": screen,
    }

    document = {
        "schema_version": 1,
        "description": "Prior-volume diagnostic for the L1 seed-3 practice run: "
                       "direct-objective cost of prior draws with the same "
                       "acquisition and the same fast-single observable document "
                       "the pipeline uses. Research script, no truth() call.",
        "command": "python research/basin_search.py "
                   f"--samples {args.samples} --workers {args.workers} "
                   f"--seeds {args.seeds} --obs-set {args.obs_set} "
                   f"--rng-seed {args.rng_seed}",
        "run": _relative(args.run),
        "manifest_sha256": _sha256(args.run / "manifest.json"),
        "observables_document": {
            "path": _relative(args.observables),
            "sha256": _sha256(args.observables),
            "plan_digest": obs_document.get("plan_digest"),
            "extraction_mode": obs_document.get("extraction_mode"),
            "extraction_variants": obs_document.get("extraction_variants"),
            "angle_reference_deg": angle_reference,
        },
        "source_sha256": {
            name: _sha256(ROOT / name)
            for name in ("fit.py", "calibrate.py", "measure.py",
                         "research/basin_search.py")
        },
        "reference_artifacts_sha256": {
            relative: _sha256(ROOT / relative)
            for _, relative, _ in REFERENCE_ARTIFACTS if (ROOT / relative).exists()
        },
        "obs_set": args.obs_set,
        "calibration_seeds": list(seeds),
        "prior": {"n_sigma": N_SIGMA_PRIOR,
                  "sampler": "normal truncated by clipping at +/-2.5 prior sigma",
                  "rng_seed": args.rng_seed},
        "summary": summary,
        "points": results,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
        print(f"\nresultado guardado en {args.json}")

    if args.emit_top and args.emit_top_json:
        top = [r for r in results if r["sample_index"] >= 0][: args.emit_top]
        payload = {"schema_version": 1,
                   "description": "Best prior draws by direct-objective residual, "
                                  "for a follow-up direct fit.",
                   "source": str(args.json) if args.json else None,
                   "points": [{"label": r["label"], "theta": r["theta"],
                               "data_cost": r["data_cost"],
                               "median_abs_residual_sigma": r["median_abs_residual_sigma"]}
                              for r in top]}
        args.emit_top_json.parent.mkdir(parents=True, exist_ok=True)
        args.emit_top_json.write_text(json.dumps(payload, indent=2,
                                                 ensure_ascii=False) + "\n")
        print(f"top {len(top)} guardado en {args.emit_top_json}")

    print("\n=== referencias ===")
    for r in refs:
        print(f"  {r['label']:34s} coste={r['data_cost']:.6g} "
              f"entradas={r['simulated_entries']} "
              f"mediana|resid|={r['median_abs_residual_sigma']:.4g} sigma")
    print("\n=== resumen de las muestras del prior ===")
    print(f"  puntos evaluados          {summary['n_points']}")
    print(f"  muestras completas        {summary['n_full_mask_samples']}"
          f"/{summary['n_prior_samples']} con todas las entradas simuladas")
    print(f"  mediana|resid| min/p10/med {summary['median_abs_residual_sigma']}")
    print(f"  coste de datos min/med/max {summary['data_cost']}")
    print(f"  muestras por debajo de    archivado="
          f"{summary['samples_beating_threshold']['archived']}  "
          f"baseline_pre_v2={summary['samples_beating_threshold']['baseline_pre_v2']}  "
          f"nominal={summary['samples_beating_threshold']['nominal']}")
    print(f"  spearman(modelo, residuo) {screen}")
    print(f"  tiempo total              {elapsed:.0f} s "
          f"({summary['seconds_per_point']:.1f} s/punto)")
    if pooled:
        print("\n  mejores 8 muestras:")
        for r in pooled[:8]:
            print(f"    {r['label']:22s} coste={r['data_cost']:.6g} "
                  f"mediana|resid|={r['median_abs_residual_sigma']:.4g} sigma "
                  f"max|dev|={r['max_deviation_sigma']:.2f} sigma")
    print("\nInterpretacion: si ninguna muestra se acerca al coste del theta "
          "archivado,\nla cuenca buena tiene volumen despreciable en el prior y "
          "hace falta una\ninicializacion dirigida; si se acerca, basta multistart "
          "con optimizador local.")


if __name__ == "__main__":
    main()
