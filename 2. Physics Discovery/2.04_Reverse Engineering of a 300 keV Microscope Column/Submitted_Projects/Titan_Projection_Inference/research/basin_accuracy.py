"""¿Predice el coste directo la accuracy? — sobre las 128 muestras del prior.

SCRIPT DE INVESTIGACIÓN — no forma parte del pipeline de producción ni de la
entrega.  Solo usa semillas de práctica (seed < 1000), para las que el reto
oficial expone ``truth()``.

Este script responde a la pregunta que decide la arquitectura del protocolo:
si el coste directo de un punto es un buen criterio para *elegir* un punto,
podriamos cribar candidatos por el.  La respuesta (medida) es que no, y por eso
el protocolo **agrega** (mediana) en vez de seleccionar.

Antes de que el objetivo cambiara (la guarda de mascara dejo de borrar las
entradas que el candidato gana) estos numeros se calcularon a mano en una
sesion interactiva y no quedaron en ningun artefacto: eso los hacia
irreproducibles.  Aqui quedan, con su procedencia.

Uso
---
    source activate.sh
    python research/basin_accuracy.py --seed 3 --json outputs/basin_accuracy_seed3.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fit                       # noqa: E402
from research.basin_search import spearman  # noqa: E402

DEFAULT_BASIN = ROOT / "artifacts" / "basin_search_seed3_v1.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--basin", type=Path, default=DEFAULT_BASIN)
    parser.add_argument("--seed", type=int, required=True,
                        help="semilla de practica, debe ser < 1000")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.seed >= 1000:
        raise SystemExit("este diagnostico lee truth(): la semilla debe ser < 1000")

    from mlm3.column_oracle import ColumnOracle

    basin = json.loads(args.basin.read_text())
    model = fit.NominalModel("L1")
    model.set_params({})
    names = fit.parameter_names(model)
    _, prior, _, _ = fit.prior_box(model, names)

    truth = ColumnOracle("L1", args.seed).truth()
    exact = np.array([float(truth[n][k]) for n, k in names])

    rows = []
    for point in basin["points"]:
        theta = np.asarray(point["theta"], dtype=float)
        error = np.abs(theta - exact)
        accuracy = float(np.mean(np.maximum(0.0, 1.0 - error / prior)))
        rows.append({
            "label": point["label"],
            "sample_index": point["sample_index"],
            "data_cost": point["data_cost"],
            "median_abs_residual_sigma": point.get("median_abs_residual_sigma"),
            "accuracy": accuracy,
        })

    samples = [r for r in rows if r["sample_index"] >= 0]
    cost = np.array([r["data_cost"] for r in samples], dtype=float)
    residual = np.array([float(r["median_abs_residual_sigma"] or np.nan)
                         for r in samples], dtype=float)
    accuracy = np.array([r["accuracy"] for r in samples], dtype=float)

    correlations = {
        "spearman_log_cost_vs_accuracy": spearman(np.log10(cost), accuracy),
        "spearman_residual_vs_accuracy": spearman(residual, accuracy),
        "spearman_cost_vs_residual": spearman(cost, residual),
    }

    best = min(samples, key=lambda r: r["data_cost"])
    best_accuracy = max(samples, key=lambda r: r["accuracy"])

    print(f"muestras del prior: {len(samples)}")
    for name, value in correlations.items():
        print(f"  {name:36s} {value:+.4f}")
    print(f"  mejor por coste:      {best['label']} coste={best['data_cost']:.6g} "
          f"accuracy={best['accuracy']:.4f}")
    print(f"  mejor por accuracy:   {best_accuracy['label']} "
          f"accuracy={best_accuracy['accuracy']:.4f} "
          f"coste={best_accuracy['data_cost']:.6g}")

    document = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "basin_artifact": str(args.basin.relative_to(ROOT)),
        "basin_artifact_sha256": _sha256(args.basin),
        "source_sha256": {
            "fit.py": _sha256(ROOT / "fit.py"),
            "research/basin_accuracy.py": _sha256(ROOT / "research" / "basin_accuracy.py"),
            "research/basin_search.py": _sha256(ROOT / "research" / "basin_search.py"),
        },
        "correlations": correlations,
        "best_by_cost": best,
        "best_by_accuracy": best_accuracy,
        "points": rows,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
        print(f"\nGuardado en {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
