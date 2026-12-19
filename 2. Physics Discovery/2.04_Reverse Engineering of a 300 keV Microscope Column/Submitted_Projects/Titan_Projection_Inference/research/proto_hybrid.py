"""Prototype: Gauss-Newton with the *model* Jacobian and the *simulated* residual.

SCRIPT DE INVESTIGACIÓN — no forma parte del pipeline de producción ni de la
entrega.  Solo usa semillas de práctica (seed < 1000), para las que el reto
oficial expone ``truth()``; nunca se ejecuta contra el servidor de evaluación.

Why this combination (diagnosed on seed 3, practice run):

* The Jacobian of the measurement operator ``sim`` estimated by finite
  differences is unreliable: the extractor that reads the simulated images has
  thresholds, so the estimated derivative changes by a factor 2-3 with the step
  size and single settings jump by hundreds of sigma.  A Gauss-Newton step built
  from it increases the cost even at an effective step of 0.007 sigma.
* The analytic model is smooth and, away from log M, reproduces how ``sim``
  responds: at a 0.1 sigma step the two Jacobians agree to 3% on
  ``projector_lens_2.half_width_mm`` (363 vs 354 sigma) and on
  ``intermediate_lens.half_width_mm`` (122 vs 118 sigma).  Only the log M row
  over-responds, which the line search absorbs.
* So the step is ``d = -(J_model^T J_model + I)^-1 (J_model^T r + u)`` with
  ``r = (simulated(theta) - measured)/sigma`` -- the direction comes from the
  model, the merit function from the real operator.  Every candidate is scored
  with the real cost, so a wrong direction is rejected, never followed.

Diagnostic only until it is promoted into ``fit.py``; needs the practice run
directory.  Usage:

    source activate.sh
    python research/proto_hybrid.py --run outputs/run_L1_seed3 \
        --start outputs/direct_L1_seed3.json --iterations 10
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from mlm3.column_oracle.identifiability import NominalModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fit  # noqa: E402

FD = 0.1            # model Jacobian step, prior sigma
ALPHAS = (1.0, 0.5, 0.2, 0.05)
FALLBACK_ALPHAS = (0.02, 0.01)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--start", required=True, type=Path,
                        help="fit document to continue from")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path,
                        help="where to write the resulting document")
    args = parser.parse_args(argv)

    run_dir = args.run
    doc = json.loads(args.start.read_text())
    names = [tuple(p.rsplit(".", 1)) for p in doc["parameters"]]
    theta = np.array(doc["theta"], dtype=float)
    nom = np.array(doc["nominal"], dtype=float)
    sig = np.array(doc["prior_sigma"], dtype=float)
    lo = (np.array(doc["lower"], dtype=float) - nom) / sig
    hi = (np.array(doc["upper"], dtype=float) - nom) / sig
    u = np.clip((theta - nom) / sig, lo, hi)

    manifest = json.loads((run_dir / "manifest.json").read_text())
    commands = [r.get("commands", {}) for r in manifest["images"]]
    ht = [float(r.get("ht_offset_V") or 0.0) for r in manifest["images"]]
    shot_ids = [r["shot_id"] for r in manifest["images"]]

    observables = json.loads(fit.find_observables(run_dir).read_text())
    raw = fit.measured_vector(observables)
    sigma = np.broadcast_to(np.array(fit.SIGMA, dtype=float), raw.shape).copy()
    usable = np.isfinite(raw)

    def payload(uv: np.ndarray) -> tuple[str, dict, tuple[int, ...]]:
        th = np.clip(nom + uv * sig, np.array(doc["lower"]),
                     np.array(doc["upper"]))
        return (str(run_dir), {k: float(v) for k, v in zip(names, th)},
                (calibrate_seed,))

    def simulate(points: list[np.ndarray]) -> list[np.ndarray]:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            return list(pool.map(fit._simulate_task,
                                 [payload(p) for p in points]))

    def cost(sim: np.ndarray, uv: np.ndarray) -> tuple[float, float]:
        ok = usable & np.isfinite(sim)
        r = np.where(ok, (sim - raw) / sigma, 0.0)
        data = 0.5 * float((r ** 2).sum())
        return data, data + 0.5 * float(uv @ uv)

    def model_jacobian(uv: np.ndarray) -> np.ndarray:
        """d(observable)/d(u) of the analytic model at ``uv``, shape (37,5,18)."""
        model = NominalModel(str(manifest.get("level") or "L1"))
        model.set_params({k: float(v) for k, v in
                          zip(names, np.clip(nom + uv * sig,
                                             np.array(doc["lower"]),
                                             np.array(doc["upper"])))})
        base = fit.model_vector(model, commands, ht)
        jac = np.empty(base.shape + (len(names),))
        for j in range(len(names)):
            p = uv.copy()
            p[j] = min(p[j] + FD, hi[j])
            step = p[j] - uv[j]
            if step <= 0:
                jac[:, :, j] = 0.0
                continue
            th = np.clip(nom + p * sig, np.array(doc["lower"]),
                         np.array(doc["upper"]))
            model.set_params({k: float(v) for k, v in zip(names, th)})
            # model_vector already applies MODEL_SCALE (angle in degrees), so
            # the difference needs no further scaling: multiplying again put
            # the angle row 57x out of scale and made every step angle-driven.
            jac[:, :, j] = (fit.model_vector(model, commands, ht) - base) / step
        return jac

    calibrate_seed = 104729
    sim = simulate([u])[0]
    data, best = cost(sim, u)
    print(f"start: total={best:.4g} data={data:.4g}", flush=True)

    history = []
    for it in range(args.iterations):
        t0 = time.time()
        jac = model_jacobian(u)
        ok = usable & np.isfinite(sim)
        r = np.where(ok, (sim - raw) / sigma, 0.0)
        jw = np.where(ok[:, :, None], jac / sigma[:, :, None],
                      0.0).reshape(-1, len(names))
        g = jw.T @ r.reshape(-1) + u
        try:
            step = -np.linalg.solve(jw.T @ jw + np.eye(len(names)), g)
        except np.linalg.LinAlgError:
            break
        if not np.any(step):
            break

        def try_alphas(alphas):
            cands = [np.clip(u + a * step, lo, hi) for a in alphas]
            sims = simulate(cands)
            best_local = None
            for a, c, s in zip(alphas, cands, sims):
                d2, c2 = cost(s, c)
                if c2 < best:
                    if best_local is None or c2 < best_local[4]:
                        best_local = (a, c, s, d2, c2)
            return best_local

        chosen = try_alphas(ALPHAS)
        if chosen is None:
            chosen = try_alphas(FALLBACK_ALPHAS)
        if chosen is None:
            print(f"it {it}: no step improves {best:.4g} "
                  f"(|step|={np.max(np.abs(step)):.3f} sigma) - stop",
                  flush=True)
            break
        alpha, u, sim, data, best = chosen
        entry = {"iteration": it, "cost": best, "cost_data": data,
                 "alpha": float(alpha),
                 "max_step_sigma": float(np.max(np.abs(alpha * step))),
                 "theta": [float(v) for v in nom + u * sig],
                 "elapsed_s": round(time.time() - t0, 1)}
        history.append(entry)
        rr = np.where(usable & np.isfinite(sim), (sim - raw) / sigma, 0.0)
        per = " ".join(f"{o}={0.5 * float((rr[:, i] ** 2).sum()):.1f}"
                       for i, o in enumerate(fit.OBSERVABLES))
        print(f"it {it}: cost={best:.4g} data={data:.4g} alpha={alpha:g} "
              f"step={entry['max_step_sigma']:.3f} sigma ({per}) "
              f"[{entry['elapsed_s']}s]", flush=True)
        if args.output:
            args.output.write_text(json.dumps({
                "schema_version": doc.get("schema_version"),
                "run": str(run_dir.resolve()),
                "level": doc.get("level"),
                "seed": doc.get("seed"),
                "plan_digest": doc.get("plan_digest"),
                "observables": list(fit.OBSERVABLES),
                "sigma": list(fit.SIGMA),
                "solver": "hybrid",
                "parameters": [f"{n}.{k}" for n, k in names],
                "theta": [float(v) for v in nom + u * sig],
                "nominal": [float(v) for v in nom],
                "prior_sigma": [float(v) for v in sig],
                "lower": doc["lower"], "upper": doc["upper"],
                "posterior_sigma": [float(v) for v in
                                    doc.get("posterior_sigma")
                                    or [float("nan")] * len(names)],
                "acquisitions": len(manifest.get("images", [])),
                "history": history,
                "generated_at": __import__("datetime").datetime.now(
                    __import__("datetime").timezone.utc).isoformat(),
            }, indent=2))
    print(f"final: cost={best:.4g}", flush=True)


if __name__ == "__main__":
    main()
