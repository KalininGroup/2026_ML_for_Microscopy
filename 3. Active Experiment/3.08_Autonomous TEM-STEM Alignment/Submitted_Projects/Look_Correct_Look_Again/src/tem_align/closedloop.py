"""Score the closed loop on challenge seeds, through the restricted microscope.

The loop itself sees only what a submission sees. This module, around it, uses the answer key
(``reveal`` and ``score``) to record the true phase error after every round: diagnostics for
development, never an input to the loop.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from tem_align import provenance, simulator
from tem_align.aberrations import Aberrations, phase_error
from tem_align.config import Config, parse_seeds
from tem_align.controller import Estimator, LoopConfig, tune

TASK = "corrector-ronch"


def run(cfg: Config, estimator: Estimator, seeds: str, loop: LoopConfig, out: Path | None = None) -> dict:
    microscope = simulator.connect(cfg)
    rows = []
    try:
        for seed in parse_seeds(seeds):
            microscope.set(kV=cfg.kv)
            microscope.challenge(TASK, seed=seed)
            hidden = Aberrations.from_hidden(microscope.reveal()["hidden"]["mis"]).as_array()
            tem = simulator.sealed(cfg, microscope, TASK)
            start = time.time()
            trace = tune(tem, estimator, loop)
            seconds = time.time() - start
            score = microscope.score()
            microscope.end_challenge()
            true_error = [phase_error(Aberrations.from_array(k + hidden), cfg.wavelength_pm, cfg.score_cone_mrad) for k in trace.knobs]
            rows.append({
                "seed": seed, "score": score["score"], "phase_error": score["phase_error"], "used": tem.used,
                "seconds": round(seconds, 1), "stopped": trace.stopped, "rounds": len(trace.knobs),
                "true_error_by_round": [round(e, 2) for e in true_error],
                "estimated_error_by_round": [round(e, 2) for e in trace.estimated_error],
                "residual": {k: score[k] for k in ("C1_nm", "A1_nm", "B2_nm", "A2_nm", "C3_um", "A3_um")},
            })
            print(f"seed {seed:6d}  score {score['score']:3d}  E {score['phase_error']:7.2f}  used {tem.used:3d}  "
                  f"rounds {len(trace.knobs):2d}  {trace.stopped:10s} {seconds:5.1f}s", flush=True)
    finally:
        microscope.close()
    scores = np.array([r["score"] for r in rows])
    summary = {
        "task": TASK, "seeds": seeds, "n": len(rows), "score_mean": round(float(scores.mean()), 1),
        "score_std": round(float(scores.std()), 1), "score_min": int(scores.min()),
        "success_fraction": round(float((scores >= 75).mean()), 2),
        "used_mean": round(float(np.mean([r["used"] for r in rows])), 1),
        "seconds_max": max(r["seconds"] for r in rows),
    }
    print(json.dumps(summary, indent=1))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        upstream = {"TEM-view": cfg.path("temview_root"), "kit": cfg.path("kit_root")}
        meta = provenance.collect(cfg.as_dict(), upstream=upstream)
        out.write_text(json.dumps({"summary": summary, "loop": asdict(loop), "episodes": rows, "provenance": meta}, indent=1))
    return summary
