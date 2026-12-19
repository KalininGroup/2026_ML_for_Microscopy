"""How accurate must a correction be?

Uses the answer key (``reveal()``), so it says what an estimator must achieve, not how to get
there. For each development seed the true misalignment is cancelled to a given fraction
through the sealed knobs and the simulator's own score is read. Then, from perfect optics, a
single residual term is added to find the per-term tolerance.

    .venv/bin/python scripts/oracle_tolerance.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tem_align import config as config_module
from tem_align import provenance, simulator
from tem_align.aberrations import Aberrations

FRACTIONS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0)
SINGLE = {  # residual of one term alone, in knob units
    "c1_nm": (1, 2, 4, 8), "c3_um": (0.5, 1, 2, 5), "a1_nm": (1, 2, 4, 8),
    "b2_nm": (10, 20, 50, 100), "a2_nm": (10, 20, 50, 100), "a3_um": (0.25, 0.5, 1, 2),
}


def apply(tem, knob: Aberrations) -> None:
    defocus, kwargs = knob.knobs()
    tem.set(defocus_nm=defocus)
    tem.aberrations(**kwargs)


def main() -> None:
    cfg = config_module.load()
    m = simulator.connect(cfg)
    result: dict = {"fraction": {}, "single_term": {}}
    seeds = config_module.parse_seeds(cfg.dev_seeds)
    for fraction in FRACTIONS:
        scores, errors = [], []
        for seed in seeds:
            m.set(kV=cfg.kv)
            m.challenge("corrector-ronch", seed=seed)
            hidden = Aberrations.from_hidden(m.reveal()["hidden"]["mis"])
            apply(simulator.sealed(cfg, m, "corrector-ronch"), (-hidden).scaled(fraction))
            score = m.score()
            scores.append(score["score"])
            errors.append(score["phase_error"])
            m.end_challenge()
        result["fraction"][fraction] = {"scores": scores, "phase_errors": errors}
        print(f"corrected {fraction:4.2f}: score mean {np.mean(scores):5.1f} "
              f"(min {min(scores)}, max {max(scores)}), phase error mean {np.mean(errors):.2f}")

    m.set(kV=cfg.kv)
    m.challenge("corrector-ronch", seed=seeds[0])
    hidden = Aberrations.from_hidden(m.reveal()["hidden"]["mis"])
    tem = simulator.sealed(cfg, m, "corrector-ronch")
    for name, values in SINGLE.items():
        row = {}
        for value in values:
            residual = Aberrations(**{name: (float(value), 0.0) if name[0] in "ab" else float(value)})
            apply(tem, -hidden + residual)
            score = m.score()
            row[value] = {"score": score["score"], "phase_error": score["phase_error"]}
        result["single_term"][name] = row
        print(f"{name:6s}", "  ".join(f"{v}: {r['score']} (E {r['phase_error']})" for v, r in row.items()))
    m.end_challenge()
    m.close()

    out = Path("outputs/oracle_tolerance.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    upstream = {"TEM-view": cfg.path("temview_root"), "kit": cfg.path("kit_root")}
    result["provenance"] = provenance.collect(cfg.as_dict(), upstream=upstream)
    out.write_text(json.dumps(result, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
