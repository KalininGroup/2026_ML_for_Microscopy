"""Score the peak-template search on the kit's sharpness tables (no images, CPU only).

The tables come from the kit's ``scripts/build_feature_tables.py`` and
``scripts/build_oob_tables.py --margin 3``. An episode starts at every recorded lattice point;
positions more than ``ALLOWED`` steps outside the recorded volume end it as ``left_area``, as in
the kit's benchmark.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from semafas.peak import Template, learn_template, load_table, load_tensor_table, search

KIT = Path("external/SEM-FASTGym")
TABLES = KIT / "outputs/feature_tables/oob_beam_lmin_ptot/raw"
TENSORS = Path("data/derived/tensor_tables")  # scripts/build_tensor_tables.py: adds the blur-direction channels
ALLOWED = 2  # open-world margin of the benchmark
COUNTS = ("success", "wrong_stop", "left_area", "steps", "n", "dist")


class Left(Exception):
    pass


def run_part(job) -> dict:
    vol, template, budget, kw, part, parts = job
    extra = None
    if template.extra is not None:
        log_l, opt, margin, extra = load_tensor_table(TENSORS / f"{vol}.npz")
    else:
        log_l, opt, margin = load_table(TABLES / f"{vol}.npz")

    def observe(p):
        return float(log_l[tuple(p)]) if extra is None else (float(log_l[tuple(p)]), extra[(slice(None),) + tuple(p)])

    lo, hi = margin - ALLOWED, np.array(log_l.shape) - margin + ALLOWED
    out = dict.fromkeys(COUNTS, 0)
    inner = [range(margin, s - margin) for s in log_l.shape]
    for start in np.stack(np.meshgrid(*inner, indexing="ij")).reshape(3, -1).T[part::parts]:
        steps = [1]

        def acquire(rel, start=start, steps=steps):
            p = start + np.asarray(rel)
            steps[0] += 1
            if (p < lo).any() or (p >= hi).any():
                raise Left
            return observe(p)

        try:
            final = start + np.asarray(search(acquire, observe(start), template, budget, **kw))
            d = int(np.abs(final - opt).sum())
            out["success" if d == 0 else "wrong_stop"] += 1
            out["dist"] += d
        except Left:
            out["left_area"] += 1
        out["steps"] += steps[0]
        out["n"] += 1
    return {"volume": vol, **out}


def template_of(volumes: list[str], mean_only: bool = False, tensors: bool = False) -> Template:
    """Profiles of ``volumes``; with ``tensors`` also their blur-direction channels."""
    if tensors:
        return learn_template([load_tensor_table(TENSORS / f"{v}.npz") for v in volumes])
    return learn_template([load_table(TABLES / f"{v}.npz") for v in volumes], mean_only=mean_only)


def evaluate(template: Template, volumes: list[str], budget: int, kw: dict, pool: ProcessPoolExecutor, parts: int = 8) -> dict:
    """Exact success and the other outcome rates over every start of ``volumes``."""
    done = list(pool.map(run_part, [(v, template, budget, kw, i, parts) for v in volumes for i in range(parts)]))
    rows = {v: {k: sum(r[k] for r in done if r["volume"] == v) for k in COUNTS} for v in volumes}
    n = sum(r["n"] for r in rows.values())
    total = {k: sum(r[k] for r in rows.values()) for k in COUNTS}
    return {"budget": budget, "episodes": n,
            "success": round(total["success"] / n, 4),
            "wrong_stop": round(total["wrong_stop"] / n, 4),
            "left_area": round(total["left_area"] / n, 4),
            "mean_steps": round(total["steps"] / n, 2),
            "mean_final_distance": round(total["dist"] / max(1, n - total["left_area"]), 2),
            "per_volume": {v: round(r["success"] / r["n"], 3) for v, r in rows.items()}}
