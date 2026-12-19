"""Generate the independent candidates that feed the median ensemble.

The ensemble works because independent runs land in different basins and fail
on *different* parameters; the component-wise median then keeps, for each
parameter, the value most runs agree on (``aggregate_candidates.py``).
This script produces those independent candidates.

Diversity comes from three axes, all of them blind (no hidden truth is read):

* the **extraction operator** used for the real observables (``fast`` or
  ``ensemble``);
* the **observable set** (``core`` for the model stage, ``full`` for the
  direct one);
* the **number of calibration seeds**, which changes the simulated images and
  therefore the de-biased target.

The operator used to calibrate the *simulated* images is a **separate axis**,
because the two do not have to agree.  Measured on practice seed 3:

===================================  =============  ==============
real document / simulated operator    model cost    accuracy
===================================  =============  ==============
``fast_single`` / ``fast_single``        193.163        0.3288
``ensemble_12`` / ``fast_single``          425.7        0.4098
``ensemble_12`` / ``ensemble_12``          232.3        0.1873
===================================  =============  ==============

Matching the two operators gives the *lowest* model cost and the *worst*
accuracy: the de-biased target is then a cleaner model residual, but the model
itself moves ``log M`` about three and a half times too far between the
estimate and the truth, so a perfectly converged model fit is a badly wrong
answer.  Leaving the operators mismatched keeps a residual offset in the
target that stops the solver from sliding into the model's degenerate
optimum.  The calibration operator is therefore set with ``--calibration`` and
defaults to ``fast``.

Example::

    source activate.sh
    python ensemble_members.py \
        --run outputs/run_L1_seed777 \
        --fast-doc outputs/observables_fast_L1_seed777.json \
        --ensemble-doc outputs/observables_ensemble_L1_seed777.json \
        --outdir outputs/ensemble_seed777 \
        --member ensemble:core:3 --member ensemble:full:3 \
        --member fast:core:3 --member fast:full:3 \
        --iterations 4 --workers 9
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import calibrate  # noqa: E402
import fit  # noqa: E402


def parse_member(spec: str) -> dict[str, Any]:
    """``ensemble:core:3`` -> document operator, observable set, seed count.

    The optional fourth field is the *calibration* operator, which is not
    required to match the document's (see the module docstring): the member
    ``ensemble:core:3:fast`` reads the 12-variant document but calibrates the
    simulated images with the fast operator.

    The optional fifth field is the member's own **iteration budget**.  It is a
    diversity axis of its own: a run that keeps descending for six iterations
    lands in a different point than the same run stopped at four, and the
    component-wise median cancels the disagreement.  Without it every member
    shares the global ``--iterations`` and the ensemble can only vary along the
    other three axes.
    """
    parts = spec.split(":")
    if len(parts) not in (3, 4, 5):
        raise SystemExit(
            f"bad member spec {spec!r}; expected op:obs:nseeds[:calibration[:iters]]")
    operator, obs_set, n_seeds = parts[:3]
    calibration = parts[3] if len(parts) >= 4 else "fast"
    iterations: int | None = None
    if len(parts) >= 5:
        try:
            iterations = int(parts[4])
        except ValueError:
            raise SystemExit(f"bad iteration budget {parts[4]!r} in {spec!r}") from None
    if operator not in ("fast", "ensemble"):
        raise SystemExit(f"bad operator {operator!r} in {spec!r}")
    if calibration not in ("fast", "ensemble"):
        raise SystemExit(f"bad calibration {calibration!r} in {spec!r}")
    if obs_set not in fit.OBSERVABLE_SETS:
        raise SystemExit(f"bad observable set {obs_set!r} in {spec!r}")
    if iterations is not None and iterations < 1:
        raise SystemExit(f"bad iteration budget {iterations!r} in {spec!r}")
    return {"operator": operator, "obs_set": obs_set,
            "n_seeds": int(n_seeds), "calibration": calibration,
            "iterations": iterations}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--fast-doc", required=True, type=Path)
    parser.add_argument("--ensemble-doc", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--member", action="append", required=True,
                        help="op:obs_set:n_seeds[:calibration]")
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--start-from", type=Path, default=None,
                        help="continue from the theta of an existing fit "
                             "document instead of from the nominal: a member "
                             "that keeps descending after another member "
                             "stopped lands in a different point, which is the "
                             "diversity the median needs")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    docs = {"fast": args.fast_doc, "ensemble": args.ensemble_doc}
    args.outdir.mkdir(parents=True, exist_ok=True)

    start_theta = None
    if args.start_from is not None:
        start_theta = np.array(json.loads(args.start_from.read_text())["theta"],
                               dtype=float)
        print(f"continuing from {args.start_from}", flush=True)

    for spec in args.member:
        member = parse_member(spec)
        operator = member["operator"]
        obs_set = member["obs_set"]
        calibration = member["calibration"]
        seeds = calibrate.DEFAULT_SEEDS[: max(1, member["n_seeds"])]
        iterations = member["iterations"] or args.iterations
        tag = f"{operator}_{obs_set}_s{member['n_seeds']}_cal{calibration}"
        if member["iterations"] is not None:
            tag += f"_it{iterations}"
        out = args.outdir / f"fit_{tag}.json"

        fit.set_observables(obs_set)
        print(f"\n=== {tag}: doc={docs[operator].name} obs={obs_set} "
              f"seeds={len(seeds)} calibration={calibration} "
              f"iterations={iterations} ===", flush=True)
        t0 = time.time()
        document = fit.fit_run(
            args.run,
            observables_path=docs[operator],
            iterations=iterations,
            seeds=seeds,
            workers=args.workers,
            ensemble=(calibration == "ensemble"),
            observables_mode=("ensemble_12" if operator == "ensemble" else None),
            x0=start_theta,
            quiet=args.quiet,
        )
        document["ensemble_member"] = {
            "operator": operator, "obs_set": obs_set,
            "calibration": calibration,
            "n_seeds": member["n_seeds"], "iterations": iterations,
            "observables": str(docs[operator]),
            "continued_from": str(args.start_from) if args.start_from else None,
        }
        out.write_text(json.dumps(document, indent=2) + "\n")
        final = document["history"][-1]
        print(f"    -> {out.name}  cost={final['cost']:.6g} "
              f"max|dev|={final['max_deviation_sigma']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
