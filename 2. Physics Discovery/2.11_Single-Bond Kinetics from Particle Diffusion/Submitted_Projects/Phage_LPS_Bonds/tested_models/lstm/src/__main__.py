"""CLI del código definitivo del reto 2.11.

    uv run python -m src list
    uv run python -m src evaluate --pipeline dummy [--checks bonds,params,n_binders]
    uv run python -m src submit --pipeline dummy [--out outputs/submission] [--limit 2]

`evaluate` sale con código 1 si algún chequeo no alcanza su umbral (rojo en TDD).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import cast

from .data import ROOT, SubmitSplit
from .harness import ALL_CHECKS, CheckName, Harness, report
from .pipelines import REGISTRY, get
from .submission import write_submission


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src", description=__doc__.splitlines()[0]
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="pipelines registrados")
    ev = sub.add_parser("evaluate", help="score.py oficial sobre examples y data")
    ev.add_argument("--pipeline", default="dummy")
    ev.add_argument("--checks", default=",".join(ALL_CHECKS))
    sm = sub.add_parser("submit", help="escribe la entrega completa")
    sm.add_argument("--pipeline", default="dummy")
    sm.add_argument("--out", type=Path, default=ROOT / "outputs" / "submission")
    sm.add_argument("--splits", default="data,test")
    sm.add_argument(
        "--limit", type=int, default=None, help="solo N películas por split"
    )
    args = ap.parse_args(argv)

    if args.cmd == "list":
        print("\n".join(sorted(REGISTRY)))
        return 0
    factory = get(args.pipeline)
    if args.cmd == "evaluate":
        checks = [c for c in args.checks.split(",") if c]
        unknown = set(checks) - set(ALL_CHECKS)
        if unknown:
            ap.error(f"chequeos desconocidos: {sorted(unknown)}")
        harness = Harness(factory, args.pipeline)
        ok = report(harness.run(cast(list[CheckName], checks)))
        return 0 if ok else 1
    splits = cast(list[SubmitSplit], args.splits.split(","))
    out = write_submission(factory, args.out, splits=splits, limit=args.limit)
    print(f"entrega en {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
