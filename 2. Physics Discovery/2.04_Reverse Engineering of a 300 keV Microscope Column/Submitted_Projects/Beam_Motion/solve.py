"""Titan optical column inference. One fresh process per assigned level."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import runpy
import sys
from urllib.parse import urlsplit


FROZEN_L1 = "15091aafa35866b4315be2953a29c3cb70f87ec50d0b3446666aa358dcdce4d4"


def parse(argv):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--level", choices=["L1", "L2", "L3"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--team", required=True)
    a = p.parse_args(argv)
    for k in ("level", "seed", "url", "out", "team"):
        if sum(x.split("=", 1)[0] == "--" + k for x in argv) != 1:
            p.error("one value per flag required")
    u = urlsplit(a.url)
    if not (u.scheme == "http" and u.hostname == "127.0.0.1" and u.port
            and u.netloc == f"127.0.0.1:{u.port}" and u.path in ("", "/")
            and not u.query and not u.fragment):
        p.error("expected an assigned IPv4 loopback HTTP URL")
    if a.seed < 0 or not a.team.strip() or not a.out.parent.is_dir() or os.path.lexists(a.out):
        p.error("nonnegative seed, team, existing directory and unused output required")
    return a


def main():
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    args = parse(sys.argv[1:])
    if args.level == "L1":
        target = Path(__file__).resolve().parent / "l1" / "sf1.py"
        if hashlib.sha256(target.read_bytes()).hexdigest() != FROZEN_L1:
            raise RuntimeError("L1 source identity mismatch")
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
    if os.environ.get("EDMORE_EMTWIN", "").lower() == "installed":
        raise RuntimeError("EDMORE's supported sibling optics layout is required")
    if args.level == "L2":
        # This adapter initializes its own temporary cache before public imports.
        from terra_l2.entry import main as run_l2
        return run_l2(sys.argv[1:])
    if importlib.util.find_spec("tem_twin3") is None:
        # Official re-export activates the public EDMORE layout in this interpreter.
        from mlm3.column_oracle.client import ColumnClient
    else:
        from tem_twin3.column_oracle.client import ColumnClient
    if args.level == "L1":
        runpy.run_path(str(target), run_name="__main__")
        return 0
    from l3.cli import run
    return run(args, ColumnClient)


if __name__ == "__main__":
    raise SystemExit(main())
