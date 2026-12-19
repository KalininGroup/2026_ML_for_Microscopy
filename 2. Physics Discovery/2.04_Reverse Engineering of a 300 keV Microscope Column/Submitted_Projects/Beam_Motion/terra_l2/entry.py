"""Strict five-flag CLI and atomic, validated L2 checkpoints."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from .design import EXPECTED, LABELS, configure, prior_sigma
from .session import Session, StopRun, endpoint


def validate(estimates, labels):
    if set(estimates) != {n for n, _ in EXPECTED}:
        raise ValueError("Unexpected elements")
    if {(n, k) for n, group in estimates.items() for k in group} != EXPECTED:
        raise ValueError("Incomplete or unexpected estimate set")
    for n, k in EXPECTED:
        val, sd = estimates[n][k]
        if (isinstance(val, (str, bool)) or isinstance(sd, (str, bool)) or
                not math.isfinite(val) or not math.isfinite(sd) or sd <= 0.):
            raise ValueError(f"Invalid estimate or uncertainty for {n}.{k}")
    if set(labels) != LABELS or not set(labels.values()) <= {"well", "coarse", "not"}:
        raise ValueError("Invalid identifiability map")


def write_atomic(out, data):
    with tempfile.NamedTemporaryFile(prefix=".l2-", dir=out.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def run(a, scratch, client):
    from .method import estimate
    col = Session(client, a.seed)
    names, nom = col.hidden_parameters(), col.nominal()
    configure(names, nom)
    committed = []
    current = {}

    def account():
        # Preserve the last accepted estimate but advance its authoritative charge.
        # Work with a detached copy so a later stage cannot mutate the checkpoint.
        current.update(images=col.images, acquisitions=round(col.used, 6),
                       seconds=round(time.monotonic() - col.start, 3))
        write_atomic(a.out, (json.dumps(current, indent=2, allow_nan=False) + "\n").encode("utf-8"))

    def commit(estimates, labels, stage):
        validate(estimates, labels)
        if col.time_left() <= 0:
            raise StopRun("Expired before checkpoint")
        doc = dict(team=a.team, level=a.level, seed=a.seed, acquisitions=round(col.used, 6),
                   images=col.images, seconds=round(time.monotonic() - col.start, 3),
                   estimates=estimates, identifiability=labels)
        data = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
        write_atomic(a.out, data)
        current.update(json.loads(data))
        committed.append(stage)
        print("L2_CHECKPOINT", json.dumps(dict(stage=stage, images=col.images, fae=doc["acquisitions"],
              seconds=doc["seconds"], sha256=hashlib.sha256(data).hexdigest())), flush=True)
        return True

    prior = {n: {k: [nom[n][k], prior_sigma(k, nom[n])] for k in keys} for n, keys in names.items()}
    commit(prior, dict.fromkeys(LABELS, "not"), "prior")
    col.on_charge = account
    result, labels = estimate(col, "L2", scratch, commit)
    if "v3k-l2e" not in committed:
        raise StopRun("Image engine did not commit")
    end = col.confirm()
    commit(result, labels, "final")
    print("L2_COMPLETE", json.dumps(dict(stages=committed, server_images=end["acquisitions"],
          server_fae=end["budget_used"], server_seconds=end.get("elapsed_s"))), flush=True)
    return 0


def solve(a):
    """Integration hook. Invoke once from a fresh process with the five parsed flags."""
    if a.level != "L2" or not a.team.strip() or not __debug__:
        raise ValueError("L2, a nonempty team name and normal Python assertions are required")
    host, port = endpoint(a.url)
    a.out = Path(a.out)
    if a.out.is_symlink() or (a.out.exists() and (not a.out.is_file() or a.out.stat().st_size)):
        raise FileExistsError("A fresh output path is required")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    with tempfile.TemporaryDirectory(prefix="terra-l2-") as tmp:
        scratch = Path(tmp)
        for key in ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            os.environ[key] = "1"
        for var, sub in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "mpl"), ("XDG_CACHE_HOME", "xdg")):
            os.environ[var] = str(scratch / sub)
        os.environ["MPLBACKEND"] = "Agg"
        from mlm3.column_oracle.client import ColumnClient
        from tem_twin3 import edmore_emtwin
        edmore_emtwin.load()
        return run(a, scratch, ColumnClient(host, port))


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--level", required=True, choices=("L2",))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--team", required=True)
    tokens = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(tokens)
    for name in ("--level", "--seed", "--url", "--out", "--team"):
        if sum(token.split("=", 1)[0] == name for token in tokens) != 1:
            parser.error("each option must occur exactly once")
    try:
        return solve(args)
    except (StopRun, Exception) as exc:
        print(f"L2_STOP {type(exc).__name__} {exc}", file=sys.stderr, flush=True)
        return 2
