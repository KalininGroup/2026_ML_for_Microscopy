"""Measure the evidence in every series of a data folder and save it as JSON, in parallel child processes.

    uv run python -m scripts.measure DATA OUT.json [cases.csv]

With FRAMES=3 in the environment, only the first 3 frames of every series are used.
"""
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np

ONE_THREAD = {k: "1" for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")}


def main(data: Path, out: Path, table: str, part: str | None):
    cfg = tomllib.loads(Path(__file__).resolve().parent.parent.joinpath("config", "config.toml").read_text())
    if part is None:
        workers = cfg["run"]["workers"]
        runs = [subprocess.Popen([sys.executable, __file__, str(data), str(out), table, f"{i}/{workers}"],
                                 env=os.environ | ONE_THREAD) for i in range(workers)]
        if any(r.wait() for r in runs):
            sys.exit("a worker failed")
        parts = [out.with_suffix(f".{i}") for i in range(workers)]
        found = sorted((e for p in parts for e in json.loads(p.read_text())), key=lambda e: e["case"])
        for p in parts:
            p.unlink()
        out.write_text("[\n" + ",\n".join(json.dumps(e) for e in found) + "\n]\n")
        return
    from origin.evidence import measure
    from origin.frames import load, read_cases
    i, workers = map(int, part.split("/"))
    cases = read_cases(data, table)[i::workers]
    frames = int(os.environ.get("FRAMES", 5))
    found = []
    for c in cases:
        try:
            found.append(measure(load(data, c, frames), cfg))
        except np.linalg.LinAlgError:     # a few heavily corrupted augmented copies; they are left out, and counted
            print("could not measure", c["case"], file=sys.stderr)
    out.with_suffix(f".{i}").write_text(json.dumps(found))


if __name__ == "__main__":
    args = sys.argv[1:] + [None] * 3
    main(Path(args[0]), Path(args[1]), args[2] or "cases.csv", args[3])
