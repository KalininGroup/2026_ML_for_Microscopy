import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok, label):
    if not ok:
        raise ValueError(f"Mismatch: {label}")


def main():
    parser = argparse.ArgumentParser(description="Private offline replay of a separately budgeted split")
    parser.add_argument("split", choices=("review", "confirm"))
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    for line in (base / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        require(digest(base / name) == sha, name)
    package = base / "package"
    expected = read(base / "delivery.json")["results"][args.split]
    data = args.data.resolve(strict=True)
    out = args.output.resolve()
    os.umask(0o077)
    out.mkdir()
    env = dict(os.environ, UV_OFFLINE="1", PIP_NO_INDEX="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", BLIS_NUM_THREADS="1", MPLCONFIGDIR=str(out / "mpl"),
               PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="")
    for key in ("PYTHONOPTIMIZE", "PYTHONPATH"):
        env.pop(key, None)
    summary = {}
    for method, ref in expected["methods"].items():
        folder = out / method
        subprocess.run([sys.executable, "-B", package / "bench.py", data, args.split,
                        method, folder], env=env, check=True)
        report = read(folder / "report.json")
        require(report["method"] == method and report["split"] == args.split, method)
        require(digest(folder / "primary.bin") == report["primary"] == ref["primary_sha256"], method)
        groups = {}
        for case in report["cases"]:
            groups.setdefault(case["sequence"], []).append(case)
        require(len(groups) == expected["runs"] and len(report["cases"]) == expected["frames"], method)
        summary[method] = {}
        for name, value in ref["equal_run"].items():
            actual = fmean(fmean(row[name] for row in rows) for rows in groups.values())
            require(math.isclose(actual, value, rel_tol=1e-10, abs_tol=1e-14), (method, name))
            summary[method][name] = actual
    report = json.dumps(summary, allow_nan=False, indent=2)
    (out / "matched.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
