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
    for tag, methods in expected["movies"].items():
        for method, ref in methods.items():
            folder = out / (tag + "-" + method)
            subprocess.run([sys.executable, "-B", package / "replay.py", data, folder,
                            tag, method, args.split], env=env, check=True)
            result = read(folder / "summary.json")
            require(digest(folder / "masks.bin") == result["sha256"] == ref["sha256"], folder.name)
            for key in ("target_hash", "start", "stop", "errors", "n", "one_empty"):
                require(result[key] == ref[key], (folder.name, key))
            require(abs(result["mean_wall_px"] - ref["mean_wall_px"]) <= 1e-10, folder.name)
            summary.setdefault(method, []).append(result["fraction"])
    summary = {method: fmean(values) for method, values in summary.items()}
    for method, value in expected["equal_movie_fraction"].items():
        require(math.isclose(summary[method], value, rel_tol=1e-12), method)
    report = json.dumps(summary, allow_nan=False, indent=2)
    (out / "matched.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
