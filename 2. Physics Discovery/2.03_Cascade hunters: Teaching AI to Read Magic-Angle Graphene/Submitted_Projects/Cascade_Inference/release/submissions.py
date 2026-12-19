"""Verify local submission custody. Only --prepare-task3 can create a file."""
import argparse
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import subprocess

from cascade_hunters.score import _read

from approaches.phase4.evidence import CONFIG
from approaches.phase4.ledger import checked, load, plain, sha
from approaches.phase4.reveal import PANELS
from approaches.phase4.seal import verified
from scripts.blind import COUNT, CSV_NAME, HEADER, SUBMISSION, check_ids

TASK2 = SUBMISSION / CSV_NAME
TASK3 = SUBMISSION / "task3.csv"
RECEIPT = SUBMISSION / ".blind-attempt/record.json"


def check_files(digests):
    for name, expected in digests.items():
        if sha(plain(Path(name))) != expected:
            raise ValueError(f"Digest mismatch for {name}")


def verify_history(manifest):
    """Require original ancestry and unchanged scientific sources, outputs and guards."""
    for key in ("freeze", "execution", "experimental_seal", "research_base"):
        subprocess.run(["git", "merge-base", "--is-ancestor", manifest[key], "HEAD"], check=True)
    subprocess.run([
        "git", "diff", "--exit-code", "--quiet", manifest["research_base"], "--",
        "approaches", "configs", "src", "evaluation", "scripts", "tests",
        "env.sh", ".python-version", "uv.lock", "pyproject.toml", "notes/*/*",
        "figures/curated/*/*", "results/curated/*/*",
        ":(exclude)approaches/.gitkeep", ":(exclude)configs/.gitkeep",
        ":(exclude)figures/curated/phase4/README.md",
        ":(exclude)results/curated/phase4/README.md",
        ":(exclude)results/curated/phase4/plot_data.json",
    ], check=True)


def validate_task2(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != list(HEADER):
            raise ValueError("Task 2 header mismatch")
        ids = []
        for row in reader:
            if len(row) != len(HEADER) or not all(math.isfinite(float(x)) for x in row[1:]):
                raise ValueError("Invalid Task 2 coordinates")
            ids.append(row[0])
    check_ids(ids)
    if ids != sorted(ids) or list(_read(path)) != ids:
        raise ValueError("Unexpected Task 2 order or starter parsing")


def verify_task2(manifest):
    check_files(manifest["private_sha256"])
    receipt = load(RECEIPT)
    expected = dict(status="complete", worker_invocations=1, rows=COUNT, columns=list(HEADER),
                    revision=manifest["execution"], csv_sha256=sha(TASK2), csv=TASK2.name,
                    artifact_sha256=sha(Path("artifacts/a4/direct_s31.npz")))
    for field in ("selection", "freeze", "dataset", "seed"):
        expected[field] = manifest[field]
    if any(receipt[k] != v for k, v in expected.items()):
        raise ValueError("Inconsistent Task 2 receipt")
    # The authenticated bytes preserve Phase 3's ID check. Never reopen blind inputs.
    validate_task2(TASK2)


def frozen_panels():
    seal = verified()
    reveal, = [r for r in load(CONFIG)["records"] if r["stage"] == "reveal"]
    folder, record = checked(reveal["id"], "reveal")
    if (sha(folder / "record.json") != reveal["sha256"] or record["previous"] != seal["id"]
            or record["n"] != seal["n"]):
        raise ValueError("Unverified experimental join")
    return load(folder / "comparison.json")["panels"]


def task3_bytes(panels):
    if set(panels) != set(PANELS.values()):
        raise ValueError("Incomplete or unexpected panel set")
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["dataset", "panel", "theta", "eps", "w0w1"])
    for (dataset, panel), name in PANELS.items():
        point = panels[name]["matching"]["primary"]["point"]
        if len(point) != 3 or any(type(v) not in (int, float) or not math.isfinite(v) for v in point):
            raise ValueError("Invalid primary grid point")
        writer.writerow([dataset, panel, *point])
    return stream.getvalue().encode("ascii")


def verify_or_create(path, expected, create):
    plain(path)
    if create and not path.exists():
        with path.open("xb") as stream:
            stream.write(expected)
    if path.read_bytes() != expected:
        raise ValueError("Task 3 differs from the frozen primary matches. Preserved existing file.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-task3", action="store_true",
                        help="Create the missing private CSV from the verified reveal only")
    args = parser.parse_args()
    os.umask(0o077)
    manifest = load(Path("release/manifest.json"))
    verify_history(manifest)
    check_files(manifest["tracked_sha256"])
    for path in (TASK2, TASK3, RECEIPT):
        subprocess.run(["git", "check-ignore", "-q", str(path)], check=True)
    verify_task2(manifest)
    payload = task3_bytes(frozen_panels())
    if hashlib.sha256(payload).hexdigest() != manifest["task3_sha256"]:
        raise ValueError("Experimental export differs from the reviewed CSV")
    verify_or_create(TASK3, payload, args.prepare_task3)
    check_files(manifest["private_sha256"])
    for path, count in ((TASK2, COUNT), (TASK3, len(PANELS))):
        print(f"{path}  {count} rows  SHA-256 {sha(path)}")


if __name__ == "__main__":
    main()
