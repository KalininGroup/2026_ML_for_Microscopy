"""Seal the internal test set (7 images + 7 masks) and audit how often it was used.

python scripts/seal_test_set.py --write   # ONCE: record SHA-256 of every test file in test_set.sha256 (commit it)
python scripts/seal_test_set.py           # any time (and before submitting): check the seal + test-use log

The check fails (exit code 1) if
  - a test file was changed, added or removed since the seal,
  - a test image is byte-identical to a train/val image (leak),
  - a run was evaluated on test more than once, or a variant has more final test runs than final seeds.
Test uses come from logs/<variant>/test_results.jsonl, written by `python -m steelseg.evaluate --final`.
test_set.sha256 uses the standard format, so `sha256sum -c test_set.sha256` also works (Linux/macOS/Git Bash)."""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "test_set.sha256"
VARIANTS = ("b0", "b1", "b2", "b3")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_files():
    return sorted((RAW / "test").glob("*/*.png"), key=lambda p: (p.parent.name, int(p.stem)))


def write(force):
    if MANIFEST.exists() and not force:
        sys.exit(f"{MANIFEST.name} already exists. The seal is written once; use --force only by team decision.")
    lines = [f"{sha256(p)}  {p.relative_to(ROOT).as_posix()}" for p in test_files()]
    MANIFEST.write_text("\n".join(lines) + "\n")
    print(f"Sealed {len(lines)} test files in {MANIFEST.name}. Commit it now.")


def check():
    problems = []
    if not MANIFEST.exists():
        sys.exit(f"{MANIFEST.name} not found: run with --write first.")
    sealed = dict(reversed(line.split("  ", 1)) for line in MANIFEST.read_text().splitlines() if line.strip())
    current = {p.relative_to(ROOT).as_posix(): sha256(p) for p in test_files()}
    for f in sorted(set(sealed) | set(current)):
        if f not in current:
            problems.append(f"missing test file: {f}")
        elif f not in sealed:
            problems.append(f"new file in test set: {f}")
        elif sealed[f] != current[f]:
            problems.append(f"test file changed: {f}")
    print(f"Seal: {len(current)} test files checked against {MANIFEST.name}.")

    others = {sha256(p): p.relative_to(ROOT).as_posix() for s in ["train", "val"] for p in (RAW / s / "input").glob("*.png")}
    for f, h in current.items():
        if "/input/" in f and h in others:
            problems.append(f"test image {f} is identical to {others[h]}")
    print(f"Leak: test images compared with {len(others)} train/val images.")

    n_seeds = len(yaml.safe_load((ROOT / "experiment_spec.yaml").read_text())["seeds"]["final"])
    print(f"Test uses (allowed: 1 per run, at most {n_seeds} runs per variant):")
    for v in VARIANTS:
        p = ROOT / "logs" / v / "test_results.jsonl"
        recs = [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
        recs = [r for r in recs if r.get("split", "test") == "test"]
        per_run = collections.Counter(r["run_id"] for r in recs)
        print(f"  {v}: {len(recs)} evaluation(s), {len(per_run)} run(s)")
        problems += [f"{v}: run {r} evaluated on test {n} times" for r, n in per_run.items() if n > 1]
        if len(per_run) > n_seeds:
            problems.append(f"{v}: {len(per_run)} runs evaluated on test (more than {n_seeds} final seeds)")

    if problems:
        print("\nFAILED:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("\nOK: test set sealed and unchanged, no extra test use.")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--write", action="store_true", help="record the seal (once)")
    a.add_argument("--force", action="store_true", help="overwrite an existing seal (team decision only)")
    args = a.parse_args()
    write(args.force) if args.write else check()
