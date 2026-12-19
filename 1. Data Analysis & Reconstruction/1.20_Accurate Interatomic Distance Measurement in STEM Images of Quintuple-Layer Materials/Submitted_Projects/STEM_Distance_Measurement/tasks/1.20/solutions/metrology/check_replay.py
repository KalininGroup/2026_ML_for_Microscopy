"""Compare run.sh output to the packaged freeze without requiring the old run."""

import argparse
import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path

KEYS = {
    "metrics": ("split", "method", "set", "kind"),
    "curves": ("split", "change", "delta_pm", "method", "set"),
    "contrasts": ("split", "method", "baseline", "kind"),
}
COUNTS = {"columns", "misses", "extras", "eligible", "n", "geometries"}


def table(path, keys, skip_optional):
    rows = {}
    with path.open(newline="") as stream:
        data = csv.DictReader(stream)
        for row in data:
            if skip_optional and row["split"] == "multislice":
                continue
            key = tuple(row[k] for k in keys)
            if key in rows or None in row or None in row.values():
                raise ValueError(f"{path} duplicate or malformed {key}")
            rows[key] = row
    if not rows:
        raise ValueError(f"{path} empty")
    return rows, data.fieldnames


def compare(reference, replay, name, skip_optional=False):
    keys = KEYS[name]
    a, header = table(reference / f"{name}.csv", keys, skip_optional)
    b, fields = table(replay / f"{name}.csv", keys, False)
    if header != fields or a.keys() != b.keys():
        raise ValueError(
            f"{name} schema or row identities differ, "
            f"examples {sorted(a.keys() ^ b.keys())[:3]}"
        )
    stats = defaultdict(lambda: [0, 0, 0, 0.0])
    for key, row in a.items():
        result = stats[key[0]]
        result[0] += 1
        result[1] += row != b[key]
        for field in header:
            if field in keys:
                continue
            x, y = row[field], b[key][field]
            if field in COUNTS or not x or not y:
                if x != y:
                    raise ValueError(f"{key} {field} {x!r} != {y!r}")
                continue
            diff = abs(float(x) - float(y))
            if not math.isfinite(diff):
                raise ValueError(f"{key} {field} non-finite")
            result[2] += diff > 1e-8
            result[3] = max(result[3], diff)
    return stats


def check(run, reference, skip_optional):
    hashes = {}
    for line in (reference / "models.sha256").read_text().splitlines():
        digest, model = line.split()
        hashes[model] = digest
    if set(hashes) != {p.name for p in (run / "unet").glob("*.npz")}:
        raise ValueError("checkpoint set changed")
    failed = False
    for name, digest in hashes.items():
        actual = hashlib.sha256((run / "unet" / name).read_bytes()).hexdigest()
        print(name, actual, "exact" if actual == digest else "DIFF")
        failed |= actual != digest
    print("table split rows changed_rows fields_above_1e-8 max_abs")
    for name in KEYS:
        for split, result in compare(
            reference, run / "evidence", name, skip_optional
        ).items():
            print(name, split, *result)
            failed |= result[2] > 0
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--reference", type=Path, default=Path(__file__).parent / "evidence"
    )
    parser.add_argument("--without-multislice", action="store_true")
    args = parser.parse_args()
    raise SystemExit(int(check(args.run, args.reference, args.without_multislice)))
