"""Check the archived or freshly generated predictions on one analytical drawing."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPECTED = HERE / "expected.json"
HASHES = {
    "packet.csv": "d11d3ec09cf7c42f14fd21ee573a548c977b2dd5d95e1c5c6eb5c27661283850",
    "targets.csv": "2623ec47cec9d251a18e568e6f17fc34a3efff0b0a02b2f5096a5e63f40bc9d4",
    "expected.json": "f13e2cf27f4966cb17564ac51dfde420f0e13475ad0eadfce849d806e4b39480",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(filename):
    for name, digest in HASHES.items():
        require(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest,
                f"Reference file changed: {name}")
    with (HERE / "targets.csv").open(encoding="utf-8", newline="") as stream:
        targets = [(float(row["x_px"]), float(row["y_px"])) for row in csv.DictReader(stream)]
    require(len(targets) == 97, "Expected 97 synthetic sites")
    saved = json.loads(EXPECTED.read_bytes())
    current = json.loads(filename.read_bytes())
    for key in ("schema", "field_id", "percent", "measured_positions", "support_sha256",
                "observed_sha256", "rule", "backend", "diagnostic_only"):
        require(saved[key] == current[key], f"Changed {key}")
    for arm, n in (("direct", 99), ("completed", 98)):
        result = current["outputs"][arm]
        reference = saved["outputs"][arm]
        require(result["status"] == "issued" and result["count"] == n == len(result["sites"]),
                f"Unexpected {arm} status or count")
        require(result["list_limit"]["gate"] == reference["list_limit"]["gate"], "Changed gate")
        matches, missed_calls = set(), []
        for rank, (site, original) in enumerate(zip(result["sites"], reference["sites"]), 1):
            for key in ("x_px", "y_px", "score"):
                require(math.isclose(site[key], original[key], rel_tol=0.0, abs_tol=1e-5),
                        f"{arm} rank {rank} differs in {key}")
            xy = site["x_px"], site["y_px"]
            distances = [math.dist(xy, point) for point in targets]
            neighbors = [i for i, d in enumerate(distances) if d <= 3.0]
            # Only this drawing has disjoint matches. General scoring uses assignment.
            require(len(neighbors) <= 1 and matches.isdisjoint(neighbors),
                    "This fixture must have unambiguous one-to-one matches")
            if neighbors:
                matches.update(neighbors)
            else:
                missed_calls.append(rank)
            if arm == "direct" and rank in (1, 98):
                outcome = "hit" if neighbors else "false call"
                print(f"Direct rank {rank} ({xy[0]:.3f}, {xy[1]:.3f})"
                      f"  nearest target {min(distances):.3f} px  {outcome}")
        require(len(matches) == len(targets), f"{arm} target count changed")
        print(f"{arm}  {n} calls  {len(matches)} matches  {len(missed_calls)} false calls")
    source = "stored" if filename.resolve() == EXPECTED else "supplied"
    print(f"PASS  Checked {source} physical predictions on one synthetic drawing.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", default=EXPECTED,
                        help="JSON produced by the physical packet command. Defaults to saved output.")
    args = parser.parse_args()
    try:
        verify(args.file)
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        parser.error(str(exc))
