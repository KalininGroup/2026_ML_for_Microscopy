"""Check the released tables without opening scans or private validation cases."""
import csv
import hashlib
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(path):
    with (HERE / path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def trace(method):
    rows = [r for r in read(f"../{method}/links.csv") if r.get("channel", "trace") == "trace"]
    indexed = {(r["first"], r["track"]): r for r in rows}
    assert len(indexed) == len(rows) == 82
    return indexed


def compare_trace():
    a, b = trace("tracking"), trace("discovery")
    assert a.keys() == b.keys()
    for k in a:
        for field in ("V", "assignment", "local", "raw"):
            # One local control differs by 4.66e-10 nA between exports.
            tolerance = 5e-10 if field == "local" else 0
            assert abs(float(a[k][field]) - float(b[k][field])) <= tolerance
    shared = [k for k in a if a[k]["accepted"] == b[k]["accepted"] == "1"]
    assert len(shared) == sum(int(r["accepted"]) for r in a.values()) == 45
    assert sum(int(r["accepted"]) for r in b.values()) == 48
    print(len(shared), "shared trace pairs, repeat disagreement in nA")
    for data, key in [(a, "assignment"), (a, "raw"), (a, "local"),
                      (a, "auto_loss"), (b, "discovery")]:
        print(key, round(mean(float(data[k][key]) for k in shared), 6))


def check_validation():
    aggregate = read("aggregate.csv")
    limits = read("limits.csv")
    subsets = read("sensitivity.csv")
    for r in aggregate + limits + subsets:
        f1 = 2 * int(r["tp"]) / (int(r["truth"]) + int(r["claims"]))
        assert math.isclose(f1, float(r["pair_f1"]))
    scores = {r["method"]: float(r["pair_f1"]) for r in aggregate}
    assert set(scores) == {"reference", "tracking", "discovery"}
    target = 1 - (1 - scores["reference"]) / 10
    for r in aggregate:
        method = r["method"]
        assert math.isclose(float(r["f1_target"]), target)
        assert scores[method] < target and r["meets_f1"] == "False"
        print(method, round(scores[method], 6), "retained", r["retained"],
              "of", r["moves"], "joined", r["bridged"], "of", r["replacements"])
        if method == "reference":
            continue
        folder = HERE.parent / method
        digest = hashlib.sha256((folder / "candidate.py").read_bytes()).hexdigest()
        assert digest == (folder / "READY").read_text().split()[0] == r["digest"]
        alternate = {x["assumed_truth"]: x for x in limits if x["method"] == method}
        assert alternate["move"]["retained"] == alternate["replace"]["bridged"] == "3"
    for r in read("differences.csv"):
        delta = scores[r["first"]] - scores[r["second"]]
        assert math.isclose(delta, float(r["delta"]))
        print(r["first"], "minus", r["second"], round(delta, 6), r["lo"], r["hi"])
    print("Target", round(target, 6))
    print("Without replacements", {r["method"]: round(float(r["pair_f1"]), 6)
                                   for r in subsets if r["subset"] == "exclude_replacements"})


if __name__ == "__main__":
    compare_trace()
    check_validation()
