"""Offline: does track T's answer "second apex present or not" improve the kind of damage on the 50 val scans?

    F:/Anaconda/envs/microhack/python.exe results/track_a/d18_second_apex_kind.py               self-check, today's kinds, best case
    F:/Anaconda/envs/microhack/python.exe results/track_a/d18_second_apex_kind.py ANSWERS.csv   with and without the answers

ANSWERS.csv: columns scan_id, present (0 or 1), confidence (0 to 1, confidence in that answer); scans left out or below --confidence
count as "no answer". The network may look at the scan up to its last line, because the kind is scored there.

Where the kind is decided: `TipEventDetector.step` (copilot/detect/tip_event.py) returns class_probs from its second set of trees;
`SubmissionDetector.step` passes them on unchanged; the organisers take the largest of classes 1 to 4 on the last line if an alarm
went off, otherwise class 0. The alarm is therefore never touched here, only the kind of scans with an alarm.

Rule, fixed 2026-12-16 before any answer existed ("both" is the one that counts, the other two only explain it):
  present: the kind becomes double tip (3);   absent: a double tip becomes the most probable of the other three kinds.
--confidence (default 0.5) must be chosen by track T on other scans, never on val.
Input: d18_val_predictions.csv (`python -m copilot.detect.blind --split val`, commit 3f74297); alarms in the organisers' convention
from official_table.json. Range: 95 % of the paired change, resampling the scans within each true class 4000 times.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from copilot.official import scoring  # first: sets the DLL folder

DOUBLE = 3
RULES = {"both": (True, True), "present only": (True, False), "absent only": (False, True)}


def change(kind: np.ndarray, probs: np.ndarray, answer: np.ndarray, use_present: bool, use_absent: bool) -> np.ndarray:
    """New kinds. kind 0 = no alarm, stays 0. answer: 1 present, 0 absent, -1 none."""
    others = probs.copy()
    others[:, [0, DOUBLE]] = -1.0
    new = kind.copy()
    if use_present:
        new[(kind > 0) & (answer == 1)] = DOUBLE
    if use_absent:
        new = np.where((kind == DOUBLE) & (answer == 0), others.argmax(1), new)
    return new


def f1(true: np.ndarray, kind: np.ndarray) -> np.ndarray:
    counts = np.zeros((5, 5))
    np.add.at(counts, (true, kind), 1)
    total = counts.sum(0) + counts.sum(1)
    return 2 * np.diag(counts) / np.where(total > 0, total, 1)


def spread(true: np.ndarray, old: np.ndarray, new: np.ndarray, n: int = 4000) -> np.ndarray:
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(true == c) for c in range(5)]
    d = []
    for _ in range(n):
        i = np.concatenate([rng.choice(g, g.size) for g in groups])
        d.append(f1(true[i], new[i]).mean() - f1(true[i], old[i]).mean())
    return np.percentile(d, (2.5, 97.5))


def read() -> tuple[list[str], np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Scan names, true classes, class probabilities on the last line, kinds at both alarm levels."""
    with (HERE / "d18_val_predictions.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    names = [r["scan_id"] for r in rows]
    table = {r["scan_id"]: r for r in json.loads((HERE / "official_table.json").read_text())["ours"]["per_scan"]}
    true = np.array([table[n]["degradation_class"] for n in names])
    probs = np.array([[float(r[f"p_class_{c}"]) for c in range(5)] for r in rows])
    best = 1 + probs[:, 1:].argmax(1)
    kinds = {"own level": np.where([r["degraded"] == "1" for r in rows], best, 0),
             "organisers' convention": np.where([table[n]["predicted_onset"] >= 0 for n in names], best, 0)}
    assert np.array_equal(kinds["own level"], [int(r["predicted_class"]) for r in rows])
    assert np.array_equal(kinds["organisers' convention"], [table[n]["predicted_class"] for n in names])
    return names, true, probs, kinds


def show(title: str, names: list[str], true, probs, kinds, answer) -> None:
    print(f"\n{title}: {(answer == 1).sum()} present, {(answer == 0).sum()} absent, {(answer < 0).sum()} without an answer")
    damaged_by = {1: "yes", 0: "no"}
    for level, old in kinds.items():
        print(f"  {level}: kind F1 now {f1(true, old).mean():.3f}, double tip alone {f1(true, old)[DOUBLE]:.3f}")
        for rule, use in RULES.items():
            new = change(old, probs, answer, *use)
            assert np.array_equal(new > 0, old > 0), "the alarm was touched"
            lo, hi = spread(true, old, new)
            print(f"    {rule:13s} F1 {f1(true, new).mean():.3f} ({f1(true, new).mean() - f1(true, old).mean():+.3f} [{lo:+.3f}, {hi:+.3f}]), "
                  f"double tip {f1(true, new)[DOUBLE]:.3f}; changed {(new != old).sum()}, better {((new == true) & (old != true)).sum()}, "
                  f"worse {((new != true) & (old == true)).sum()}")
        new = change(old, probs, answer, True, True)
        for i in np.flatnonzero(new != old):
            print(f"      {names[i]}: true {true[i]}, kind {old[i]} -> {new[i]} (second apex: {damaged_by[int(answer[i])]})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("answers", nargs="?", type=Path)
    parser.add_argument("--confidence", type=float, default=0.5)
    args = parser.parse_args()
    names, true, probs, kinds = read()
    for level, want in (("own level", 0.696), ("organisers' convention", 0.701)):
        assert round(f1(true, kinds[level]).mean(), 3) == want, level
    k, p = np.array([0, 3, 3, 1]), np.array([[.6, .1, .1, .1, .1], [0, .1, .3, .5, .1], [0, .1, .3, .5, .1], [0, .6, .2, .1, .1]])
    assert change(k, p, np.array([1, 0, -1, 1]), True, True).tolist() == [0, 2, 3, 3]
    if args.answers is None:
        show("Best case, every answer right", names, true, probs, kinds, (true == DOUBLE).astype(int))
        print("\nall checks passed")
        return
    with args.answers.open(newline="") as fh:
        given = {r["scan_id"]: r for r in csv.DictReader(fh)}
    if unknown := set(given) - set(names):
        raise SystemExit(f"not val scans: {sorted(unknown)[:3]} ...")
    if bad := [n for n, r in given.items() if r["present"] not in ("0", "1") or not 0 <= float(r["confidence"]) <= 1]:
        raise SystemExit(f"present must be 0 or 1 and confidence 0 to 1: {bad[:3]}")
    answer = np.array([int(given[n]["present"]) if n in given and float(given[n]["confidence"]) >= args.confidence else -1 for n in names])
    show(f"{args.answers.name}, confidence >= {args.confidence}", names, true, probs, kinds, answer)


if __name__ == "__main__":
    main()
