"""Set the decision thresholds on synthetic tuning recordings only: practice seeds 1-20 (600 recordings), starting
from the hand-set values of version 0.5.0.

    uv run python -m scripts.tune        writes config.toml with the tuned values and reports/tuning.json

Each threshold in turn is tried over a grid from a quarter to four times its value; the value that gets the most
tuning recordings right replaces it only if it gets more right (where several
tie, the middle of that run of values). Passes repeat until nothing
changes. Neither the 30 labelled recordings nor the validation seeds 21-24 (kept out of tuning) are looked at.
"""
import copy
import json
import re
import tomllib
from pathlib import Path

import numpy as np

from origin.decide import decide
from scripts.run import RESULTS, SYNTHETIC, table

HERE = Path(__file__).resolve().parent.parent      # the repository root
TUNING_SEEDS = range(1, 21)   # all 600 tuning recordings; 60 scored lower on validation (learning.py)
START = HERE / "config" / "config-start.toml"
TUNED = [("decision", k) for k in ("defect_sigmas", "drift_gain", "drift_explained", "step_gap", "step_t",
                                   "fringe_misfit", "fringe_contrast", "fringe_offset", "beam_change")] + \
    [("dose", "faint_change")]
TOLERATED = ["bio", "mof"]          # dose.tolerated_e_per_A2
FACTORS = 2.0 ** np.linspace(-2, 2, 41)


def get(cfg, where):
    return cfg["dose"]["tolerated_e_per_A2"][where] if where in TOLERATED else cfg[where[0]][where[1]]


def put(cfg, where, value):
    if where in TOLERATED:
        cfg["dose"]["tolerated_e_per_A2"][where] = value
    else:
        cfg[where[0]][where[1]] = value


def correct(cfg, evidence, cases, labels):
    return sum(decide(e, cases[e["case"]], cfg)["origin"] == labels[e["case"]]["origin"] for e in evidence)


def search(cfg, evidence, cases, labels, say=print, score=None):
    """Coordinate search: each threshold over FACTORS, kept only where more tuning recordings come out right
    (or, with score, where that function of (cfg, evidence, cases, labels) is higher)."""
    score = score or correct
    cfg = copy.deepcopy(cfg)
    best = score(cfg, evidence, cases, labels)
    say(f"start: {best}/{len(evidence)}")
    for sweep in range(20):
        changed = False
        for where in TUNED + TOLERATED:
            base = get(cfg, where)
            trial = copy.deepcopy(cfg)
            scores = []
            for f in FACTORS:
                put(trial, where, float(base * f))
                scores.append(score(trial, evidence, cases, labels))
            top = np.flatnonzero(np.array(scores) == max(scores))
            if max(scores) > best:      # move only when it gets more right; then to the middle of the best run
                put(cfg, where, round(float(base * FACTORS[top[len(top) // 2]]), 4))
                best, changed = max(scores), True
            say(f"pass {sweep + 1} {where}: {base:.4g} -> {get(cfg, where):.4g}  ({best})")
        if not changed:
            break
    return cfg, best


def scrambled(cfg, draw):
    """Forget the hand-set values: each threshold starts anywhere from a quarter to four times them."""
    cfg = copy.deepcopy(cfg)
    rng = np.random.default_rng(1000 + draw)
    for where in TUNED + TOLERATED:
        put(cfg, where, float(get(cfg, where) * 2.0 ** rng.uniform(-2, 2)))
    return cfg


def main():
    cfg = tomllib.loads(START.read_text())      # the hand-set values of version 0.5.0, as the starting point
    cases, labels = table(SYNTHETIC / "cases.csv"), table(SYNTHETIC / "labels.csv")
    evidence = [e for e in json.loads((RESULTS / "practice" / "evidence.json").read_text())
                if int(e["case"].split("-")[1]) in TUNING_SEEDS]
    start = {str(w): get(cfg, w) for w in TUNED + TOLERATED}
    cfg, best = search(cfg, evidence, cases, labels)
    text = (HERE / "config" / "config.toml").read_text()
    for where in TUNED:
        text = re.sub(rf"^({where[1]} = )[0-9.e-]+", rf"\g<1>{get(cfg, where)}", text, flags=re.M)
    for name in TOLERATED:
        text = re.sub(rf"({name} = )[0-9.]+", rf"\g<1>{get(cfg, name)}", text)
    text = re.sub(r'^version = ".*"', 'version = "0.6.0"', text, flags=re.M)
    (HERE / "config" / "config.toml").write_text(text)
    (RESULTS / "tuning.json").write_text(json.dumps(dict(
        tuned_on=f"practice seeds {list(TUNING_SEEDS)}, {len(evidence)} recordings, start: hand-set values",
        correct=best, of=len(evidence),
        start=start, tuned={str(w): get(cfg, w) for w in TUNED + TOLERATED}), indent=1) + "\n")


if __name__ == "__main__":
    main()
