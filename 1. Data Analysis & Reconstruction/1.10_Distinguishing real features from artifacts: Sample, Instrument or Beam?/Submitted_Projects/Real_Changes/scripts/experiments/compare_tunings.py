"""Compare tuning sets: clean or noise-augmented, 60, 120 or 600 synthetic recordings. Every tuned model (one
model, not the ensemble) gets the same metrics: the test (30) with its challenge score, how often a "sure" answer on
it is correct, the validation (120) with macro-F1, and the answers it would submit for the 60 unlabelled challenge
recordings (sample / instrument / beam).

    uv run python -m scripts.experiments.compare_tunings        writes reports/compare_tunings.json

All runs except the "hand-set start" ones begin from the same random start (draw 0 of scripts/tune.scrambled), so the
tuning data is the only difference. Augmented copies with an imitated noise outside the three causes are left out of
tuning. Needs data/augmented-60, augmented-seeds3-4 and augmented-600 (cases.csv and flags.csv; made by
scripts/experiments/augment.py) and their measured evidence in reports/augmented-*-evidence.json.
"""
import json
import sys

from origin.data import challenge, table
from origin.model import OriginModel
from scripts.experiments.common import RESULTS, ROOT, START, TEST, TUNING, VALIDATION, datasets, parallel, score
from scripts.tune import scrambled

SETS = datasets()


def augmented(folder, evidence_file, copies):
    data = ROOT / "data" / folder
    cases, flags = table(data / "cases.csv"), table(data / "flags.csv")
    keep = {k for k, f in flags.items() if f["origin"] != "outside" and int(k[-2:]) < copies}
    found = [e for e in json.loads((RESULTS / evidence_file).read_text()) if e["case"] in keep]
    return found, cases, flags


def clean(seeds):
    data = SETS[TUNING]
    return [e for e in data.evidence if int(e["case"].split("-")[1]) in seeds], data.cases, data.labels


def merge(*parts):
    evidence, cases, labels = [], {}, {}
    for found, table_, truth in parts:
        evidence += found
        cases |= table_
        labels |= truth
    return evidence, cases, labels


TUNING_SETS = {
    "60 clean": lambda: clean((1, 2)),
    "60 clean + noisy copies = 180": lambda: augmented("augmented-60", "augmented-60-evidence.json", 3),
    "60 clean + noisy copies = 600": lambda: augmented("augmented-60", "augmented-60-evidence.json", 10),
    "120 clean": lambda: clean((1, 2, 3, 4)),
    "120 clean + noisy copies = 360": lambda: merge(
        augmented("augmented-60", "augmented-60-evidence.json", 3),
        augmented("augmented-seeds3-4", "augmented-seeds3-4-evidence.json", 3)),
    "600 clean": lambda: clean(range(1, 21)),
    "600 clean + noisy copies = 3000": lambda: augmented("augmented-600", "augmented-600-evidence.json", 5),
}
HAND_SET = {"600 clean, hand-set start": TUNING_SETS["600 clean"],
            "600 clean + noisy copies = 3000, hand-set start": TUNING_SETS["600 clean + noisy copies = 3000"]}


def metrics(model) -> dict:
    """One model on the test (30), the validation (120) and the 60 unlabelled challenge recordings."""
    test = SETS[TEST]
    said = {e["case"]: model.decide(e, test.cases[e["case"]]) for e in test.evidence}
    sure = [test.labels[k]["origin"] == v["origin"] for k, v in said.items() if v["sure"] == "sure"]
    validation = SETS[VALIDATION]
    unlabelled = challenge().subset(lambda k: k not in test.labels)
    submit = [model.decide(e, unlabelled.cases[e["case"]])["origin"] for e in unlabelled.evidence]
    return {TEST: score({k: v["origin"] for k, v in said.items()}, test, TEST),
            f"sure and correct, {TEST}": f"{sum(sure)}/{len(sure)}",
            VALIDATION: score({e["case"]: model.decide(e, validation.cases[e["case"]])["origin"]
                               for e in validation.evidence}, validation, VALIDATION),
            "submitted sample/instrument/beam": "/".join(str(submit.count(c)) for c in ("sample", "instrument", "beam"))}


def job(name):
    if name in HAND_SET:
        evidence, cases, labels = HAND_SET[name]()
        start = START
    else:
        evidence, cases, labels = TUNING_SETS[name]()
        start = OriginModel(scrambled(START.params, draw=0))
    model = start.tune(evidence, cases, labels, say=lambda *_: None)
    return dict(tuning=len(evidence), tuning_correct=model.correct(evidence, cases, labels), **metrics(model))


def main():
    names = sys.argv[1:] or [*HAND_SET, *TUNING_SETS]
    report = dict(zip(names, parallel("scripts.experiments.compare_tunings", names)))
    path = RESULTS / "compare_tunings.json"
    old = json.loads(path.read_text()) if sys.argv[1:] and path.exists() else {}     # only some runs: keep the rest
    path.write_text(json.dumps(old | report, indent=1) + "\n")
    print(f"{'tuned on':48s} {'n':>5s} {'test':>4s} {'score':>6s} {'sure ok':>8s} {'valid':>5s} {'F1':>5s}  submitted s/i/b")
    for name, m in report.items():
        t, v = m[TEST], m[VALIDATION]
        print(f"{name:48s} {m['tuning']:5d} {t['correct']:4d} {t['challenge_score']:6.1f} "
              f"{m[f'sure and correct, {TEST}']:>8s} {v['correct']:5d} {v['macro_f1']:5.1f}  "
              f"{m['submitted sample/instrument/beam']}")


if __name__ == "__main__":
    main()
