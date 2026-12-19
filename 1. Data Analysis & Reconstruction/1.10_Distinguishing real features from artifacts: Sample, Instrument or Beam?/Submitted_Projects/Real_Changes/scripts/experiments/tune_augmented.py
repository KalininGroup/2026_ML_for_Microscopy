"""Does adding realistic noise to 60 tuning recordings help? Tune one model on the augmented copies of them
(data/augmented-60, 10 copies each; copies with an imitated noise outside the three causes are left out), from the
same random start as the plain 60-run (copy 0 of each, unchanged), and score on the test (30) and validation (120).

    uv run python -m scripts.experiments.tune_augmented        writes reports/tuning-augmented-60.json

Needs data/augmented-60/cases.csv and flags.csv (scripts/experiments/augment.py) and
reports/augmented-60-evidence.json (scripts/measure.py).
"""
import json

from origin.data import table
from origin.model import OriginModel
from scripts.experiments.common import RESULTS, ROOT, START, TEST, VALIDATION, datasets, parallel, score
from scripts.tune import scrambled

DATA = ROOT / "data" / "augmented-60"
RUNS = ("plain 60", "augmented 60")


def job(name):
    cases = table(DATA / "cases.csv")
    labels = {k: f for k, f in table(DATA / "flags.csv").items() if f["origin"] != "outside"}
    evidence = [e for e in json.loads((RESULTS / "augmented-60-evidence.json").read_text()) if e["case"] in labels]
    chosen = [e for e in evidence if e["case"].endswith("-a00")] if name == "plain 60" else evidence
    model = OriginModel(scrambled(START.params, draw=0)).tune(chosen, cases, labels, say=lambda *_: None)
    out = dict(tuning=len(chosen), tuning_correct=model.correct(chosen, cases, labels),
               augmented_correct=model.correct(evidence, cases, labels), augmented_of=len(evidence))
    for set_name, data in datasets().items():
        if set_name in (TEST, VALIDATION):
            out[set_name] = score({e["case"]: model.decide(e, data.cases[e["case"]])["origin"]
                                   for e in data.evidence}, data, set_name)
    return out


def main():
    report = dict(zip(RUNS, parallel("scripts.experiments.tune_augmented", list(RUNS))))
    (RESULTS / "tuning-augmented-60.json").write_text(json.dumps(report, indent=1) + "\n")
    for name, r in report.items():
        print(name, r)


if __name__ == "__main__":
    main()
