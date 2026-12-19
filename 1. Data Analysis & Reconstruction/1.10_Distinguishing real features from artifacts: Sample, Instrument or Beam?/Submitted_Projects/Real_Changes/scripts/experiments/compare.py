"""Which parts matter, how few frames are enough, and do trained classifiers do better? Writes reports/comparison.json.

    uv run python -m scripts.experiments.compare

Sets and scores as in scripts/experiments/common.py: challenge score on the test (30) only, macro-F1 on the
validation (120). The method is the submitted ensemble (config/cv). The trained classifiers read the rule ratios
(measured value / threshold) of the single model in config/config.toml, without the dose rule.
"""
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from origin.data import table
from scripts.experiments.ablation import variant
from scripts.experiments.common import RESULTS, SINGLE, SUBMITTED, TEST, TUNING, VALIDATION, answers, datasets, score

SETS = datasets()
TESTS = tuple(SINGLE.order)       # defect, fringe_step, fringe_offset, drift, step, beam


def both(model):
    """The model's scores on the test (30) and the validation (120)."""
    return {name: score(answers(model, SETS[name]), SETS[name], name) for name in (TEST, VALIDATION)}


def numbers(e, case):
    d = SINGLE.set("decision.use_dose", False).decide(e, case)
    return [np.arctan(d[t]) for t in TESTS]


def main():
    report = {"full method": both(SUBMITTED), "without the dose rule": both(variant(SUBMITTED, dict(use_dose=False)))}
    for t in TESTS:
        report[f"without the {t} test"] = both(SUBMITTED.without(t))
    report["without both fringe tests"] = both(SUBMITTED.without("fringe_step", "fringe_offset"))

    # with n frames, an instrument change that starts later cannot be seen, so the same visible series are scored
    # throughout; the supplied baseline gets the same frames of the same series; "same inputs" is the method without
    # dose and specimen
    validation = SETS[VALIDATION]
    visible = {k for k in validation.labels if validation.labels[k]["onset"] in ("", "1", "2")}
    for n in (3, 4, 5):
        part = datasets(n)[VALIDATION].subset(lambda k: k in visible)
        baseline = table(RESULTS / "practice" / ("baseline.csv" if n == 5 else f"baseline-{n}-frames.csv"))
        same_inputs = variant(SUBMITTED, dict(use_dose=False, use_specimen=False))
        report[f"first {n} frames, {len(part)} of the {VALIDATION}"] = {
            "method": score(answers(SUBMITTED, part), part, VALIDATION),
            "method, same inputs": score(answers(same_inputs, part), part, VALIDATION),
            "baseline": score({e["case"]: baseline[e["case"]]["origin"] for e in part.evidence}, part, VALIDATION)}

    X = {e["case"]: numbers(e, data.cases[e["case"]]) for data in SETS.values() for e in data.evidence}
    truth = {k: data.labels[k]["origin"] for data in SETS.values() for k in (e["case"] for e in data.evidence)}
    models = {"logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression()),
              "random forest": lambda: RandomForestClassifier(500, random_state=0)}
    forest = None
    for model, make in models.items():
        for source in (TEST, TUNING):
            train = [e["case"] for e in SETS[source].evidence]
            fitted = make().fit([X[k] for k in train], [truth[k] for k in train])
            guess = lambda data, m=fitted: {e["case"]: str(a) for e, a in
                                            zip(data.evidence, m.predict([X[e["case"]] for e in data.evidence]))}
            out = {VALIDATION: score(guess(validation), validation, VALIDATION)}
            if source != TEST:
                out[TEST] = score(guess(SETS[TEST]), SETS[TEST], TEST)
            report[f"{model}, rule ratios without dose, trained on the {source}"] = out
            if model == "random forest" and source == TUNING:
                forest = guess(validation)

    supplied = table(RESULTS / "practice" / "baseline.csv")
    found_by = {"method": answers(SUBMITTED, validation),
                "baseline": {e["case"]: supplied[e["case"]]["origin"] for e in validation.evidence},
                f"random forest, trained on the {TUNING}": forest}
    report[f"right per specimen and cause, {VALIDATION}"] = {
        name: {specimen: {cause: [sum(found[k] == cause for k in group), len(group)]
                          for cause in ("sample", "instrument", "beam")
                          if (group := [k for k in found if validation.cases[k]["specimen"] == specimen
                                        and validation.labels[k]["origin"] == cause])}
               for specimen in ("gr", "bio", "mof", "au", "si", "sto")} for name, found in found_by.items()}

    (RESULTS / "comparison.json").write_text(json.dumps(report, indent=1) + "\n")
    per_specimen = report.pop(f"right per specimen and cause, {VALIDATION}")
    for name, found in per_specimen.items():
        print(name, found)
    for name, parts in report.items():
        print(f"{name:75s}", {k: (v["correct"], v["cases"], v.get("challenge_score", v["macro_f1"]))
                              for k, v in parts.items()})


if __name__ == "__main__":
    main()
