"""A model tuned to name the cause AND the frame where an instrument fault starts (the challenge's bonus).
Tuned on the tuning (600), which carry the start frame; scored once on the validation (120) and the test (30).

    uv run python -m scripts.experiments.tune_onset        writes reports/tune_onset.json

Score while tuning: one point for the right cause, and one more for the right start frame of an instrument fault.
Both runs start from the hand-set values (config/config-start.toml), so the two differ only in what is rewarded.
One model each, not the ensemble.
"""
import json

from scripts.experiments.common import RESULTS, START, TUNING, VALIDATION, datasets, parallel
from scripts.experiments.compare_tunings import metrics

SETS = datasets()


def cause_and_onset(model, evidence, cases, labels):
    points = 0
    for e in evidence:
        d, truth = model.decide(e, cases[e["case"]]), labels[e["case"]]
        points += d["origin"] == truth["origin"]
        if truth["origin"] == "instrument" == d["origin"] and str(d["onset"]) == truth["onset"]:
            points += 1
    return points


def onsets(model, data):
    found = [(model.decide(e, data.cases[e["case"]]), data.labels[e["case"]]) for e in data.evidence
             if data.labels[e["case"]]["origin"] == "instrument"]
    hit = [(d, t) for d, t in found if d["origin"] == "instrument"]
    exact = sum(str(d["onset"]) == t["onset"] for d, t in hit)
    return dict(instrument=len(found), found=len(hit), start_frame_exact=exact)


RUNS = {"cause only": None, "cause and start frame": cause_and_onset}


def job(name):
    tuning = SETS[TUNING]
    model = START.tune(tuning.evidence, tuning.cases, tuning.labels, score=RUNS[name], say=lambda *_: None)
    return {**metrics(model), f"start frame, {VALIDATION}": onsets(model, SETS[VALIDATION]),
            f"start frame, {TUNING}": onsets(model, tuning),
            "thresholds": {k: float(v) for k, v in model.thresholds().items()}}


def main():
    report = dict(zip(RUNS, parallel("scripts.experiments.tune_onset", list(RUNS))))
    (RESULTS / "tune_onset.json").write_text(json.dumps(report, indent=1) + "\n")
    for name, r in report.items():
        print(name, {k: v for k, v in r.items() if k != "thresholds"})


if __name__ == "__main__":
    main()
