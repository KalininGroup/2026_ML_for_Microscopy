"""Decide every case, write predictions.csv, and score the method and the supplied baseline where labels exist.

    uv run python -m scripts.run            reuse the measured evidence in reports/
    uv run python -m scripts.run --measure  measure the challenge frames again first (about a minute)
"""
import csv
import hashlib
import json
import platform
import subprocess
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent      # the repository root
KIT = HERE / "data" / "starter-kit" / "challenges" / "05-sample-instrument-beam"
RESULTS = HERE / "reports"
SYNTHETIC = HERE / "data" / "synthetic"      # our simulated recordings and their labels
CONFIG = tomllib.loads((HERE / "config" / "config.toml").read_text())
MODELS = HERE / "config" / "cv"      # the 5 cross-validated models (scripts/cv.py): the submitted method
FIRST_UNTOUCHED = 21      # practice seeds from here on are kept out of tuning (validation)
sys.path.insert(0, str(KIT))
from baseline import classify, features  # noqa: E402
from score_origin import CONTESTED, macro_f1  # noqa: E402

from origin.model import Ensemble  # noqa: E402

ENSEMBLE = Ensemble.load(MODELS)


def entry(v: dict) -> dict:
    """One row of the submission: the challenge's two columns, then what explains the answer."""
    return {"case": v["case"], "origin": v["origin"],
            "reason": v["kind"],
            "first_frame": int(v["onset"]) + 1 if str(v["onset"]).strip() not in ("", "nan") else "",
            "confidence": v["sure"],
            "votes": v["votes"]}


def table(path):
    with open(path) as f:
        return {r["case"]: r for r in csv.DictReader(f)}


def always(cause, cases):
    return dict.fromkeys(cases, cause)


def score(found, labels, cases):
    pairs = [(labels[k]["origin"], found[k]) for k in found if k in labels]
    contested = [(labels[k]["origin"], found[k]) for k in found if k in labels and cases[k]["specimen"] in CONTESTED]
    out = dict(cases=len(pairs), right=sum(a == b for a, b in pairs), all=round(macro_f1(pairs), 1))
    if any(k.startswith("practice") for k in found):     # our simulated sets: plain macro-F1 only
        return out
    # the challenge's own score, only for its labelled recordings: the mean with graphene + frozen protein alone
    return out | dict(contested=round(macro_f1(contested), 1),
                      final=round((macro_f1(pairs) + macro_f1(contested)) / 2, 1))


def details(verdicts, labels):
    """The bonus: of the instrument cases that were found, how often are the kind and the onset frame right?"""
    group = dict(focus="optics", astigmatism="optics", defect="defect", drift="drift")
    named = lambda kind: next(g for word, g in (("astigmatism", "optics"), ("defect", "defect"), ("drift", "drift"))
                              if word in kind)
    found = [(v, labels[v["case"]]) for v in verdicts
             if v["origin"] == "instrument" == labels[v["case"]]["origin"]]
    return dict(found=len(found), kind_right=sum(named(v["kind"]) == group[t["kind"]] for v, t in found),
                onset_right=sum(int(v["onset"]) == int(t["onset"]) for v, t in found))


def judge(evidence, cases, cfg, labels):
    """Out-of-fold answers for pooled recordings, majority votes for the rest (origin.model.Ensemble)."""
    plain = ENSEMBLE.set("decision.use_dose", False).set("decision.use_specimen", False)
    verdicts = [ENSEMBLE.decide(e, cases[e["case"]]) for e in evidence]
    same = {e["case"]: plain.decide(e, cases[e["case"]])["origin"] for e in evidence}
    sure = [v for v in verdicts if v["case"] in labels and v["sure"] == "sure"]
    sure_right = sum(v["origin"] == labels[v["case"]]["origin"] for v in sure)
    return verdicts, dict(method=score({v["case"]: v["origin"] for v in verdicts}, labels, cases),
                          same_inputs=score(same, labels, cases),       # only what the baseline uses
                          sure=dict(cases=len(sure), right=sure_right))


def main():
    cfg = CONFIG
    if "--measure" in sys.argv:
        measure = HERE / "scripts" / "measure.py"
        subprocess.run([sys.executable, measure, KIT / "data", RESULTS / "evidence.json"], check=True)
    cases, labels = table(KIT / "data" / "cases.csv"), table(KIT / "data" / "dev_labels.csv")
    verdicts, scores = judge(json.loads((RESULTS / "evidence.json").read_text()), cases, cfg, labels)
    report = {"30 labelled cases (test, out of fold)": scores}
    baseline = {}
    for k in labels:
        d = np.load(KIT / "data" / cases[k]["file"])
        baseline[k] = classify(features(d["frames"], d["stage_nm"], float(cases[k]["pixel_A"])))
    scores["baseline"] = score(baseline, labels, cases)
    p_cases, p_labels = table(SYNTHETIC / "cases.csv"), table(SYNTHETIC / "labels.csv")
    p_baseline = table(RESULTS / "practice" / "baseline.csv")      # its answers, saved when the series were made
    p_evidence = json.loads((RESULTS / "practice" / "evidence.json").read_text())
    for name, seeds in (("practice, seeds 1-20 (tuning, out of fold)", range(1, FIRST_UNTOUCHED)),
                        ("practice, seeds 21-24 (validation, majority vote)", range(FIRST_UNTOUCHED, 25))):
        part = [e for e in p_evidence if int(e["case"].split("-")[1]) in seeds]
        answers, report[name] = judge(part, p_cases, cfg, p_labels)
        report[name]["instrument details"] = details(answers, p_labels)
        supplied = {e["case"]: p_baseline[e["case"]]["origin"] for e in part}
        report[name]["baseline"] = score(supplied, p_labels, p_cases)
        report[name]["always sample"] = score(always("sample", supplied), p_labels, p_cases)
    answers_only = [{k: v[k] for k in ("case", "origin")} for v in verdicts]
    blind = [entry(v) for v in verdicts if cases[v["case"]]["split"] == "test"]   # the 60 unlabelled: our entry
    for path, rows in ((RESULTS / "predictions.csv", answers_only), (RESULTS / "submission.csv", blind),
                       (RESULTS / "verdicts.csv", verdicts)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    record = dict(version=cfg["run"]["version"], python=platform.python_version(),
                  machine=f"{platform.system()} {platform.machine()}",
                  packages={p: version(p) for p in ("numpy", "scipy")},
                  kit_commit="8cc3755640e0c2b881a4c56113390a2a989ed2cc",
                  simulator_commit=(HERE / "data" / "starter-kit" / "TEMVIEW_COMMIT").read_text().strip(),
                  sha256={str(p.relative_to(HERE)): digest(p) for p in
                          [HERE / "config" / "config.toml", *sorted(MODELS.glob("*")), HERE / "uv.lock",
                           RESULTS / "predictions.csv", RESULTS / "submission.csv",
                           RESULTS / "evidence.json",
                           KIT / "data" / "cases.csv", KIT / "data" / "dev_labels.csv"]}, scores=report)
    (RESULTS / "run_record.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
