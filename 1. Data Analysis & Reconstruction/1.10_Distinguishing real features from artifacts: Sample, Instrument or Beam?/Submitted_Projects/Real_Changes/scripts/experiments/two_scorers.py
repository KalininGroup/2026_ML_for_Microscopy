"""Two independent yes/no scorers, so one recording can carry both labels: instrument fault and beam damage.

    uv run python -m scripts.experiments.two_scorers           writes reports/two_scorers.json and reports/two_scorers.md
    uv run python -m scripts.experiments.two_scorers --report  rewrites only the markdown from the saved JSON

The instrument scorer says yes when any instrument rule fires (its ratio >= 1); the beam scorer says yes when the
beam rule fires. Both read the ratios that OriginModel.decide returns, so the rules are the same as in the
single-label program; only "the first rule that fires decides" is gone. The beam rule keeps the dose rule and gives
crystals 0, and it does not depend on any instrument rule, so no instrument rule can pre-empt it.

Each scorer's thresholds are tuned separately (OriginModel.tune, from the single model in config/config.toml) on the
augmented copies of the tuning (600) (data/augmented-600, copies with an imitated outside noise left out). Scored on:
the validation (120), the test (30), and a mixed set of augmented copies of the validation seeds 21-24
(augment_test.py), where some copies carry both faults. "Single label" is the single model's own answer; "submitted"
the submitted ensemble's (config/cv; majority vote except on the test (30), which it answers out of fold).

Note: decide() rounds ratios to 2 decimals, so a ratio of 0.995-0.999 counts as fired here. The number of such
borderline ratios is reported.
"""
import hashlib
import json
import platform
import sys

from origin import model as origin_model
from origin.data import table
from scripts.experiments.common import RESULTS, ROOT, SINGLE, SUBMITTED, TEST, VALIDATION, datasets, parallel

INSTRUMENT_TESTS = tuple(r for r in SINGLE.order if r != "beam")
INSTRUMENT_NOISES = ("hot_pixels", "dead_pixels", "bad_line", "vibration", "focus_drift")
OUTSIDE_NOISES = ("charging", "contamination")
BEAM_THRESHOLDS = [("decision", "beam_change"), ("dose", "faint_change"), ("dose.tolerated_e_per_A2", "bio"),
                   ("dose.tolerated_e_per_A2", "mof")]
INSTRUMENT_THRESHOLDS = [w for w in origin_model.TUNABLE if w not in BEAM_THRESHOLDS]
MIXED = "mixed (augmented copies of seeds 21-24)"
AUGMENTED_600 = ROOT / "data" / "augmented-600"
AUGMENTED_TEST = ROOT / "data" / "augmented-test"


def instrument_fault(v: dict) -> bool:
    return any(v[name] >= 1 for name in INSTRUMENT_TESTS)


def beam_damage(v: dict) -> bool:
    return v["beam"] >= 1


SCORERS = {"instrument": instrument_fault, "beam": beam_damage}


def both_answers(e, case, model) -> dict:
    """The two yes/no answers for one recording, from the ratios decide() computes."""
    v = model.decide(e, case)
    return dict(instrument=instrument_fault(v), beam=beam_damage(v), single=v["origin"], ratios=v)


def combined(answer: dict) -> str:
    """The single label the two scorers give together."""
    return {(False, False): "sample", (True, False): "instrument", (False, True): "beam",
            (True, True): "both"}[(answer["instrument"], answer["beam"])]


# ---- the data sets: evidence, case table, and the truth for each scorer ----

def truth_from_origin(origin: str) -> dict:
    return dict(instrument=origin == "instrument", beam=origin == "beam", label=origin)


def clean_set(data):
    return data.evidence, data.cases, {e["case"]: truth_from_origin(data.labels[e["case"]]["origin"])
                                       for e in data.evidence}


def augmented_set(folder, evidence_path):
    """Augmented copies: instrument = source was instrument or an instrument noise was added; beam = source was beam.
    Copies with an imitated noise outside the three causes are left out."""
    source = table(ROOT / "data" / "synthetic" / "labels.csv")
    cases, flags = table(folder / "cases.csv"), table(folder / "flags.csv")
    truth = {}
    for k, f in flags.items():
        if any(f[n] == "1" for n in OUTSIDE_NOISES):
            continue
        was = source[f["source"]]["origin"]
        instrument = was == "instrument" or any(f[n] == "1" for n in INSTRUMENT_NOISES)
        beam = was == "beam"
        label = "both" if instrument and beam else "instrument" if instrument else "beam" if beam else "sample"
        truth[k] = dict(instrument=instrument, beam=beam, label=label)
    evidence = [e for e in json.loads(evidence_path.read_text()) if e["case"] in truth]
    missing = sorted(set(truth) - {e["case"] for e in evidence})
    return evidence, cases, {e["case"]: truth[e["case"]] for e in evidence}, missing


# ---- tuning and scoring ----

def scorer_score(name):
    """Number of recordings where this scorer's yes/no is right (the score the tuning maximises)."""
    def score(model, evidence, cases, truth):
        return sum(SCORERS[name](model.decide(e, cases[e["case"]])) == truth[e["case"]][name] for e in evidence)
    return score


def job(name):
    """Tune one scorer's thresholds only (the others cannot change its answers), from config.toml."""
    evidence, cases, truth, _ = augmented_set(AUGMENTED_600, RESULTS / "augmented-600-evidence.json")
    tuned_names = INSTRUMENT_THRESHOLDS if name == "instrument" else BEAM_THRESHOLDS
    saved = origin_model.TUNABLE
    origin_model.TUNABLE = tuned_names          # OriginModel.tune moves the thresholds listed here
    try:
        tuned = SINGLE.tune(evidence, cases, truth, score=scorer_score(name), say=lambda *_: None)
    finally:
        origin_model.TUNABLE = saved
    where = [f"{s}.{k}" for s, k in tuned_names]
    return dict(start=scorer_score(name)(SINGLE, evidence, cases, truth),
                tuned=scorer_score(name)(tuned, evidence, cases, truth),
                thresholds={w: [SINGLE.get(w), tuned.get(w)] for w in where})


def merged(tuning: dict):
    """One model: config.toml with each scorer's thresholds from that scorer's tuning."""
    model = SINGLE
    for name in SCORERS:
        for where, (_, value) in tuning[name]["thresholds"].items():
            model = model.set(where, value)
    return model


def yes_no(pairs) -> dict:
    tp = sum(a and b for a, b in pairs)
    fp = sum(a and not b for a, b in pairs)
    fn = sum(b and not a for a, b in pairs)
    right = sum(a == b for a, b in pairs)
    return dict(n=len(pairs), right=right, accuracy=round(right / len(pairs), 3),
                precision=round(tp / (tp + fp), 3) if tp + fp else None,
                recall=round(tp / (tp + fn), 3) if tp + fn else None, tp=tp, fp=fp, fn=fn, positives=tp + fn)


def evaluate(model, evidence, cases, truth) -> dict:
    answers = {e["case"]: both_answers(e, cases[e["case"]], model) for e in evidence}
    out = {name: yes_no([(answers[k][name], truth[k][name]) for k in answers]) for name in SCORERS}
    labels = {k: combined(a) for k, a in answers.items()}
    out["combined"] = dict(right=sum(labels[k] == truth[k]["label"] for k in answers), n=len(answers),
                           said_both=sum(v == "both" for v in labels.values()),
                           confusion=confusion([(truth[k]["label"], labels[k]) for k in answers]))
    out["single_label"] = dict(right=sum(answers[k]["single"] == truth[k]["label"] for k in answers), n=len(answers))
    both = [k for k in answers if truth[k]["label"] == "both"]
    if both:
        out["both_labels_cases"] = dict(n=len(both), both_right=sum(labels[k] == "both" for k in both),
                                        instrument_right=sum(answers[k]["instrument"] for k in both),
                                        beam_right=sum(answers[k]["beam"] for k in both))
    out["borderline_ratios"] = sum(any(0.995 <= answers[k]["ratios"][n] < 1.005 for n in (*INSTRUMENT_TESTS, "beam"))
                                   for k in answers)
    return out


def confusion(pairs) -> dict:
    """truth -> answer -> count."""
    table_ = {}
    for t, a in pairs:
        table_.setdefault(t, {}).setdefault(a, 0)
        table_[t][a] += 1
    return table_


# ---- report ----

def pct(r):
    return f"{r['right']}/{r['n']}"


def pr(r):
    return f"{r['precision']} / {r['recall']}" if r["positives"] else f"- / - (no positives; {r['fp']} false yes)"


def write_markdown(report):
    sets = report["sets"]
    lines = ["# Two independent scorers: instrument fault yes/no, beam damage yes/no", "",
             "Current method: evidence measured with `[filters] compare = \"parametric\"`, the rules "
             + ", ".join(INSTRUMENT_TESTS) + " (instrument) and beam. Each recording gets two answers. Instrument: "
             "does any instrument rule fire? Beam: does the beam rule (with the dose rule) fire? Same rules and "
             "ratios as `origin/model.py`, without \"the first rule that fires decides\". Thresholds start from the "
             "single model in config.toml and are tuned separately per scorer on the augmented copies of the "
             "tuning (600).", "",
             "## Summary", "",
             "Right answers, with config.toml thresholds / with thresholds tuned per scorer. Single label = the "
             "single model's own answer (config.toml); submitted = the submitted ensemble's answer.", "",
             "| Set | Instrument yes/no | Beam yes/no | Combined label | Single label | Submitted |",
             "|---|---|---|---|---|---|"]
    for name, s in sets.items():
        c, t = s["config.toml"], s["tuned"]
        lines.append(f"| {name} | {pct(c['instrument'])} / {pct(t['instrument'])} | {pct(c['beam'])} / "
                     f"{pct(t['beam'])} | {pct(c['combined'])} / {pct(t['combined'])} | "
                     f"{pct(c['single_label'])} | {pct(s['submitted'])} |")
    mixed = sets[MIXED]
    bc, bt = mixed["config.toml"].get("both_labels_cases"), mixed["tuned"].get("both_labels_cases")
    lines += ["", "\"Single label\" and \"Submitted\" are scored against the single label (on the mixed set they "
              "can never be right on a both-labels case). \"Combined label\" maps the two answers to sample / "
              "instrument / beam / both; on the clean sets the truth is a single cause, so 'both' counts as wrong "
              "there.", ""]
    if bc:
        lines += [f"**Both-labels cases in the mixed set: {bc['n']}. Both labels right: {bc['both_right']} "
                  f"(config.toml) / {bt['both_right']} (tuned).** With config.toml the instrument fault is found in "
                  f"{bc['instrument_right']} and the beam damage in {bc['beam_right']}.", ""]
    said_both = {n: s["config.toml"]["combined"]["confusion"].get("instrument", {}).get("both", 0)
                 for n, s in sets.items()}
    lines += ["Instrument recordings answered 'both' (config.toml), which the single-label program hides because "
              "the instrument rules come first: " + ", ".join(f"{n} {k}" for n, k in said_both.items()) + ". "
              "Combined label right, config.toml -> tuned: " + ", ".join(
                  f"{n} {s['config.toml']['combined']['right']} -> {s['tuned']['combined']['right']}"
                  for n, s in sets.items()) + ".", ""]
    lines += ["## Details", "", "### Precision / recall (config.toml thresholds; tuned)", "",
              "| Set | Instrument P / R | Beam P / R |", "|---|---|---|"]
    for name, s in sets.items():
        c, t = s["config.toml"], s["tuned"]
        lines.append(f"| {name} | {pr(c['instrument'])}; {pr(t['instrument'])} | {pr(c['beam'])}; "
                     f"{pr(t['beam'])} |")
    lines += ["", "### Data", ""]
    for name, s in sets.items():
        lines.append(f"- **{name}**: {s['n']} recordings, {s['note']}")
    tuning = report["tuning"]
    lines += ["", "### Tuning", "",
              f"On {tuning['recordings']} augmented copies of seeds 1-20 ({tuning['both_cases']} carry both faults; "
              f"{len(tuning['missing'])} kept copy could not be measured). Score: yes/no right for that scorer. "
              "OriginModel.tune from config.toml; each scorer moves only its own thresholds.", "",
              "| Scorer | Right with config.toml | Right after tuning |", "|---|---|---|"]
    for name in SCORERS:
        lines.append(f"| {name} | {tuning[name]['start']} | {tuning[name]['tuned']} |")
    lines += ["", "Thresholds that changed (config.toml -> tuned):", ""]
    for name in SCORERS:
        for k, (a, b2) in tuning[name]["thresholds"].items():
            if a != b2:
                lines.append(f"- {name}: `{k}` {a:g} -> {b2:g}")
    lines += ["", "### Combined label, truth -> answer", ""]
    for (name, s), which in ((x, w) for x in sets.items() for w in ("config.toml", "tuned")):
        conf = s[which]["combined"]["confusion"]
        rows = [f"{t} -> " + ", ".join(f"{a} {n}" for a, n in sorted(row.items())) for t, row in sorted(conf.items())]
        lines.append(f"- {name}, {which}: " + "; ".join(rows))
    lines += ["", "### Notes", "",
              "- decide() rounds ratios to 2 decimals, so a ratio of 0.995-0.999 counts as fired. Recordings with a "
              "ratio within 0.005 of 1 (tuned): " + ", ".join(f"{n} {s['tuned']['borderline_ratios']}"
                                                            for n, s in sets.items()) + ".",
              "- The mixed set is synthetic noise added after simulation (augment.py); its instrument noises are "
              "not the same faults TEM-view simulates. Guess: results on it say more about detecting added detector "
              "and blur noise than about real double faults.",
              "- The clean sets have single-cause labels, so they cannot show whether a 'both' answer is right; "
              "only the mixed set can.",
              f"- Run record: version {report['record']['version']}, inputs hashed in reports/two_scorers.json.", ""]
    (RESULTS / "two_scorers.md").write_text("\n".join(lines))


def main():
    if "--report" in sys.argv:       # rebuild the markdown from the saved JSON, without tuning again
        write_markdown(json.loads((RESULTS / "two_scorers.json").read_text()))
        return
    _, _, aug_truth, missing = augmented_set(AUGMENTED_600, RESULTS / "augmented-600-evidence.json")
    tuning = dict(recordings=len(aug_truth), both_cases=sum(t["label"] == "both" for t in aug_truth.values()),
                  missing=missing)
    tuning |= dict(zip(SCORERS, parallel("scripts.experiments.two_scorers", list(SCORERS))))
    for name in SCORERS:
        print(name, tuning[name]["start"], "->", tuning[name]["tuned"])
    final = merged(tuning)

    data = datasets()
    sets = {VALIDATION: (*clean_set(data[VALIDATION]), "single-cause labels, never used for tuning"),
            TEST: (*clean_set(data[TEST]), "single-cause labels (the labelled challenge recordings)")}
    m_ev, m_cases, m_truth, m_missing = augmented_set(AUGMENTED_TEST, RESULTS / "augmented-test-evidence.json")
    counts = {lab: sum(t["label"] == lab for t in m_truth.values()) for lab in ("sample", "instrument", "beam", "both")}
    sets[MIXED] = (m_ev, m_cases, m_truth, f"3 copies of each (copy 0 unchanged), outside-noise copies left out, "
                                          f"{len(m_missing)} not measurable; truth counts {counts}")
    report_sets = {}
    for name, (ev, cases, truth, note) in sets.items():
        submitted = sum(SUBMITTED.decide(e, cases[e["case"]])["origin"] == truth[e["case"]]["label"] for e in ev)
        report_sets[name] = dict(n=len(ev), note=note, submitted=dict(right=submitted, n=len(ev)),
                                 **{"config.toml": evaluate(SINGLE, ev, cases, truth),
                                    "tuned": evaluate(final, ev, cases, truth)})
        print(name, {k: v for k, v in report_sets[name]["tuned"].items() if k != "combined"})

    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    inputs = [ROOT / "config" / "config.toml", *sorted((ROOT / "config" / "cv").glob("*")), ROOT / "uv.lock",
              ROOT / "src" / "origin" / "model.py", ROOT / "scripts" / "experiments" / "two_scorers.py",
              RESULTS / "augmented-600-evidence.json", RESULTS / "augmented-test-evidence.json",
              RESULTS / "practice" / "evidence.json", ROOT / "data" / "synthetic" / "labels.csv",
              RESULTS / "evidence.json", AUGMENTED_TEST / "flags.csv", AUGMENTED_600 / "flags.csv"]
    record = dict(version="0.2.0", program_version=SINGLE.get("run.version"), python=platform.python_version(),
                  machine=f"{platform.system()} {platform.machine()}",
                  sha256={str(p.relative_to(ROOT)): digest(p) for p in inputs})
    report = dict(record=record, tuning=tuning,
                  tuned_thresholds={w: final.get(w) for name in SCORERS for w in tuning[name]["thresholds"]},
                  sets=report_sets)
    (RESULTS / "two_scorers.json").write_text(json.dumps(report, indent=1) + "\n")
    write_markdown(report)


if __name__ == "__main__":
    main()
