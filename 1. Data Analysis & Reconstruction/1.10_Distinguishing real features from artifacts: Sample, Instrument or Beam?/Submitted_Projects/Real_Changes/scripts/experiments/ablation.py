"""Which parts of the decision logic earn their place? Remove one rule (or a group) at a time and score the result.

    uv run python -m scripts.experiments.ablation        writes reports/ablation.json and prints a table

Every variant is scored three ways:
- "submitted, as is": the submitted 5-model ensemble (config/cv), rule removed, thresholds unchanged;
- "single, as is":    the one model of config/config.toml (tuned on the 600 with every rule present), rule removed;
- "single, retuned":  the remaining thresholds tuned again on the tuning (600), from the same hand-set start
  (config/config-start.toml), so the other rules can take over what the removed one did.
Sets and scores as in scripts/experiments/common.py: the challenge score on the test (30) only, macro-F1 on the
validation (120) and tuning (600). The ensemble answers the test (30) and tuning (600) out of fold.
"""
import json

from scripts.experiments.common import (
    RESULTS,
    SINGLE,
    START,
    SUBMITTED,
    TEST,
    TUNING,
    VALIDATION,
    datasets,
    parallel,
    scores,
)

# the rules, in the order the model asks them (config.toml [decision] order), and the extra inputs
VARIANTS = {
    "full method": dict(),
    "without 1: detector defect": dict(skip=("defect",)),
    "without 2: crystal fringe jump": dict(skip=("fringe_step",)),
    "without 3a: drift from crystal fringes": dict(skip=("fringe_offset",)),
    "without 3b: unlogged drift": dict(skip=("drift",)),
    "without 3: both drift tests": dict(skip=("fringe_offset", "drift")),
    "without 4: sudden step": dict(skip=("step",)),
    "without 5: steady fall (beam)": dict(skip=("beam",)),
    "without both crystal tests (2, 3a)": dict(skip=("fringe_step", "fringe_offset")),
    "without the dose rule": dict(use_dose=False),
    "without the specimen name": dict(use_specimen=False),
    "without dose and specimen (the baseline's inputs)": dict(use_dose=False, use_specimen=False),
    "only rules 4 and 5 (step and fall)": dict(skip=("defect", "fringe_step", "fringe_offset", "drift")),
}


def variant(model, how):
    """A model (OriginModel or Ensemble) with the rules of `how` left out and its inputs switched off."""
    model = model.without(*how.get("skip", ()))
    for key in ("use_dose", "use_specimen"):
        if key in how:
            model = model.set(f"decision.{key}", how[key])
    return model


def job(name):
    how, sets = VARIANTS[name], datasets()
    tuning = sets[TUNING]
    retuned = variant(START, how).tune(tuning.evidence, tuning.cases, tuning.labels, say=lambda *_: None)
    return {"submitted, as is": scores(variant(SUBMITTED, how), sets),
            "single, as is": scores(variant(SINGLE, how), sets),
            "single, retuned": scores(retuned, sets)}


def main():
    report = dict(zip(VARIANTS, parallel("scripts.experiments.ablation", list(VARIANTS))))
    (RESULTS / "ablation.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{'variant':52s} | {'test (30): correct, challenge score; validation (120), tuning (600): correct':>40s}")
    for name, r in report.items():
        row = " | ".join(f"{how}: {s[TEST]['correct']:2d} {s[TEST]['challenge_score']:5.1f} "
                         f"{s[VALIDATION]['correct']:3d} {s[TUNING]['correct']:3d}" for how, s in r.items())
        print(f"{name:52s} | {row}")


if __name__ == "__main__":
    main()
