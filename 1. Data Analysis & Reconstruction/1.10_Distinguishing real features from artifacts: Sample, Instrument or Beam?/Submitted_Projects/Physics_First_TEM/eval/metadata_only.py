"""How much of the dev score needs the images? (added 17 Dec 2026 after an outside review; not a candidate)

    python eval/metadata_only.py                  # metadata-only rule, and sample-vs-instrument accuracy per method
    python eval/metadata_only.py --with-baseline  # also: kit baseline + the same metadata rule for `beam`

Metadata-only rule: `beam` if UiO-66, or graphene above the knock-on threshold, or accumulated dose >= Dc/2 (the same
declared priors as the rules); everything else gets one constant label, `sample`. No pixel is read.
Writes results/metadata_only.json. Post hoc: the dose principle was adopted after seeing dev errors.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from score_dev import baseline_predictions, bootstrap, official  # noqa: E402
from sib.io import dev_cases, load_cases  # noqa: E402
from sib.physics_priors import prior_features  # noqa: E402

TR = ROOT / "results" / "agent_traces"


def is_beam(c) -> bool:
    p = prior_features(c.meta)
    return c.specimen == "mof" or p["knockon_p"] > 0.5 or p["dose_over_dc"] >= 0.5


def metadata_predictions(cases) -> dict[str, str]:
    return {c.case: "beam" if is_beam(c) else "sample" for c in cases}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-baseline", action="store_true")
    a = ap.parse_args()
    cases = dev_cases()
    ids, t, sp = [c.case for c in cases], [c.label for c in cases], [c.specimen for c in cases]
    flag = np.array([is_beam(c) for c in cases])
    truth = np.array(t)
    res = {"beam_flagged_and_beam": int((flag & (truth == "beam")).sum()), "beam_total": int((truth == "beam").sum()),
           "false_beam": int((flag & (truth != "beam")).sum())}
    sub = pd.read_csv(ROOT / "submission" / "predictions.csv").set_index("case")["origin"]
    test = [c for c in load_cases() if c.split == "test"]
    res["test_beam_calls"] = int((sub == "beam").sum())
    res["test_beam_calls_equal_metadata_rule"] = bool(all((sub[c.case] == "beam") == is_beam(c) for c in test))
    dose = sorted(c.dose_rate for c in load_cases() if c.specimen == "bio")
    k = int(np.argmax(np.diff([d for d in dose if 0.8 < d < 2.0])))
    near = [d for d in dose if 0.8 < d < 2.0]
    res["bio_public_cases"], res["bio_empty_gap"] = len(dose), [near[k], near[k + 1]]

    def add(name, pred):
        p = [pred[c] for c in ids]
        s, ci = official(t, p, sp), bootstrap(t, p, sp)
        rest = truth != "beam"
        res[name] = {"final": s["final"], "ci": ci["final"], "correct_of_30": int((np.array(p) == truth).sum()),
                     "sample_vs_instrument_correct_of_20": int((np.array(p) == truth)[rest].sum())}

    meta = metadata_predictions(cases)
    add("metadata only (beam rule, rest = sample)", meta)
    add("rules, physics first (submitted)", pd.read_csv(ROOT / "results/dev_predictions_rules.csv").set_index("case")["origin"])
    st = pd.read_csv(ROOT / "results/student_dev_predictions.csv").set_index("case")
    add("student CNN", st["student"])
    add("teacher logistic (v3)", st["teacher"])
    for n, r in (("agent Sonnet v1", "claude-sonnet-5-5_medium_v1_r0"), ("agent Opus v1", "claude-opus-5-5_medium_v1_r0")):
        add(n, pd.read_csv(TR / r / "summary.csv").set_index("case")["label"])
    if a.with_baseline:
        b = baseline_predictions(cases)
        add("kit baseline", b)
        # cases the metadata clear of damage cannot be beam: a baseline `beam` there means "something changed"
        add("kit baseline + metadata rule", {c: "beam" if meta[c] == "beam" else ("instrument" if b[c] == "beam" else b[c]) for c in ids})
    (ROOT / "results" / "metadata_only.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
