"""All dev results in one table (results/scoreboard_dev.json/.csv), recomputed from saved predictions and features.

    python eval/scoreboard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from evaluate import load_sim  # noqa: E402
from hybrid import agent_majority  # noqa: E402
from metadata_only import metadata_predictions  # noqa: E402
from score_dev import baseline_predictions, bootstrap, official  # noqa: E402
from sib import rules  # noqa: E402
from sib.io import dev_cases  # noqa: E402
from sib.models import MAIN, ORIGINS, SimModel, apply_facts  # noqa: E402

TR = ROOT / "results" / "agent_traces"


def main():
    cases = dev_cases()
    ids = [c.case for c in cases]
    t, sp = [c.label for c in cases], [c.specimen for c in cases]
    ch = pd.read_csv(ROOT / "results/raw/feat_challenge.csv")
    dev = ch[ch.split == "dev"].set_index("case").loc[ids].reset_index()
    sim = load_sim([ROOT / "results/raw/feat_v1.csv", ROOT / "results/raw/feat_v2.csv"])
    thr = rules.calibrate(sim, 0.99)
    preds = []
    b = baseline_predictions(cases)
    preds.append(("Public baseline (kit)", "baseline", [b[c] for c in ids]))
    mo = metadata_predictions(cases)
    preds.append(("Metadata only, no image *", "baseline", [mo[c] for c in ids]))
    preds.append(("Rules, null test first (before dose principle)", "rules", list(rules.predict(dev, thr, False)[0])))
    preds.append(("Rules, physics first *", "rules", list(rules.predict(dev, thr, True)[0])))
    for kind, name in (("hgb", "Gradient boosting, synthetic-trained"), ("logreg", "Logistic, synthetic-trained")):
        m = SimModel(MAIN, kind).fit(sim)
        preds.append((name, "classifier", list(ORIGINS[apply_facts(m.proba(dev), dev).argmax(1)])))

    def agent(run):
        s = pd.read_csv(TR / run / "summary.csv").set_index("case")["label"]
        return [s.get(c, "") for c in ids]
    preds.append(("Claude agent v0 prompt (Sonnet 5.5)", "agent", agent("claude-sonnet-5-5_medium_v0_r0")))
    preds.append(("Claude agent v1 prompt * (Sonnet 5.5, 3 runs identical)", "agent", agent("claude-sonnet-5-5_medium_v1_r0")))
    preds.append(("Claude agent v1 prompt * (Opus 5.5, 3 runs identical)", "agent", agent("claude-opus-5-5_medium_v1_r0")))
    ag = agent_majority([TR / f"claude-opus-5-5_medium_v1_r{r}" for r in range(3)])
    mg = np.array([rules.margin(r, thr) for _, r in dev.iterrows()])
    rp = rules.predict(dev, thr, True)[0]
    hy = [ag[c] if m_ < np.log(1.5) else r_ for c, m_, r_ in zip(ids, mg, rp)]
    preds.append(("Hybrid rules + Opus agent (pre-registered)", "hybrid", hy))
    sm = agent_majority([TR / f"claude-sonnet-5-5_medium_v2sim_r{r}_sim" for r in range(3)])
    preds.append(("Claude agent + digital-twin experiments * (P4b, Sonnet, 3 runs)", "agent", [sm[c] for c in ids]))
    ts = ROOT / "results" / "student_dev_predictions.csv"
    if ts.exists():
        st = pd.read_csv(ts).set_index("case")
        for col, name in (("teacher", "Teacher: logistic on v3 synthetic (P3b)"),
                          ("student", "Student CNN, teacher soft labels (P3b, 3 seeds)"),
                          ("student_principle", "Student CNN + dose principle (post-hoc **)")):
            preds.append((name, "posthoc" if col.endswith("principle") else "classifier", [st.loc[c, col] for c in ids]))
    rows = []
    for name, kind, p in preds:
        s, ci = official(t, p, sp), bootstrap(t, p, sp)
        rows.append({"name": name, "kind": kind, "all": s["all"], "contested": s["contested"], "final": s["final"],
                     "lo": ci["final"][0], "hi": ci["final"][1]})
        print(f"{name:58s} all {s['all']:.1f} contested {s['contested']:.1f} final {s['final']:.1f} [{ci['final'][0]:.1f}, {ci['final'][1]:.1f}]")
    (ROOT / "results" / "scoreboard_dev.json").write_text(json.dumps(rows, indent=1))
    pd.DataFrame(rows).to_csv(ROOT / "results" / "scoreboard_dev.csv", index=False)


if __name__ == "__main__":
    main()
