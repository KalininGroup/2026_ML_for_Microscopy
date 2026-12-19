"""Per-case "not sure" flag on the submitted labels (pre-registration v3 amendment). Labels never change.

    python scripts/flag_uncertain.py   (-> results/not_sure_dev.json, adds not_sure/flags to submission/predictions_explained.csv)

Flag A: the split-conformal set at alpha = 0.1 (synthetic-trained logistic, calibrated on synthetic; same split and
seed as eval/conformal.py) is not exactly {rules' label}. Flag B: the Opus 5.5 prompt-v1 majority of 3 disagrees
with the rules. not_sure = A or B.
"""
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
from sib import rules  # noqa: E402
from sib.models import MAIN, ORIGINS, SimModel, apply_facts  # noqa: E402

RAW, TR = ROOT / "results" / "raw", ROOT / "results" / "agent_traces"


def conformal_sets(df):
    sim = load_sim([RAW / "feat_v1.csv", RAW / "feat_v2.csv"])
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(sim))
    tr, rest = sim.iloc[idx[: len(sim) // 2]], sim.iloc[idx[len(sim) // 2:]]
    cal = rest.iloc[: len(rest) // 2]
    m = SimModel(MAIN, "logreg").fit(tr)
    Pc = apply_facts(m.proba(cal), cal)
    sc = 1 - Pc[np.arange(len(cal)), [list(ORIGINS).index(o) for o in cal.label]]
    k = int(np.ceil((len(sc) + 1) * 0.9))
    qhat = float(np.sort(sc)[min(k, len(sc)) - 1])
    P = apply_facts(m.proba(df), df)
    return [set(ORIGINS[P[i] >= 1 - qhat]) for i in range(len(df))]


def flags(df, rule_labels, agent):
    S = conformal_sets(df)
    out = []
    for i, c in enumerate(df.case):
        A = S[i] != {rule_labels[i]}
        B = agent[c] != rule_labels[i]
        f = (["conformal set " + "/".join(sorted(S[i]))] if A else []) + ([f"agent says {agent[c]}"] if B else [])
        out.append((A or B, "; ".join(f)))
    return out


def main():
    ch = pd.read_csv(RAW / "feat_challenge.csv")
    thr = rules.calibrate(load_sim([RAW / "feat_v1.csv", RAW / "feat_v2.csv"]), 0.99)
    # dev evaluation
    dev = ch[ch.split == "dev"].reset_index(drop=True)
    rl = list(rules.predict(dev, thr, True)[0])
    ag = agent_majority([TR / f"claude-opus-5-5_medium_v1_r{r}" for r in range(3)])
    fl = flags(dev, rl, ag)
    ok = np.array([p == t for p, t in zip(rl, dev.label)])
    ns = np.array([f[0] for f in fl])
    A = np.array(["conformal" in f[1] for f in fl])
    B = np.array(["agent" in f[1] for f in fl])
    res = {"n": len(dev), "rule_errors": int((~ok).sum())}
    for name, m in (("A_conformal", A), ("B_agent", B), ("not_sure", ns)):
        res[name] = {"flagged": int(m.sum()), "errors_caught": int((~ok & m).sum()),
                     "acc_flagged": float(ok[m].mean()) if m.any() else None,
                     "acc_unflagged": float(ok[~m].mean()) if (~m).any() else None}
        print(f"{name:12s} flagged {m.sum():2d}/30, catches {(~ok & m).sum()}/{(~ok).sum()} rule errors; "
              f"accuracy flagged {res[name]['acc_flagged']}, unflagged {res[name]['acc_unflagged']}")
    (ROOT / "results" / "not_sure_dev.json").write_text(json.dumps(res, indent=1))
    # test: add columns, labels untouched
    sub = pd.read_csv(ROOT / "submission" / "predictions_explained.csv")
    test = ch[ch.split == "test"].set_index("case").loc[list(sub.case)].reset_index()
    agt = agent_majority([TR / f"claude-opus-5-5_medium_v1_r{r}_test" for r in range(3)])
    ft = flags(test, list(sub.origin), agt)
    sub["not_sure"] = [f[0] for f in ft]
    sub["flags"] = [f[1] for f in ft]
    before = pd.read_csv(ROOT / "submission" / "predictions.csv")
    assert list(before.sort_values("case").origin) == list(sub.sort_values("case").origin)  # labels unchanged
    sub.to_csv(ROOT / "submission" / "predictions_explained.csv", index=False)
    print(f"test: not sure on {sub.not_sure.sum()}/60 cases")


if __name__ == "__main__":
    main()
