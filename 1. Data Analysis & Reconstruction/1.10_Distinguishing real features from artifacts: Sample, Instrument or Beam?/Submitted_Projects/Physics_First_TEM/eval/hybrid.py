"""Pre-registered hybrid (docs/preregistration.md, v2 amendment): rules decide, the agent decides low-confidence cases.

    python eval/hybrid.py --agent-runs results/agent_traces/claude-opus-5-5_medium_v1_r0 ..._r1 ..._r2 [--split dev|test]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from evaluate import load_sim  # noqa: E402
from score_dev import bootstrap, official  # noqa: E402
from sib import rules  # noqa: E402

TAU = float(np.log(1.5))


def agent_majority(runs):
    tabs = [pd.read_csv(Path(r) / "summary.csv").set_index("case")["label"] for r in runs]
    out = {}
    for c in tabs[0].index:
        votes = [t.get(c) for t in tabs if isinstance(t.get(c), str)]
        cnt = Counter(votes).most_common()
        out[c] = cnt[0][0] if len(cnt) == 1 or cnt[0][1] > cnt[1][1] else tabs[0][c]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-runs", nargs="+", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--write", default=None, help="write predictions csv (test)")
    a = ap.parse_args()
    ch = pd.read_csv(ROOT / "results/raw/feat_challenge.csv")
    df = ch[ch.split == a.split].reset_index(drop=True)
    sim = load_sim([ROOT / "results/raw/feat_v1.csv", ROOT / "results/raw/feat_v2.csv"])
    thr = rules.calibrate(sim, 0.99)
    rp, _ = rules.predict(df, thr, physics_first=True)
    mg = np.array([rules.margin(r, thr) for _, r in df.iterrows()])
    ag = agent_majority(a.agent_runs)
    agp = np.array([ag.get(c, "") for c in df.case])
    for tau_name, tau in (("log1.5 (pre-registered)", TAU), ("log1.25", np.log(1.25)), ("log2", np.log(2.0))):
        low = mg < tau
        hp = np.where(low, agp, rp)
        line = f"tau={tau_name:24s} deferred {int(low.sum())}/{len(df)}"
        if a.split == "dev":
            t, sp = list(df.label), list(df.specimen)
            s, ci = official(t, list(hp), sp), bootstrap(t, list(hp), sp)
            line += "  " + "  ".join(f"{k} {s[k]:.1f} [{ci[k][0]:.1f},{ci[k][1]:.1f}]" for k in s)
            if tau == TAU:
                for c, l, m_, r_, g_ in zip(df.case, df.label, mg, rp, agp):
                    if m_ < tau:
                        print(f"   deferred {c} margin {m_:.2f} rules {r_} agent {g_} true {l}")
        print(line)
        if tau == TAU and a.write:
            pd.DataFrame({"case": df.case, "origin": hp}).sort_values("case").to_csv(ROOT / a.write, index=False)
    if a.split == "dev":
        t, sp = list(df.label), list(df.specimen)
        for name, p in (("rules alone", rp), ("agent alone (majority)", agp)):
            s, ci = official(t, list(p), sp), bootstrap(t, list(p), sp)
            print(f"{name:34s} " + "  ".join(f"{k} {s[k]:.1f} [{ci[k][0]:.1f},{ci[k][1]:.1f}]" for k in s))


if __name__ == "__main__":
    main()
