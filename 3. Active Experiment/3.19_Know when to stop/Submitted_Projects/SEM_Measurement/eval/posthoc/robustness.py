"""POST HOC robustness analysis (2026-12-17), written after an external review. Trains nothing,
calls no API: it only re-reads saved per-episode results.

Questions:
  1. How uncertain is the gap high_gate@2/3 - always_high? Bootstrap over regions (resampled within
     specimen, 4 regions each), macro over specimens, 10000 resamples, seed 0.
  2. Where does the gap come from? Per microscope, and with/without the TESCAN VEGA3.
  3. Does it depend on the -2 wrong-stop penalty? Penalties 1, 2, 3 (lambda = 0.1).
  4. How many episodes does the gate change? Wrong stops avoided vs correct answers rejected.
  5. Does vision change the agent's actions? Action disagreement full vs no_vision (and the other
     ablations) compared with the disagreement between repetitions of the same configuration.

Sets: round1 = llm_subset (48), round2 = round2_subset (48), shifted = all 496 shifted episodes.

Usage: python eval/posthoc/robustness.py
Output: results/posthoc/robustness.json and robustness.md
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.ds_common import DS, load_episodes  # noqa: E402

CONFIG = "subset_v1"
LAM = 0.1
TOL = 5.0
N_BOOT = 10_000
OUT = ROOT / "results/posthoc"


def read_csv(path):
    """Uncompressed CSV if present (local run), else the versioned .csv.gz (fresh clone)."""
    return pd.read_csv(path if path.exists() else path.with_name(path.name + ".gz"), low_memory=False)


def load():
    er = read_csv(DS / CONFIG / "episode_results.csv")
    ah = er[er.policy == "always_high"].copy()
    ph = read_csv(DS / CONFIG / "posthoc/episode_results.csv")
    hg = ph[ph.policy == "high_gate@0.67"].copy()
    eps = {e["roi"]: e for e in load_episodes(False)}
    cols = ["roi", "specimen", "sem", "accepted", "error_pp", "utility@0.1"]
    df = ah[cols].merge(hg[cols], on=["roi", "specimen", "sem"], suffixes=("_ah", "_hg"))
    df = df[df.roi.isin(eps)].copy()  # drops the in-domain starter_tiles copies (__s4)
    df["region"] = df.roi.str.split("__").str[0]
    for s in ("stratum", "llm_subset", "round2_subset"):
        df[s] = df.roi.map(lambda r, s=s: eps[r].get(s, False))
    df["accepted_hg"] = df.accepted_hg.astype(bool)
    df["accepted_ah"] = df.accepted_ah.astype(bool)
    # base utility = utility@0.1 + cost term; rebuild with another penalty
    for p in ("ah", "hg"):
        df[f"wrong_{p}"] = df[f"accepted_{p}"] & (df[f"error_pp_{p}"] > TOL)
        df[f"right_{p}"] = df[f"accepted_{p}"] & (df[f"error_pp_{p}"] <= TOL)
    return df


def util(df, p, pen):
    """Utility@0.1 with wrong-stop penalty `pen` (the stored one uses 2)."""
    return df[f"utility@0.1_{p}"] + (2 - pen) * df[f"wrong_{p}"].astype(float)


def macro(df, col):
    return float(df.groupby("specimen")[col].mean().mean())


def gap_stats(d, pen=2):
    d = d.assign(u_hg=util(d, "hg", pen), u_ah=util(d, "ah", pen))
    return {"high_gate": macro(d, "u_hg"), "always_high": macro(d, "u_ah"),
            "gap": macro(d, "u_hg") - macro(d, "u_ah"), "n": int(len(d))}


def bootstrap(d, pen=2):
    rng = np.random.default_rng(0)
    d = d.assign(diff=util(d, "hg", pen) - util(d, "ah", pen))
    # per (specimen, region): sum and count, so resampled regions keep their episode weight
    g = d.groupby(["specimen", "region"])["diff"].agg(["sum", "count"]).reset_index()
    specs = sorted(g.specimen.unique())
    arrs = {s: g[g.specimen == s][["sum", "count"]].to_numpy() for s in specs}
    out = np.empty(N_BOOT)
    for b in range(N_BOOT):
        vals = []
        for s in specs:
            a = arrs[s]
            pick = a[rng.integers(0, len(a), len(a))]
            vals.append(pick[:, 0].sum() / pick[:, 1].sum())
        out[b] = np.mean(vals)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {"ci95": [float(lo), float(hi)], "p_gap_le_0": float((out <= 0).mean())}


def counts(d):
    return {"wrong_stops_avoided": int((d.wrong_ah & ~d.accepted_hg).sum()),
            "correct_rejected": int((d.right_ah & ~d.accepted_hg).sum()),
            "coverage_high_gate": float(d.accepted_hg.mean())}


def vision():
    base = ROOT / "results/agent" / CONFIG / "test"

    def actions(cfg):
        reps = []
        for f in sorted((base / f"claude-opus-5-5__lam0.1__{cfg}").glob("rep*.jsonl")):
            recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
            reps.append({r["roi"]: r["decision"]["action"] for r in recs})
        return reps

    def wrong(cfg):
        n = w = 0
        for f in sorted((base / f"claude-opus-5-5__lam0.1__{cfg}").glob("rep*.jsonl")):
            for l in f.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    r = json.loads(l)
                    n += 1
                    w += r["decision"]["action"] == "accept" and r["error_pp"] is not None and r["error_pp"] > TOL
        return w / n

    def disagree(a, b):
        keys = set(a) & set(b)
        return sum(a[k] != b[k] for k in keys) / len(keys)

    full = actions("full")
    res = {"full_vs_full_between_reps": float(np.mean([disagree(a, b) for a, b in itertools.combinations(full, 2)])),
           "wrong_stop_rate": {"full": wrong("full")}}
    for cfg in ("no_vision", "no_literature", "no_metadata"):
        other = actions(cfg)
        res[f"full_vs_{cfg}"] = float(np.mean([disagree(a, b) for a in full for b in other]))
        res["wrong_stop_rate"][cfg] = wrong(cfg)
    return res


def main():
    df = load()
    sets = {"round1 (llm_subset)": df[df.llm_subset], "round2 (round2_subset)": df[df.round2_subset],
            "all shifted (496)": df[df.stratum == "shifted"]}
    res = {"label": "POST HOC (2026-12-17, after external review). Saved results only.",
           "config": CONFIG, "lambda": LAM, "sets": {}}
    for name, d in sets.items():
        r = {"gap@pen2": {**gap_stats(d), **bootstrap(d)}, "counts": counts(d),
             "penalty": {str(p): gap_stats(d, p) for p in (1, 2, 3)},
             "without_VEGA3": gap_stats(d[~d["sem"].str.contains("VEGA")]),
             "per_sem": {}}
        for sem, g in d.groupby("sem"):
            r["per_sem"][sem] = {"n": int(len(g)),
                                 "always_high": float(g["utility@0.1_ah"].mean()),
                                 "high_gate": float(g["utility@0.1_hg"].mean()),
                                 "always_high_wrong_rate": float(g.wrong_ah.mean()),
                                 "high_gate_coverage": float(g.accepted_hg.mean()),
                                 **counts(g)}
        res["sets"][name] = r
    res["agent_vision"] = vision()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "robustness.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")

    L = ["# POST HOC robustness of `high_gate@2/3` vs `always_high` (2026-12-17)", "",
         "Written after an external review, from saved per-episode results only (no training, no API). "
         "Utility at λ = 0.1, macro over specimens unless noted. Not pre-registered.", ""]
    L += ["## Gap, bootstrap and counts", "",
          "| set | n | high_gate | always_high | gap | 95 % CI (regions) | P(gap ≤ 0) | wrong stops avoided | correct rejected | gap without VEGA3 |",
          "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    for name, r in res["sets"].items():
        g, c = r["gap@pen2"], r["counts"]
        L.append(f"| {name} | {g['n']} | {g['high_gate']:+.2f} | {g['always_high']:+.2f} | {g['gap']:+.2f} | "
                 f"[{g['ci95'][0]:+.2f}, {g['ci95'][1]:+.2f}] | {g['p_gap_le_0']:.2f} | {c['wrong_stops_avoided']} | "
                 f"{c['correct_rejected']} | {r['without_VEGA3']['gap']:+.2f} |")
    L += ["", "## Wrong-stop penalty", "", "| set | penalty | high_gate | always_high | gap |", "|---|---:|---:|---:|---:|"]
    for name, r in res["sets"].items():
        for p, g in r["penalty"].items():
            L.append(f"| {name} | −{p} | {g['high_gate']:+.2f} | {g['always_high']:+.2f} | {g['gap']:+.2f} |")
    L += ["", "## Per microscope (mean over episodes, not macro)", "",
          "| set | microscope | n | always_high | high_gate | always_high wrong-stop rate | high_gate coverage | wrong stops avoided | correct rejected |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in res["sets"].items():
        for sem, s in r["per_sem"].items():
            L.append(f"| {name} | {sem} | {s['n']} | {s['always_high']:+.2f} | {s['high_gate']:+.2f} | "
                     f"{s['always_high_wrong_rate']:.0%} | {s['high_gate_coverage']:.0%} | {s['wrong_stops_avoided']} | {s['correct_rejected']} |")
    v = res["agent_vision"]
    L += ["", "## Does vision change the agent's actions? (Opus, round 1, 3 reps each)", "",
          f"- Action disagreement between repetitions of `full`: {v['full_vs_full_between_reps']:.0%}",
          *[f"- `full` vs `{c}`: {v[f'full_vs_{c}']:.0%}" for c in ("no_vision", "no_literature", "no_metadata")],
          "- Wrong-stop rate (fraction of all episodes): " + ", ".join(f"{k} {x:.0%}" for k, x in v["wrong_stop_rate"].items()),
          ""]
    (OUT / "robustness.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
