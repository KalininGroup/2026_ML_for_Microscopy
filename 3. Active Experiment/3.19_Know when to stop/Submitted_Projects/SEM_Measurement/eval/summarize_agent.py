"""Summarizes the agent runs and compares them with the non-LLM policies on the same set.

Usage: python eval/summarize_agent.py --config subset_v1 --split test
Output: results/agent/<cfg>/<split>/summary.{json,md}
Metrics per repetition, with macro-mean per specimen (as in the pre-registration), and mean / min / max
across repetitions. Tokens and cost in USD using the official documentation prices (2026-12-16).
Also: tool usage and per-episode decision change between `full` and each ablation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LAMS = (0.0, 0.05, 0.1, 0.25, 0.5)
# USD / MTok: input, 5m cache write, cache read, output (platform.claude.com/docs/en/about-claude/pricing)
PRICES = {"claude-opus-5-5": (4.0, 5.0, 0.20, 20.0), "claude-sonnet-5-5": (2.0, 2.5, 0.10, 10.0)}
TOL = 5.0


def load(dirp):
    reps = {}
    for f in sorted(dirp.glob("rep*.jsonl")):
        recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        reps[f.stem] = recs
    return reps


def metrics(recs):
    df = pd.DataFrame([{"specimen": r["specimen"], "acc": r["decision"]["action"] == "accept",
                        "err": r["error_pp"], "cost": r["decision"]["cost"],
                        **{f"u{l}": r[f"utility@{l}"] for l in LAMS}} for r in recs])
    per = df.groupby("specimen")
    acc = df[df.acc]
    return {"n": len(df), "coverage": float(per.acc.mean().mean()),
            "mae_pp": float(acc.groupby("specimen").err.mean().mean()) if len(acc) else None,
            "wrong_stop_fraction_of_all": float(per.apply(lambda g: ((g.err > TOL) & g.acc).mean()).mean()),
            "cost_in_C": float(per.cost.mean().mean()) / 2621440.0,
            **{f"utility@{l}": float(per[f"u{l}"].mean().mean()) for l in LAMS}}


def tokens(recs, model):
    inp = cw = cr = out = 0
    for r in recs:
        for u in r.get("usage") or []:
            if not u:
                continue
            inp += u.get("input_tokens") or 0; cw += u.get("cache_creation_input_tokens") or 0
            cr += u.get("cache_read_input_tokens") or 0; out += u.get("output_tokens") or 0
    p = PRICES.get(model)
    usd = None if p is None else (inp * p[0] + cw * p[1] + cr * p[2] + out * p[3]) / 1e6
    return {"input": inp, "cache_write": cw, "cache_read": cr, "output": out, "usd": usd}


def tool_counts(recs):
    c = {}
    for r in recs:
        for m in r.get("messages", []):
            if m["role"] == "assistant" and isinstance(m["content"], list):
                for b in m["content"]:
                    if b.get("type") == "tool_use":
                        c[b["name"]] = c.get(b["name"], 0) + 1
    return {k: v / max(1, len(recs)) for k, v in sorted(c.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="subset_v1")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    base = ROOT / "results/agent" / a.config / a.split
    out = {"config": a.config, "split": a.split, "runs": {}}
    decisions = {}
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        reps = load(d)
        if not reps:
            continue
        model = d.name.split("__")[0]
        per = {k: metrics(v) for k, v in reps.items()}
        keys = [k for k in per[next(iter(per))] if isinstance(per[next(iter(per))][k], float)]
        agg = {k: {"mean": float(np.mean([p[k] for p in per.values() if p[k] is not None])),
                   "min": float(np.min([p[k] for p in per.values() if p[k] is not None])),
                   "max": float(np.max([p[k] for p in per.values() if p[k] is not None]))} for k in keys}
        allrecs = [r for v in reps.values() for r in v]
        out["runs"][d.name] = {"n_reps": len(reps), "n_per_rep": [len(v) for v in reps.values()], "metrics": agg,
                               "per_rep": per, "tokens": tokens(allrecs, model), "tools_per_episode": tool_counts(allrecs),
                               "served_models": sorted({m for r in allrecs for m in r.get("served_models", [])}),
                               "errors": sum(1 for r in allrecs if r.get("error"))}
        decisions[d.name] = {(k, r["roi"]): (r["decision"]["action"], tuple(r["decision"]["views"])) for k, v in reps.items() for r in v}
    # paired decision change (same rep and episode) between full and each ablation
    for name in decisions:
        if not name.endswith("__full"):
            continue
        stem = name[: -len("full")]
        for other in decisions:
            if other.startswith(stem) and other != name:
                common = decisions[name].keys() & decisions[other].keys()
                if common:
                    act = np.mean([decisions[name][k][0] != decisions[other][k][0] for k in common])
                    vw = np.mean([decisions[name][k][1] != decisions[other][k][1] for k in common])
                    out["runs"][other]["vs_full"] = {"n_pairs": len(common), "action_changed": float(act),
                                                     "views_changed": float(vw)}
    if a.split == "test":
        S = json.loads((ROOT / f"results/domain_shift/{a.config}/summary.json").read_text())["sets"]["llm_subset"]
        g = lambda r, k: r[k]["mean"] if isinstance(r[k], dict) else r[k]  # noqa: E731
        out["baselines_llm_subset"] = {p: {"utility@0.1": g(S[p], "utility@0.1"), "coverage": g(S[p], "coverage")}
                                       for p in ("always_low", "always_high", "calibrated_rule@0.1", "rule_policy@0.1",
                                                 "random_matched@0.1", "oracle_view")}
        out["prereg_bar"] = max(g(S["calibrated_rule@0.1"], "utility@0.1"), g(S["rule_policy@0.1"], "utility@0.1"))
        ph = ROOT / f"results/domain_shift/{a.config}/posthoc/summary.json"
        if ph.exists():
            P = json.loads(ph.read_text())["sets"]["llm_subset"]
            out["posthoc_DESIGNED_AFTER_TEST"] = {"high_gate@0.67": P["high_gate@0.67"]["utility@0.1"]}
    (base / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    lines = [f"# Agent · {a.config} · {a.split}", "",
             "| run | reps | U@0.1 mean [min, max] | coverage | MAE accept. | wrong stops | cost (C) | USD | change vs full |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, r in out["runs"].items():
        m = r["metrics"]; vf = r.get("vs_full")
        chg = "" if not vf else "action {:.0%}, views {:.0%}".format(vf["action_changed"], vf["views_changed"])
        lines.append(f"| {n} | {r['n_reps']} | {m['utility@0.1']['mean']:+.2f} [{m['utility@0.1']['min']:+.2f}, "
                     f"{m['utility@0.1']['max']:+.2f}] | {m['coverage']['mean']:.2f} | "
                     f"{m.get('mae_pp', {}).get('mean', float('nan')):.2f} | {m['wrong_stop_fraction_of_all']['mean']:.2f} | "
                     f"{m['cost_in_C']['mean']:.2f} | {r['tokens']['usd'] or 0:.2f} | "
                     f"{chg} |")
    if a.split == "test":
        lines += ["", f"Pre-registered bar (max. non-LLM rule @0.1): **{out['prereg_bar']:+.2f}**",
                  "", "| control (llm_subset) | U@0.1 |", "|---|---:|"]
        lines += [f"| {p} | {v['utility@0.1']:+.2f} |" for p, v in out["baselines_llm_subset"].items()]
        if "posthoc_DESIGNED_AFTER_TEST" in out:
            lines.append(f"| high_gate@0.67 (POST HOC, designed after seeing test) | {out['posthoc_DESIGNED_AFTER_TEST']['high_gate@0.67']:+.2f} |")
    (base / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
